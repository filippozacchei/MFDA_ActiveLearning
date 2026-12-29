"""Runs each comparison method to R-hat/ESS convergence and reports the cost to get
there. `n_chains` replicates advance in synchronized joblib-parallel rounds of
`chunk_size` coarse evals each, re-checking R-hat after every round.
"""

from __future__ import annotations

import copy
import gc
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
from numpy.typing import NDArray

from gp_active_mcmc.inference import MCMCChain
from gp_active_mcmc.surrogates import PODGPSurrogate
from gp_active_mcmc.utils.rng import set_seed
from gp_active_mcmc.verification.design import DEFAULT_ONLINE_LEARNING, OnlineLearningConfig
from gp_active_mcmc.verification.methods import (
    _SEED_OFFSETS,
    _AdaptivePhase,
    _advance_adaptive_phase,
    _begin_adaptive_phase,
    _ChunkState,
    _finish_adaptive_phase,
    _init_adaptive_stm_production_state,
    _init_adaptive_stm_production_state_from_frozen,
    _init_adaptive_surrogate_mcmc_state,
    _init_hf_only_state,
    _init_pretrained_production_states,
    _make_adaptive_surrogate_mcmc_sync_hook,
    _train_pretrained_surrogate,
)
from gp_active_mcmc.verification.metrics import multichain_diagnostics, pooled_summarize
from gp_active_mcmc.verification.problem import Problem
from gp_active_mcmc.verification.rounds import ConvergenceConfig, run_until_rhat_converged

FloatArray = NDArray[np.float64]

__all__ = [
    "print_convergence_driven_table",
    "run_convergence_driven_comparison",
    "run_hf_only_reference",
    "run_until_rhat_converged",
]


@dataclass(frozen=True)
class _PosteriorReference:
    """HF-only posterior summary used for method-to-reference metrics."""

    mean: FloatArray
    cov: FloatArray


def print_convergence_driven_table(results: dict[str, Any]) -> None:
    """Prints a cost-to-converge table (budget vs. accuracy per method) from
    `run_convergence_driven_comparison`'s `results`."""
    header = (
        f"{'method':<14}{'status':>10}{'rounds':>8}{'coarse_evals':>14}"
        f"{'n_hf':>8}{'w2_ref':>10}{'kl_ref':>10}{'rmse':>10}"
    )
    print(header)
    for name, r in results.items():
        pooled = r.get("pooled", {})
        rmse = pooled.get("rmse_to_truth", float("nan"))
        w2 = pooled.get("wasserstein2_to_reference")
        kl = pooled.get("kl_to_reference")
        w2_str = f"{w2:>10.4f}" if w2 is not None else f"{'--':>10}"
        kl_str = f"{kl:>10.4f}" if kl is not None else f"{'--':>10}"
        status = "converged" if r["converged"] else "capped"
        print(
            f"{name:<14}{status:>10}{r['rounds_run']:>8}{r['total_coarse_evals']:>14}"
            f"{pooled.get('n_hf_calls', 0):>8}{w2_str}{kl_str}{rmse:>10.4f}"
        )


def _run_monitored_replicates(
    init_fns: list[Callable[[], _ChunkState]],
    *,
    label: str,
    config: ConvergenceConfig,
    param_names: tuple[str, ...],
    max_hf_evals: int | None = None,
    post_round_hook: Callable[[list[_ChunkState], list[int]], tuple[list[_ChunkState], list[int]]] | None = None,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    return run_until_rhat_converged(
        init_fns,
        config=config,
        param_names=param_names,
        max_hf_evals=max_hf_evals,
        label=label,
        post_round_hook=post_round_hook, checkpoint=checkpoint,
    )


def _take_monitored_outputs(run: dict[str, Any]) -> tuple[list[MCMCChain], list[_ChunkState]]:
    chains = cast(list[MCMCChain], run.pop("chains"))
    final_states = cast(list[_ChunkState], run.pop("final_states"))
    return chains, final_states


def _state_surrogates(states: list[_ChunkState]) -> list[PODGPSurrogate]:
    surrogates: list[PODGPSurrogate] = []
    for state in states:
        if state.model is None:
            raise ValueError("Cannot extract a surrogate from an HF-only chain state.")
        surrogates.append(cast(PODGPSurrogate, state.model.lf_model))
    return surrogates


def _attach_pooled_summary(
    run: dict[str, Any],
    chains: list[MCMCChain],
    problem: Problem,
    *,
    n_offline_hf: int | list[int],
    reference: _PosteriorReference | None = None,
    n_coarse_eval_units: int | list[int] | None = None,
    n_adapt_hf: list[int] | None = None,
) -> None:
    reference_mean = None if reference is None else reference.mean
    reference_cov = None if reference is None else reference.cov
    run["pooled"] = pooled_summarize(
        chains,
        problem,
        burn_in=run["burn_in"] or 0,
        n_offline_hf=n_offline_hf,
        n_coarse_eval_units=n_coarse_eval_units,
        n_adapt_hf=n_adapt_hf,
        reference_mean=reference_mean,
        reference_cov=reference_cov,
    )


def _reference_from_run(run: dict[str, Any]) -> _PosteriorReference:
    pooled = run["pooled"]
    return _PosteriorReference(
        mean=np.asarray(pooled["posterior_mean"]),
        cov=np.asarray(pooled["posterior_cov"]),
    )


def _chain_starts(problem: Problem, theta0: FloatArray | None, *, n_chains: int, seed_base: int) -> FloatArray:
    """One starting point per chain, shape ``(n_chains, d)``. By default independent prior
    draws that depend only on `seed_base`, so every method gets the same set and R-hat
    compares chains that started apart. A single point ``(d,)`` is used for all chains."""
    if theta0 is None:
        rng = set_seed(999 + seed_base)
        return np.array([problem.prior.rvs(random_state=rng) for _ in range(n_chains)], dtype=float)
    starts = np.asarray(theta0, dtype=float)
    if starts.ndim == 1:
        starts = np.tile(starts, (n_chains, 1))
    if starts.shape[0] != n_chains:
        raise ValueError(f"theta0 must have one row per chain. Got {starts.shape[0]} rows for {n_chains} chains.")
    return starts


def _run_method_and_summarize(
    label: str,
    init_fns: list[Callable[[], _ChunkState]],
    *,
    convergence: ConvergenceConfig,
    param_names: tuple[str, ...],
    problem: Problem,
    n_offline_hf: int | list[int],
    reference: _PosteriorReference | None = None,
    max_hf_evals: int | None = None,
    post_round_hook: Callable[[list[_ChunkState], list[int]], tuple[list[_ChunkState], list[int]]] | None = None,
    n_coarse_eval_units: int | list[int] | None = None,
    announce_start: bool = True,
    checkpoint: Path | None = None,
) -> tuple[dict[str, Any], list[MCMCChain], list[_ChunkState]]:
    """Runs one method's monitored replicate loop and attaches its pooled summary --
    the tail every method block in `run_convergence_driven_comparison` shares
    (`adaptive_stm` excepted; its two-phase structure doesn't fit). `announce_start=False`
    skips the generic start line for a caller that already printed its own.
    """
    if announce_start:
        print(f"--- {label}: {len(init_fns)} chains ---")
    run = _run_monitored_replicates(
        init_fns, label=label, config=convergence, param_names=param_names,
        max_hf_evals=max_hf_evals, post_round_hook=post_round_hook, checkpoint=checkpoint,
    )
    chains, final_states = _take_monitored_outputs(run)
    _attach_pooled_summary(
        run, chains, problem, n_offline_hf=n_offline_hf, reference=reference,
        n_coarse_eval_units=n_coarse_eval_units,
    )
    print(f"--- {label} done: converged={run['converged']}, {run['rounds_run']} rounds ---")
    return run, chains, final_states


def run_hf_only_reference(
    problem: Problem,
    *,
    n_chains: int,
    convergence: ConvergenceConfig,
    seed_base: int = 0,
    theta0: FloatArray | None = None,
    checkpoint: Path | None = None,
) -> tuple[dict[str, Any], list[MCMCChain]]:
    """Runs the `hf_only` reference alone: `n_chains` replicate MH chains, every step a
    real HF call (no surrogate at all), monitored to R-hat/ESS convergence exactly like
    `run_convergence_driven_comparison`'s own `hf_only` block -- because it *is* that
    block, factored out so it can be run, cached, and reused standalone.

    By a wide margin the most expensive part of a comparison run when `problem.hf_forward`
    is itself expensive (e.g. a real PDE solve): unlike every other method, it has no
    surrogate to make any step cheap. Its result depends on nothing else in the
    comparison -- not `gamma_threshold`, not `online_learning`, not any other method's
    outcome -- only on `problem`, `n_chains`, `convergence`, and `seed_base`/`theta0`. A
    caller re-running the same seed (e.g. while debugging a *different* method) can
    therefore compute this once, cache the returned `(hf_run, hf_chains)`, and pass it
    to `run_convergence_driven_comparison`'s `hf_only_reference` parameter on subsequent
    runs instead of recomputing it -- as long as `n_chains`/`convergence`/`seed_base`
    haven't changed (`run_convergence_driven_comparison` checks this itself).

    Returns
    -------
    hf_run, hf_chains
        `hf_run`: this run's summary dict (rounds, coarse evals, R-hat, pooled summary,
        ...), in the exact shape `run_convergence_driven_comparison`'s own `results["hf_only"]`
        has. `hf_chains`: one `MCMCChain` per replicate.
    """
    starts = _chain_starts(problem, theta0, n_chains=n_chains, seed_base=seed_base)
    param_names = problem.param_names

    def _make_hf_only_init(i: int) -> Callable[[], _ChunkState]:
        return lambda: _init_hf_only_state(
            problem, seed=seed_base + _SEED_OFFSETS["hf_only"] + i, theta0=starts[i]
        )

    hf_init_fns: list[Callable[[], _ChunkState]] = [_make_hf_only_init(i) for i in range(n_chains)]
    hf_run, hf_chains, _hf_states = _run_method_and_summarize(
        "hf_only", hf_init_fns, convergence=convergence, param_names=param_names, problem=problem, n_offline_hf=0,
        checkpoint=checkpoint,
    )
    return hf_run, hf_chains


# Coarse evaluations each chain advances between two R-hat tests.
_ADAPT_ROUND = 500


def _adapt_one_round(phase: _AdaptivePhase, max_coarse_evals: int, steps: int = _ADAPT_ROUND) -> _AdaptivePhase:
    if phase.model.defer_updates:  # a chunk is one subchain, of any length: end the round by its steps
        end = min(max_coarse_evals, phase.coarse_evals_used + steps)
        return _advance_adaptive_phase(phase, max_coarse_evals=end, stop_check=lambda: False)
    chunk_size = min(steps, max(100, phase.hook.state.subchain_length))
    chunks = iter(range(1, steps // chunk_size + 1))
    return _advance_adaptive_phase(
        phase, max_coarse_evals=max_coarse_evals, chunk_size=chunk_size,
        stop_check=lambda: next(chunks) == steps // chunk_size,
    )


def _share_points(phases: list[_AdaptivePhase], common: PODGPSurrogate) -> None:
    """Adds every chain's new HF points to `common`, one by one so that its usual refit
    schedule applies, then gives each chain its own copy of it."""
    assert common.X_history is not None
    n_known = len(common.X_history)
    for phase in phases:
        learned = cast(PODGPSurrogate, phase.model.lf_model)
        assert learned.X_history is not None and learned.Y_history is not None
        for x, y in zip(learned.X_history[n_known:], learned.Y_history[n_known:], strict=True):
            common.update(x, y)
    for phase in phases:
        phase.model.lf_model = copy.deepcopy(common)  # with its refit counters
        phase.model._last_coarse_theta = None  # computed with the replaced surrogate
        phase.model._last_coarse_output = None
    gc.collect()  # the replaced GPy models hold reference cycles


def _second_half_rhat(phases: list[_AdaptivePhase], param_names: tuple[str, ...]) -> float:
    """Largest R-hat over the parameters, on the second half of every chain's samples."""
    samples = [np.vstack(p.samples) for p in phases]
    halves = [MCMCChain.from_arrays(samples=s[len(s) // 2 :]) for s in samples]
    rhat = multichain_diagnostics(halves, burn_in=0, param_names=param_names)["rhat"]
    return float(np.max(list(rhat.values())))  # nan if any is nan, which never passes


def _adapt_until_chains_agree(
    parallel: Any, phases: list[_AdaptivePhase], *, problem: Problem, max_coarse_evals: int, rhat_threshold: float,
    share_every: int | None = None, max_points: int | None = None,
) -> list[tuple[_ChunkState, dict[str, Any], MCMCChain]]:
    """Advances all adaptive phases in rounds and ends them together, once every surrogate
    passes its own checks and R-hat across the chains is at most `rhat_threshold`. Chains
    exchange nothing but samples, and only for this test, unless `share_every` is set: then
    they also train one common surrogate (see `OnlineLearningConfig.share_every`)."""
    common = None if share_every is None else cast(PODGPSurrogate, phases[0].model.lf_model).copy()
    initial = cast(PODGPSurrogate, phases[0].model.lf_model).X_history
    n_initial = 0 if initial is None else len(initial)

    def too_many_points() -> bool:
        new = [p.n_hf for p in phases]  # a common surrogate gets the points of all chains
        return max_points is not None and n_initial + (max(new) if common is None else sum(new)) >= max_points

    while True:
        if common is None or share_every is None:
            phases = parallel(joblib.delayed(_adapt_one_round)(p, max_coarse_evals) for p in phases)
        else:
            for _ in range(max(1, _ADAPT_ROUND // share_every)):
                phases = parallel(joblib.delayed(_adapt_one_round)(p, max_coarse_evals, share_every) for p in phases)
                if too_many_points():
                    break  # before the points are merged into one large surrogate
                _share_points(phases, common)
        rhat = _second_half_rhat(phases, problem.param_names)
        accurate = [bool(p.hook.has_converged()) for p in phases]
        gave_up = too_many_points()
        done = all(accurate) and rhat <= rhat_threshold and not gave_up
        steps = min(p.coarse_evals_used for p in phases)
        print(
            f"  [adaptive_stm] adapting: {steps} coarse evals, R-hat across chains {rhat:.3f}, "
            f"accurate surrogates {sum(accurate)}/{len(phases)}, HF {sum(p.n_hf for p in phases)}",
            flush=True,
        )
        if done or gave_up or steps >= max_coarse_evals:
            break
    results = [_finish_adaptive_phase(problem, p, converged=done) for p in phases]
    for _state, meta, _chain in results:
        meta["adapt_rhat"] = rhat
        meta["gave_up"] = gave_up
    return results


def _init_adaptive_stm_production_states_independent(
    problem: Problem,
    *,
    surrogate: PODGPSurrogate,
    gamma_threshold: float,
    max_adapt_coarse_evals: int,
    seed_base: int,
    n_chains: int,
    theta0: FloatArray,
    online_learning: OnlineLearningConfig,
    max_subchain: int,
    n_jobs: int | None,
    parallel_backend: str | None,
) -> list[tuple[_ChunkState, dict[str, Any], MCMCChain]]:
    """Runs `n_chains` independent `adaptive_stm` adaptive phases -- own seed, own
    `AdaptiveSubchain` state, own surrogate, own freeze point -- instead of one phase
    shared and deep-copied across replicates. The decentralized counterpart to
    `run_convergence_driven_comparison`'s `shared_adaptive_stm_phase=True` path.
    Parallelized like `run_until_rhat_converged`'s rounds (same `n_jobs`/
    `parallel_backend` semantics), since this repeats the (potentially expensive)
    adaptive phase once per replicate instead of once total.
    """
    effective_n_jobs = 1 if n_jobs is None else n_jobs
    parallel_kwargs: dict[str, Any] = {"n_jobs": effective_n_jobs}
    if parallel_backend is not None and effective_n_jobs != 1:
        parallel_kwargs["backend"] = parallel_backend

    def _one_adaptive_phase(i: int) -> tuple[_ChunkState, dict[str, Any], MCMCChain]:
        return _init_adaptive_stm_production_state(
            problem, surrogate=surrogate, gamma_threshold=gamma_threshold,
            max_adapt_coarse_evals=max_adapt_coarse_evals, seed=seed_base + i, theta0=theta0[i],
            online_learning=online_learning, max_subchain=max_subchain,
        )

    with joblib.Parallel(**parallel_kwargs) as parallel:
        if online_learning.adapt_rhat is not None:
            if n_chains < 2:
                raise ValueError("adapt_rhat compares chains, so it needs at least 2.")
            phases = [
                _begin_adaptive_phase(
                    problem, surrogate=surrogate, gamma_threshold=gamma_threshold, seed=seed_base + i, theta0=theta0[i],
                    online_learning=online_learning, max_subchain=max_subchain,
                )
                for i in range(n_chains)
            ]
            return _adapt_until_chains_agree(
                parallel, phases, problem=problem, max_coarse_evals=max_adapt_coarse_evals,
                rhat_threshold=online_learning.adapt_rhat, max_points=online_learning.max_training_points,
                share_every=online_learning.share_every,
            )
        results: list[tuple[_ChunkState, dict[str, Any], MCMCChain]] = parallel(
            joblib.delayed(_one_adaptive_phase)(i) for i in range(n_chains)
        )
    return results


def run_convergence_driven_comparison(
    problem: Problem,
    *,
    seed_X: FloatArray,
    seed_surrogate: PODGPSurrogate,
    n_chains: int,
    gamma_threshold: float,
    max_adapt_coarse_evals: int,
    convergence: ConvergenceConfig,
    adaptive_stm_adapt_coarse_evals: int | None = None,
    theta0: FloatArray | None = None,
    seed_base: int = 0,
    methods: tuple[str, ...] = ("hf_only", "adaptive_surrogate_mcmc", "adaptive_stm"),
    online_learning: OnlineLearningConfig = DEFAULT_ONLINE_LEARNING,
    max_subchain: int = 10_000,
    hf_only_reference: tuple[dict[str, Any], list[MCMCChain]] | None = None,
    sync_adaptive_surrogate_mcmc: bool = False,
    shared_adaptive_stm_phase: bool = False,
    pretrained_budget: int = 10_000,
) -> tuple[dict[str, Any], dict[str, list[MCMCChain]], dict[str, list[PODGPSurrogate]]]:
    """Runs each method to R-hat/ESS convergence (or `convergence.max_total_coarse_evals`).

    `hf_only_reference`: an already-computed `(hf_run, hf_chains)` pair from a prior
    `run_hf_only_reference` call (e.g. loaded from a cache), reused as-is instead of
    recomputing `hf_only` -- see that function's docstring for when this is safe. Only
    used if its chain count matches `n_chains`; a mismatch is treated as a stale/wrong
    cache and silently ignored (`hf_only` is recomputed instead), rather than risking a
    result computed under a different replicate count.

    `theta0`: one starting point per chain ``(n_chains, d)``, used by every method, or a
    single point ``(d,)`` for all chains. Defaults to independent prior draws.

    By default (`sync_adaptive_surrogate_mcmc=False`, `shared_adaptive_stm_phase=False`)
    every replicate of every surrogate-based method learns fully on its own: its own HF
    points, its own `PODGPSurrogate.refit_pod()` cadence, its own `adaptive_stm` freeze
    point -- chains only ever meet at the R-hat check `run_until_rhat_converged` does
    each round. This is what makes `adaptive_surrogate_mcmc` vs. `adaptive_stm` vs.
    `hf_only` an apples-to-apples test of whether independently-trained surrogates
    converge to the same posterior, rather than one method benefiting from
    cross-replicate pooling the other doesn't get.

    `sync_adaptive_surrogate_mcmc=True` restores the old behavior: every round, pool
    every replicate's acquired HF points and refit every replicate's surrogate on the
    pooled set (`_make_adaptive_surrogate_mcmc_sync_hook`) -- kept as an opt-in ablation,
    not the default, since it gives that method continuous access to `n_chains`x the
    training data the others never get.

    `shared_adaptive_stm_phase=True` restores the old `adaptive_stm` behavior: one
    adaptive phase (`_init_adaptive_stm_production_state`) is run once and its frozen
    surrogate/rate is deep-copied into every production replicate, instead of each
    replicate running (and paying for) its own independent adaptive phase. This was the
    more centralized of the two methods' old defaults -- all `n_chains` production
    chains started from bit-identical surrogate weights trained on a single chain's
    worth of exploration -- so it's kept opt-in too, for symmetry with
    `sync_adaptive_surrogate_mcmc`.

    Adding `"pretrained"` to `methods` runs a surrogate trained offline over the prior,
    with at most `pretrained_budget` HF solves (seed design included), then frozen and
    shared by all chains. Its chains get the same HF correction, proposal and starts as
    `adaptive_stm`'s production phase, with subchains of length `max_subchain`.
    """
    n_init = int(seed_X.shape[0])
    param_names = problem.param_names
    starts = _chain_starts(problem, theta0, n_chains=n_chains, seed_base=seed_base)

    results: dict[str, Any] = {}
    chains_by_method: dict[str, list[MCMCChain]] = {}
    surrogates_by_method: dict[str, list[PODGPSurrogate]] = {}

    def _make_state_init(state: _ChunkState) -> Callable[[], _ChunkState]:
        return lambda: state

    def _make_adaptive_surrogate_mcmc_init(seed_offset: int, i: int) -> Callable[[], _ChunkState]:
        return lambda: _init_adaptive_surrogate_mcmc_state(
            problem, surrogate=seed_surrogate, gamma_threshold=gamma_threshold,
            seed=seed_base + seed_offset + i, theta0=starts[i], online_learning=online_learning,
        )

    if hf_only_reference is not None and len(hf_only_reference[1]) == n_chains:
        hf_run, hf_chains = hf_only_reference
    else:
        hf_run, hf_chains = run_hf_only_reference(
            problem, n_chains=n_chains, convergence=convergence, seed_base=seed_base, theta0=starts,
        )
    chains_by_method["hf_only"] = hf_chains
    results["hf_only"] = hf_run
    hf_reference = _reference_from_run(hf_run)

    if "adaptive_surrogate_mcmc" in methods:
        # Default: no post_round_hook -- each replicate's surrogate refits on its own
        # PODGPSurrogate.pod_refit_every/pod_refit_max cadence, from its own HF history
        # only. sync_adaptive_surrogate_mcmc=True opts back into the old pooled-refit
        # ablation (see docstring above).
        sync_hook = _make_adaptive_surrogate_mcmc_sync_hook(n_init) if sync_adaptive_surrogate_mcmc else None
        asm_init_fns: list[Callable[[], _ChunkState]] = [
            _make_adaptive_surrogate_mcmc_init(_SEED_OFFSETS["adaptive_surrogate_mcmc"], i) for i in range(n_chains)
        ]
        asm_run, asm_chains, asm_final_states = _run_method_and_summarize(
            "adaptive_surrogate_mcmc", asm_init_fns, convergence=convergence, param_names=param_names,
            problem=problem, n_offline_hf=n_init, reference=hf_reference, max_hf_evals=max_adapt_coarse_evals,
            post_round_hook=sync_hook,
        )
        chains_by_method["adaptive_surrogate_mcmc"] = asm_chains
        surrogates_by_method["adaptive_surrogate_mcmc"] = _state_surrogates(asm_final_states)
        results["adaptive_surrogate_mcmc"] = asm_run

    if "pretrained" in methods:
        if seed_surrogate.Y_history is None:
            raise ValueError("pretrained needs the seed design's outputs in seed_surrogate.Y_history.")
        pretrained, n_pretrained_hf = _train_pretrained_surrogate(
            problem, seed_X=seed_X, seed_Y=seed_surrogate.Y_history, gamma_threshold=gamma_threshold,
            kernel=seed_surrogate.gp.kernel, seed=seed_base + _SEED_OFFSETS["training_cost_offline"],
            rank_energy_threshold=online_learning.rank_energy_threshold, rank_max=online_learning.rank_max,
            tau=online_learning.tau, pod_refit_every=online_learning.pod_refit_every,
            pod_refit_max=None,  # refits cost no HF solves; a limit leaves large designs badly tuned
            max_total_budget=pretrained_budget,
        )
        pretrained_states = _init_pretrained_production_states(
            problem, surrogate=pretrained, theta0=starts, seed_base=seed_base + _SEED_OFFSETS["pretrained"],
            subsampling_rate=max_subchain,
        )
        print(f"--- pretrained: {n_pretrained_hf} HF solves offline, starting {n_chains} production chains ---")
        pre_run = _run_monitored_replicates(
            [_make_state_init(s) for s in pretrained_states], label="pretrained", config=convergence,
            param_names=param_names,
        )
        pre_chains, _ = _take_monitored_outputs(pre_run)
        _attach_pooled_summary(
            pre_run, pre_chains, problem, n_offline_hf=n_pretrained_hf, reference=hf_reference,
            n_coarse_eval_units=pre_run["coarse_evals_per_chain"],
        )
        chains_by_method["pretrained"] = pre_chains
        surrogates_by_method["pretrained"] = [pretrained]
        results["pretrained"] = pre_run

    if "adaptive_stm" not in methods:
        return results, chains_by_method, surrogates_by_method

    # Manual sequence: n_coarse_eval_units below needs the run's own
    # coarse_evals_per_chain, which _run_method_and_summarize can't provide.
    adaptive_stm_ceiling = max_adapt_coarse_evals if adaptive_stm_adapt_coarse_evals is None else adaptive_stm_adapt_coarse_evals

    if shared_adaptive_stm_phase:
        if online_learning.adapt_rhat is not None:
            raise ValueError("adapt_rhat compares chains, so it cannot be used with one shared adaptive phase.")
        print(f"--- adaptive_stm: running 1 shared adaptive phase (coarse-eval ceiling={adaptive_stm_ceiling}) ---")
        shared_state, shared_adapt_meta, shared_adapt_chain = _init_adaptive_stm_production_state(
            problem, surrogate=seed_surrogate, gamma_threshold=gamma_threshold,
            max_adapt_coarse_evals=adaptive_stm_ceiling, seed=seed_base + _SEED_OFFSETS["adaptive_stm"], theta0=starts[0],
            online_learning=online_learning, max_subchain=max_subchain,
        )
        assert shared_state.model is not None  # always set by _init_adaptive_stm_production_state
        shared_frozen_model = shared_state.model
        frozen_rate = shared_state.subsampling_rate
        theta_last = shared_state.theta_current
        print(f"--- adaptive_stm: adaptive phase done (frozen_rate={frozen_rate}), starting {n_chains} production chains ---")
        adaptive_stm_states = [
            _init_adaptive_stm_production_state_from_frozen(
                problem, frozen_model=shared_frozen_model, frozen_rate=frozen_rate, theta0=theta_last,
                seed=seed_base + _SEED_OFFSETS["adaptive_stm"] + 1 + i,
            )
            for i in range(n_chains)
        ]
        adaptive_stm_metas = [shared_adapt_meta] * n_chains
        adaptive_stm_adapt_chains = [shared_adapt_chain] * n_chains
    else:
        print(f"--- adaptive_stm: running {n_chains} independent adaptive phases (coarse-eval ceiling={adaptive_stm_ceiling}) ---")
        per_chain = _init_adaptive_stm_production_states_independent(
            problem, surrogate=seed_surrogate, gamma_threshold=gamma_threshold,
            max_adapt_coarse_evals=adaptive_stm_ceiling, seed_base=seed_base + _SEED_OFFSETS["adaptive_stm"],
            n_chains=n_chains, theta0=starts, online_learning=online_learning, max_subchain=max_subchain,
            n_jobs=convergence.n_jobs, parallel_backend=convergence.parallel_backend,
        )
        adaptive_stm_states = [state for state, _meta, _chain in per_chain]
        adaptive_stm_metas = [meta for _state, meta, _chain in per_chain]
        adaptive_stm_adapt_chains = [chain for _state, _meta, chain in per_chain]
        frozen_rates = [s.subsampling_rate for s in adaptive_stm_states]
        print(f"--- adaptive_stm: adaptive phases done (frozen_rates={frozen_rates}), starting production ---")

    adaptive_stm_init_fns: list[Callable[[], _ChunkState]] = [_make_state_init(s) for s in adaptive_stm_states]
    adaptive_stm_run = _run_monitored_replicates(
        adaptive_stm_init_fns, label="adaptive_stm", config=convergence, param_names=param_names
    )
    adaptive_stm_chains, adaptive_stm_final_states = _take_monitored_outputs(adaptive_stm_run)
    chains_by_method["adaptive_stm"] = adaptive_stm_chains

    if shared_adaptive_stm_phase:
        # Every replicate's frozen surrogate is a deep copy of the same trained
        # weights (production never updates a frozen model) -- one is representative.
        surrogates_by_method["adaptive_stm"] = _state_surrogates(adaptive_stm_states[:1])
        # The adapt-phase cost was paid once, shared across all n_chains -- count it
        # on chain 0 only, not once per chain.
        adaptive_stm_production_coarse_evals = [
            (int(adaptive_stm_metas[0]["adapt_coarse_evals_used"]) if i == 0 else 0) + production_cost
            for i, production_cost in enumerate(adaptive_stm_run["coarse_evals_per_chain"])
        ]
    else:
        surrogates_by_method["adaptive_stm"] = _state_surrogates(adaptive_stm_final_states)
        # Each replicate paid for its own adapt phase -- add it in per chain.
        adaptive_stm_production_coarse_evals = [
            int(meta["adapt_coarse_evals_used"]) + production_cost
            for meta, production_cost in zip(
                adaptive_stm_metas, adaptive_stm_run["coarse_evals_per_chain"], strict=True
            )
        ]

    _attach_pooled_summary(
        adaptive_stm_run,
        adaptive_stm_chains,
        problem,
        n_offline_hf=n_init,
        n_coarse_eval_units=adaptive_stm_production_coarse_evals,
        # A shared adaptive phase was paid for once, independent ones once per chain.
        n_adapt_hf=[
            meta["n_hf"] if i == 0 or not shared_adaptive_stm_phase else 0 for i, meta in enumerate(adaptive_stm_metas)
        ],
        reference=hf_reference,
    )
    adaptive_stm_run["acceptance_per_chain"] = [
        float(np.mean(np.any(np.diff(c.samples, axis=0) != 0, axis=1))) for c in adaptive_stm_chains
    ]
    adaptive_stm_run["adapt_metas"] = adaptive_stm_metas
    results["adaptive_stm"] = adaptive_stm_run
    chains_by_method["adaptive_stm_adapt"] = adaptive_stm_adapt_chains
    print(f"--- adaptive_stm done: converged={adaptive_stm_run['converged']}, {adaptive_stm_run['rounds_run']} rounds ---")

    return results, chains_by_method, surrogates_by_method
