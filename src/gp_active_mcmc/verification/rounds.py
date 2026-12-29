"""Synchronized round runner for convergence-driven multi-chain checks."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tinyDA as tda
from numpy.typing import NDArray

from gp_active_mcmc.inference import MCMCChain, sample_active_chain
from gp_active_mcmc.utils.mcmc import extract_samples
from gp_active_mcmc.verification.methods import _ChunkState, _global_rng, _suppress_tinyda_output
from gp_active_mcmc.verification.metrics import find_burn_in_via_rhat

try:
    from joblib.externals import cloudpickle  # type: ignore[import-untyped]
except ImportError:  # conda's joblib does not bundle it, but installs it as a package
    import cloudpickle  # type: ignore[import-not-found,import-untyped,no-redef,unused-ignore]

__all__ = ["ConvergenceConfig", "run_until_rhat_converged"]


@dataclass(frozen=True)
class ConvergenceConfig:
    """Convergence-loop settings for one round-monitored method: how much budget to
    advance per round, when to declare convergence, and how to parallelize across
    replicates. Shared by every method in one `run_convergence_driven_comparison`
    call, so it's one value passed around instead of eight.
    """

    chunk_size: int  # coarse-evaluation-unit budget advanced per round, per replicate
    max_total_coarse_evals: int  # safety cap on total coarse-evaluation cost
    rhat_threshold: float = 1.01  # maximum R-hat to declare convergence
    min_ess: float | None = None  # minimum bulk-ESS to declare convergence; None skips the ESS check
    patience: int = 5  # consecutive passing rounds/candidates required before declaring convergence
    n_jobs: int | None = None  # parallel workers; None defaults to sequential (1) for portability
    parallel_backend: str | None = None  # joblib backend for n_jobs > 1 ("loky"/"threading"); None = joblib default
    burn_in_fraction: float | None = None  # fixed-candidate mode; see run_until_rhat_converged for full semantics


def _reset_model_log(model: Any | None) -> None:
    """Clear `model.log.used_hf` before each independent chunk run."""
    if model is not None and hasattr(model, "log"):
        model.log.used_hf.clear()


def _run_chunk(state: _ChunkState, chunk_size: int) -> tuple[_ChunkState, MCMCChain, int]:
    """Advance one replicate by one chunk of coarse-evaluation budget."""
    gc.collect()  # GPy models hold reference cycles, so those of earlier rounds linger otherwise
    iterations = max(1, chunk_size // state.subsampling_rate)
    coarse_evals_spent = iterations * state.subsampling_rate

    rng_state = np.random.get_state() if state.rng_state is None else state.rng_state
    with _suppress_tinyda_output(), _global_rng(rng_state):
        if state.model is None:
            chain_obj = tda.sample(
                posteriors=state.posterior,
                proposal=state.proposal,
                iterations=int(iterations),
                n_chains=1,
                force_sequential=True,
                initial_parameters=state.theta_current,
                adaptive_error_model=None,
            )
            samples = extract_samples(chain=chain_obj, chain_key=state.chain_key)
            used_hf = np.ones(samples.shape[0], dtype=bool)
            chain = MCMCChain.from_arrays(samples=samples, used_hf=used_hf)
        else:
            _reset_model_log(state.model)
            result = sample_active_chain(
                model=state.model,
                posterior=state.posterior,
                proposal=state.proposal,
                iterations=int(iterations),
                initial_parameters=state.theta_current,
                subsampling_rate=state.subsampling_rate,
                chain_key=state.chain_key,
            )
            chain = result.chain
        rng_state = np.random.get_state()

    if state.rng_state is not None:
        state = replace(state, rng_state=rng_state)
    return replace(state, theta_current=chain.samples[-1]), chain, coarse_evals_spent


def _concat_chain_blocks(blocks: list[MCMCChain]) -> MCMCChain:
    """Concatenate chunk blocks, dropping duplicated block-boundary samples."""
    sample_parts = [blocks[0].samples] + [b.samples[1:] for b in blocks[1:]]
    samples = np.vstack(sample_parts)

    def _used_hf(b: MCMCChain) -> NDArray[np.bool_]:
        return b.extras.used_hf if b.extras.used_hf is not None else np.zeros(b.n_steps, dtype=bool)

    used_hf_parts = [_used_hf(blocks[0])] + [_used_hf(b)[1:] for b in blocks[1:]]
    used_hf = np.concatenate(used_hf_parts)
    return MCMCChain.from_arrays(samples=samples, used_hf=used_hf)


# Seconds between two saves of an unfinished run.
_SAVE_EVERY = 60.0


def _save_progress(path: Path, progress: dict[str, Any]) -> None:
    """Write to a second file and swap it in, so a job killed while saving loses nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    # cloudpickle, as for joblib's workers: a forward model may be a function defined in a function.
    new.write_bytes(cloudpickle.dumps(progress))
    os.replace(new, path)


def _validate_round_run_inputs(
    init_fns: list[Callable[[], _ChunkState]],
    *,
    chunk_size: int,
    max_total_coarse_evals: int,
    max_hf_evals: int | None,
) -> None:
    if not init_fns:
        raise ValueError("init_fns must contain at least one chain initializer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if max_total_coarse_evals <= 0:
        raise ValueError("max_total_coarse_evals must be positive.")
    if max_hf_evals is not None and max_hf_evals <= 0:
        raise ValueError("max_hf_evals must be positive when given.")


def _chain_hf_count(chain: MCMCChain) -> int:
    used_hf = chain.extras.used_hf
    return int(np.sum(used_hf)) if used_hf is not None else 0


def _check_round_convergence(
    chains: list[MCMCChain],
    *,
    rhat_threshold: float,
    min_ess: float | None,
    patience: int,
    param_names: tuple[str, ...],
    burn_in_fraction: float | None,
    stable_streak: int,
) -> tuple[dict[str, Any], int]:
    if burn_in_fraction is None:
        return (
            find_burn_in_via_rhat(
                chains,
                rhat_threshold=rhat_threshold,
                min_ess=min_ess,
                patience=patience,
                param_names=param_names,
            ),
            stable_streak,
        )

    n_total = min(c.n_steps for c in chains)
    fixed_candidate = int(burn_in_fraction * n_total)
    conv = find_burn_in_via_rhat(
        chains,
        candidate_burn_ins=[fixed_candidate],
        rhat_threshold=rhat_threshold,
        min_ess=min_ess,
        patience=1,
        param_names=param_names,
    )
    stable_streak = stable_streak + 1 if conv["converged"] else 0
    conv["converged"] = stable_streak >= patience
    return conv, stable_streak


def _stop_reason(*, converged: bool, hf_cap_hit: bool) -> str:
    if converged:
        return "converged"
    if hf_cap_hit:
        return "max_hf_evals"
    return "max_coarse_evals"


def _print_round_progress(
    *,
    label: str | None,
    rounds_run: int,
    total_coarse_evals: int,
    max_total_coarse_evals: int,
    total_hf_evals: int,
    max_hf_evals: int | None,
    conv: dict[str, Any],
    final: bool,
) -> None:
    prefix = f"[{label}] " if label else ""
    rhat_str = (
        ", ".join(f"{k}={v:.3f}" for k, v in conv["rhat"].items())
        if conv["rhat"] is not None
        else "n/a"
    )
    hf_str = f"  hf_evals={total_hf_evals}/{max_hf_evals}" if max_hf_evals is not None else ""
    line = (
        f"  {prefix}round {rounds_run}: coarse_evals={total_coarse_evals}/{max_total_coarse_evals}"
        f"{hf_str}  rhat=({rhat_str})  converged={conv['converged']}"
    )
    print(f"\033[K{line}", end=("\n" if final else "\r"), flush=True)


def run_until_rhat_converged(
    init_fns: list[Callable[[], _ChunkState]],
    *,
    config: ConvergenceConfig,
    param_names: tuple[str, ...],
    max_hf_evals: int | None = None,
    label: str | None = None,
    verbose: bool = True,
    post_round_hook: Callable[[list[_ChunkState], list[int]], tuple[list[_ChunkState], list[int]]] | None = None,
    checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Runs `len(init_fns)` independent replicate chains.

    With `checkpoint`, an unfinished run is saved to that file about once a minute, between
    rounds, and a later call with the same chains continues from it exactly. The caller deletes
    the file once it has stored the finished run.
    """
    _validate_round_run_inputs(
        init_fns,
        chunk_size=config.chunk_size,
        max_total_coarse_evals=config.max_total_coarse_evals,
        max_hf_evals=max_hf_evals,
    )

    states = [f() for f in init_fns]
    n_chains = len(states)
    blocks: list[list[MCMCChain]] = [[] for _ in range(n_chains)]
    coarse_evals_per_chain = [0] * n_chains
    hf_evals_per_chain = [0] * n_chains
    rounds_run = 0
    stable_streak = 0

    key = (config.chunk_size, param_names, [np.asarray(s.theta_current).tolist() for s in states])
    if checkpoint is not None and checkpoint.exists():
        saved = cloudpickle.loads(checkpoint.read_bytes())
        if saved["key"] != key:
            raise ValueError(f"{checkpoint} belongs to other chains or settings. Move it away to start again.")
        states, blocks, coarse_evals_per_chain, hf_evals_per_chain, rounds_run, stable_streak = saved["progress"]
        print(f"  [{label}] continuing after round {rounds_run}", flush=True)
    last_save = time.monotonic()

    # Sequential by default: loky's process backend can fail where semaphore queries
    # are blocked. Callers can still opt into n_jobs > 1 with an explicit backend.
    effective_n_jobs = 1 if config.n_jobs is None else config.n_jobs
    parallel_kwargs: dict[str, Any] = {"n_jobs": effective_n_jobs}
    if config.parallel_backend is not None and effective_n_jobs != 1:
        parallel_kwargs["backend"] = config.parallel_backend

    with joblib.Parallel(**parallel_kwargs) as parallel:
        while True:
            chunk_results = parallel(
                joblib.delayed(_run_chunk)(states[i], config.chunk_size) for i in range(n_chains)
            )
            for i, (new_state, block, coarse_evals_spent) in enumerate(chunk_results):
                states[i] = new_state
                blocks[i].append(block)
                coarse_evals_per_chain[i] += coarse_evals_spent
                hf_evals_per_chain[i] += _chain_hf_count(block)
            rounds_run += 1

            if post_round_hook is not None:
                states, hf_evals_per_chain = post_round_hook(states, hf_evals_per_chain)

            chains_so_far = [_concat_chain_blocks(b) for b in blocks]
            total_coarse_evals = max(coarse_evals_per_chain)
            total_hf_evals = max(hf_evals_per_chain)
            conv, stable_streak = _check_round_convergence(
                chains_so_far,
                rhat_threshold=config.rhat_threshold,
                min_ess=config.min_ess,
                patience=config.patience,
                param_names=param_names,
                burn_in_fraction=config.burn_in_fraction,
                stable_streak=stable_streak,
            )

            hf_cap_hit = max_hf_evals is not None and total_hf_evals >= max_hf_evals
            final = conv["converged"] or total_coarse_evals >= config.max_total_coarse_evals or hf_cap_hit

            if verbose:
                _print_round_progress(
                    label=label,
                    rounds_run=rounds_run,
                    total_coarse_evals=total_coarse_evals,
                    max_total_coarse_evals=config.max_total_coarse_evals,
                    total_hf_evals=total_hf_evals,
                    max_hf_evals=max_hf_evals,
                    conv=conv,
                    final=final,
                )

            if checkpoint is not None and not final and time.monotonic() - last_save >= _SAVE_EVERY:
                progress = (states, blocks, coarse_evals_per_chain, hf_evals_per_chain, rounds_run, stable_streak)
                _save_progress(checkpoint, {"key": key, "progress": progress})
                last_save = time.monotonic()

            if final:
                return {
                    "chains": chains_so_far,
                    "rounds_run": rounds_run,
                    "coarse_evals_per_chain": coarse_evals_per_chain,
                    "total_coarse_evals": total_coarse_evals,
                    "hf_evals_per_chain": hf_evals_per_chain,
                    "total_hf_evals": total_hf_evals,
                    "stop_reason": _stop_reason(converged=bool(conv["converged"]), hf_cap_hit=hf_cap_hit),
                    "final_states": states,
                    **conv,
                }
