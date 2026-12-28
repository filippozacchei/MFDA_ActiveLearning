from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from gp_active_mcmc.verification.design import build_initial_surrogate
from gp_active_mcmc.verification.harness import (
    _chain_starts,
    run_convergence_driven_comparison,
    run_hf_only_reference,
)
from gp_active_mcmc.verification.methods import (
    _advance_adaptive_phase,
    _begin_adaptive_phase,
    _init_hf_only_state,
)
from gp_active_mcmc.verification.rounds import ConvergenceConfig, run_until_rhat_converged

_T = np.linspace(0.0, 1.0, 15)

# See test_verification_methods.py for why this is needed (pre-existing, unrelated
# tinyDA-version mismatch, only ever surfaced by tests that call it for real).
_IGNORE_SUBSAMPLING_RATE_DEPRECATION = pytest.mark.filterwarnings(
    "ignore:.*subsampling_rate has been deprecated.*:UserWarning"
)

# With this few real MCMC samples (tiny chunk_size/n_coarse_evals, deliberately kept
# small for test speed), a chain occasionally has exactly zero within-window sample
# variance for one of arviz.rhat's candidate burn-ins, which arviz turns into a
# genuine (if benign) `RuntimeWarning: divide by zero` -- turned into a hard failure
# only because of this repo's own `filterwarnings = ["error", ...]` pytest config.
# Confirmed pre-existing and unrelated to this refactor: the same underlying
# tiny-sample-count non-determinism was directly observed (running the exact same
# post-refactor code twice in a row) while verifying the msd_methods.py ->
# gp_active_mcmc.verification move didn't change behavior.
_IGNORE_RHAT_DIVIDE_BY_ZERO = pytest.mark.filterwarnings(
    "ignore:divide by zero encountered in scalar divide:RuntimeWarning"
)


def _hf_forward(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    return np.exp(-theta[0] * _T) * np.sin(2 * np.pi * theta[1] * _T)


@dataclass
class _Problem:
    prior: Any
    theta_true: np.ndarray
    y_obs: np.ndarray
    sigma_obs: float
    hf_forward: Any
    param_names: tuple[str, ...]


def _make_problem() -> _Problem:
    prior = multivariate_normal(mean=[1.0, 1.0], cov=np.eye(2) * 0.09)
    rng = np.random.default_rng(0)
    theta_true = np.asarray(prior.rvs(random_state=rng), dtype=float)
    return _Problem(
        prior=prior, theta_true=theta_true, y_obs=_hf_forward(theta_true), sigma_obs=0.05, hf_forward=_hf_forward,
        param_names=("a", "b"),
    )


@_IGNORE_RHAT_DIVIDE_BY_ZERO
def test_run_until_rhat_converged_stops_on_max_total_coarse_evals_cap() -> None:
    problem = _make_problem()
    init_fns = [
        (lambda i=i: _init_hf_only_state(problem, seed=3000 + i)) for i in range(2)
    ]
    config = ConvergenceConfig(chunk_size=10, max_total_coarse_evals=25, rhat_threshold=1e-9, n_jobs=1)
    result = run_until_rhat_converged(init_fns, config=config, param_names=("a", "b"), verbose=False)
    assert result["stop_reason"] == "max_coarse_evals"
    assert not result["converged"]
    assert result["total_coarse_evals"] >= 25


@_IGNORE_RHAT_DIVIDE_BY_ZERO
def test_run_until_rhat_converged_stops_on_max_hf_evals_cap() -> None:
    problem = _make_problem()
    # hf_only states use HF on every single coarse step, so hf_evals_per_chain tracks
    # coarse_evals_per_chain 1:1 -- a max_hf_evals well below max_total_coarse_evals
    # must be what actually stops the loop.
    init_fns = [
        (lambda i=i: _init_hf_only_state(problem, seed=4000 + i)) for i in range(2)
    ]
    config = ConvergenceConfig(chunk_size=10, max_total_coarse_evals=1000, rhat_threshold=1e-9, n_jobs=1)
    result = run_until_rhat_converged(
        init_fns, config=config, param_names=("a", "b"), max_hf_evals=15, verbose=False,
    )
    assert result["stop_reason"] == "max_hf_evals"
    assert result["total_hf_evals"] >= 15


@_IGNORE_RHAT_DIVIDE_BY_ZERO
@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_run_convergence_driven_comparison_methods_param_restricts_execution() -> None:
    problem = _make_problem()
    rng = np.random.default_rng(5)
    seed_X = np.asarray([problem.prior.rvs(random_state=rng) for _ in range(6)], dtype=float)
    seed_surrogate, _X, _Y = build_initial_surrogate(problem, rng, n_init=6, kernel="rbf")

    convergence = ConvergenceConfig(chunk_size=10, max_total_coarse_evals=20, rhat_threshold=1e-9, min_ess=1.0, n_jobs=1)
    results, chains_by_method, surrogates_by_method = run_convergence_driven_comparison(
        problem, seed_X=seed_X, seed_surrogate=seed_surrogate,
        n_chains=2, gamma_threshold=1e6, max_adapt_coarse_evals=15,
        convergence=convergence, methods=("hf_only",), seed_base=5000,
    )
    assert set(results.keys()) == {"hf_only"}
    assert set(chains_by_method.keys()) == {"hf_only"}
    assert surrogates_by_method == {}


@_IGNORE_RHAT_DIVIDE_BY_ZERO
@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_run_convergence_driven_comparison_adaptive_stm_dict_keys() -> None:
    problem = _make_problem()
    rng = np.random.default_rng(6)
    seed_X = np.asarray([problem.prior.rvs(random_state=rng) for _ in range(6)], dtype=float)
    seed_surrogate, _X, _Y = build_initial_surrogate(problem, rng, n_init=6, kernel="rbf")

    convergence = ConvergenceConfig(chunk_size=10, max_total_coarse_evals=20, rhat_threshold=1e-9, min_ess=1.0, n_jobs=1)
    results, chains_by_method, surrogates_by_method = run_convergence_driven_comparison(
        problem, seed_X=seed_X, seed_surrogate=seed_surrogate,
        n_chains=2, gamma_threshold=1e6, max_adapt_coarse_evals=15,
        convergence=convergence, methods=("hf_only", "adaptive_stm"),
        seed_base=6000,
    )
    assert "adaptive_stm" in results
    assert "ours" not in results
    assert "adaptive_stm_adapt" in chains_by_method
    assert "adaptive_stm" in chains_by_method
    assert "adaptive_stm" in surrogates_by_method


def _small_comparison(n_jobs: int, **kwargs: Any) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    problem = _make_problem()
    surrogate, X, _Y = build_initial_surrogate(problem, np.random.default_rng(5), n_init=8, kernel="rbf")
    config = ConvergenceConfig(chunk_size=20, max_total_coarse_evals=40, rhat_threshold=1e-9, min_ess=1.0, n_jobs=n_jobs)
    results, chains, _ = run_convergence_driven_comparison(
        problem, seed_X=X, seed_surrogate=surrogate, n_chains=2, gamma_threshold=0.01, max_adapt_coarse_evals=40,
        max_subchain=5, convergence=config, seed_base=7000, **kwargs,
    )
    return results, chains


@_IGNORE_RHAT_DIVIDE_BY_ZERO
@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_comparison_is_reproducible_and_independent_of_n_jobs() -> None:
    np.random.seed(1)
    results, first = _small_comparison(1)
    after = np.random.get_state()[1].copy()
    np.random.seed(2)
    _, second = _small_comparison(2)

    for method in ("hf_only", "adaptive_surrogate_mcmc", "adaptive_stm"):
        for a, b in zip(first[method], second[method], strict=True):
            np.testing.assert_array_equal(a.samples, b.samples)
        assert not np.array_equal(first[method][0].samples, first[method][1].samples)
    # The caller's own global random state is left as it was.
    np.random.seed(1)
    np.testing.assert_array_equal(after, np.random.get_state()[1])

    # HF solves of the adaptive phase are part of the total.
    pooled = results["adaptive_stm"]["pooled"]
    adapt = [meta["n_hf"] for meta in results["adaptive_stm"]["adapt_metas"]]
    assert min(adapt) > 0 and pooled["n_adapt_hf"] == adapt
    assert pooled["n_hf_calls"] == 8 + sum(adapt) + pooled["n_hf_calls_online"]


@_IGNORE_RHAT_DIVIDE_BY_ZERO
@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_shared_adaptive_phase_counts_hf_once_and_gives_different_chains() -> None:
    results, chains = _small_comparison(1, methods=("adaptive_stm",), shared_adaptive_stm_phase=True)
    adapt = results["adaptive_stm"]["adapt_metas"][0]["n_hf"]
    assert results["adaptive_stm"]["pooled"]["n_adapt_hf"] == [adapt, 0]
    a, b = chains["adaptive_stm"]
    assert not np.array_equal(a.samples, b.samples)


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_adaptive_phase_counts_every_solver_call_once() -> None:
    problem = _make_problem()
    surrogate, _X, _Y = build_initial_surrogate(problem, np.random.default_rng(5), n_init=8, kernel="rbf")
    calls: list[np.ndarray] = []

    def counted(theta: np.ndarray) -> np.ndarray:
        calls.append(np.array(theta))
        return _hf_forward(theta)

    problem.hf_forward = counted
    phase = _begin_adaptive_phase(problem, surrogate=surrogate, gamma_threshold=0.01, seed=1, max_subchain=5)
    for budget in (20, 40, 60):  # stopping and resuming must not lose or repeat a solve
        phase = _advance_adaptive_phase(phase, max_coarse_evals=budget, stop_check=lambda: False, chunk_size=10)
    assert phase.n_hf == len(calls) > 0


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_subchains_can_be_longer_than_a_chunk() -> None:
    problem = _make_problem()
    surrogate, _X, _Y = build_initial_surrogate(problem, np.random.default_rng(5), n_init=8, kernel="rbf")
    phase = _begin_adaptive_phase(problem, surrogate=surrogate, gamma_threshold=1e6, seed=1, max_subchain=250)
    phase.hook.state.subchain_length = 250
    phase = _advance_adaptive_phase(phase, max_coarse_evals=1_000, stop_check=lambda: True, chunk_size=100)
    assert phase.coarse_evals_used == 250 and phase.n_hf <= 2  # one whole subchain, not cut at 100 steps


def test_chain_starts_differ_by_default_and_accept_explicit_points() -> None:
    problem = _make_problem()
    starts = _chain_starts(problem, None, n_chains=3, seed_base=0)
    assert starts.shape == (3, 2) and len(np.unique(starts, axis=0)) == 3
    np.testing.assert_array_equal(starts, _chain_starts(problem, None, n_chains=3, seed_base=0))
    np.testing.assert_array_equal(_chain_starts(problem, starts[0], n_chains=2, seed_base=0), starts[[0, 0]])
    with pytest.raises(ValueError, match="one row per chain"):
        _chain_starts(problem, starts, n_chains=2, seed_base=0)


def test_interrupted_hf_reference_continues_exactly(tmp_path, monkeypatch) -> None:
    """A run killed between rounds gives the same chains as one that was never stopped."""
    from gp_active_mcmc.verification import rounds

    config = ConvergenceConfig(chunk_size=20, max_total_coarse_evals=120, rhat_threshold=1.0, burn_in_fraction=0.1)
    problem = _make_problem()
    problem.hf_forward = lambda theta: _hf_forward(theta)  # plain pickle cannot store this one
    run = lambda **kw: run_hf_only_reference(problem, n_chains=2, convergence=config, seed_base=5, **kw)
    _, whole = run()

    file, calls, check = tmp_path / "run.partial", [], rounds._check_round_convergence
    monkeypatch.setattr(rounds, "_SAVE_EVERY", 0.0)

    def killed_in_round_4(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return check(*args, **kwargs)

    monkeypatch.setattr(rounds, "_check_round_convergence", killed_in_round_4)
    with pytest.raises(KeyboardInterrupt):
        run(checkpoint=file)
    monkeypatch.setattr(rounds, "_check_round_convergence", check)
    summary, resumed = run(checkpoint=file)
    assert summary["rounds_run"] == 6
    for a, b in zip(whole, resumed, strict=True):
        np.testing.assert_array_equal(a.samples, b.samples)
