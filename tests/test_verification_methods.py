from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from gp_active_mcmc.inference import AdaptiveSubchainControl
from gp_active_mcmc.verification import methods
from gp_active_mcmc.verification.design import OnlineLearningConfig, build_initial_surrogate
from gp_active_mcmc.verification.harness import (
    _init_adaptive_stm_production_states_independent,
    run_convergence_driven_comparison,
)
from gp_active_mcmc.verification.methods import (
    _SEED_OFFSETS,
    _init_adaptive_stm_production_state,
    run_adaptive_stm,
    run_hf_only,
    run_pretrained,
    run_training_cost_comparison,
)
from gp_active_mcmc.verification.rounds import ConvergenceConfig

_T = np.linspace(0.0, 1.0, 15)

# gp_active_mcmc.inference.sampling.sample_active_chain calls tinyDA's tda.sample()
# with the now-deprecated `subsampling_rate` kwarg (tinyDA 0.9.21 prefers
# `subchain_length`); every other test in this repo mocks tda.sample rather than
# calling it for real, so this warning has never surfaced before. Pre-existing,
# unrelated to this refactor -- silenced here rather than routed around, since these
# tests deliberately exercise the real tinyDA call path.
_IGNORE_SUBSAMPLING_RATE_DEPRECATION = pytest.mark.filterwarnings(
    "ignore:.*subsampling_rate has been deprecated.*:UserWarning"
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
    param_names: tuple[str, ...] = ("k", "c")


def _make_problem() -> _Problem:
    prior = multivariate_normal(mean=[1.0, 1.0], cov=np.eye(2) * 0.09)
    rng = np.random.default_rng(0)
    theta_true = np.asarray(prior.rvs(random_state=rng), dtype=float)
    return _Problem(
        prior=prior, theta_true=theta_true, y_obs=_hf_forward(theta_true), sigma_obs=0.05, hf_forward=_hf_forward
    )


def test_run_hf_only_returns_chain_of_expected_length() -> None:
    problem = _make_problem()
    chain = run_hf_only(problem, iterations=20, seed=1)
    assert chain.n_steps == 21  # tinyDA echoes initial_parameters as row 0


def test_run_hf_only_used_hf_always_true() -> None:
    problem = _make_problem()
    chain = run_hf_only(problem, iterations=15, seed=2)
    assert chain.extras.used_hf is not None
    assert np.all(chain.extras.used_hf)


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_run_pretrained_returns_trained_surrogate_and_hf_count() -> None:
    problem = _make_problem()
    rng = np.random.default_rng(3)
    seed_X = np.asarray([problem.prior.rvs(random_state=rng) for _ in range(6)], dtype=float)
    seed_Y = np.asarray([problem.hf_forward(x) for x in seed_X], dtype=float)

    chain, n_hf_spent, surrogate = run_pretrained(
        problem, seed_X=seed_X, seed_Y=seed_Y, gamma_threshold=1e6, kernel="rbf",
        iterations=10, seed=4,
    )
    assert n_hf_spent == 6  # gamma_threshold trivially satisfied -> no extra HF points
    assert chain.n_steps == 11
    assert surrogate.gp.n_train == 6


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_run_adaptive_stm_returns_chain_metadata_and_surrogate() -> None:
    problem = _make_problem()
    rng = np.random.default_rng(7)
    surrogate, _X, _Y = build_initial_surrogate(problem, rng, n_init=6, kernel="rbf")

    chain, meta, updated = run_adaptive_stm(
        problem, surrogate=surrogate, gamma_threshold=1e6, n_coarse_evals=30, max_adapt_coarse_evals=30, seed=8,
    )
    assert meta["phase"] in {"adapt_only", "adapt_then_production"}
    assert meta["n_adapt_samples"] > 0
    assert chain.n_steps > 0
    assert updated is not surrogate


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_run_training_cost_comparison_return_type() -> None:
    # Regression test: this function must return a 2-tuple (dict, PODGPSurrogate), not
    # a bare dict -- its declared return type was silently wrong before this move (the
    # code has always returned a tuple; only the annotation was stale, invisible
    # because examples/ was never mypy-checked).
    problem = _make_problem()
    rng = np.random.default_rng(9)
    seed_X = np.asarray([problem.prior.rvs(random_state=rng) for _ in range(6)], dtype=float)
    seed_Y = np.asarray([problem.hf_forward(x) for x in seed_X], dtype=float)
    seed_surrogate, _X, _Y = build_initial_surrogate(problem, rng, n_init=6, kernel="rbf")

    result = run_training_cost_comparison(
        problem, seed_X=seed_X, seed_Y=seed_Y, seed_surrogate=seed_surrogate, gamma_threshold=1e6,
        kernel="rbf", max_adapt_coarse_evals=20, seed_base=1000,
    )
    assert isinstance(result, tuple)
    assert len(result) == 2
    metrics, offline_surrogate = result
    assert isinstance(metrics, dict)
    assert "offline" in metrics and "online" in metrics
    assert offline_surrogate.gp.n_train >= 6


def test_seed_offsets_are_pairwise_disjoint() -> None:
    # Every offset in _SEED_OFFSETS marks the start of a [offset, offset + n) range of
    # per-replicate seeds within one seed_base block (see examples/toy_problem/run.py's
    # SEED_STRIDE for how seed_base itself is chosen per problem instance). If two
    # offsets were closer together than any real --n-chains, two methods could silently
    # draw identical seeds within the same seed_base -- this is the invariant that
    # would otherwise break without any test noticing.
    plausible_max_n_chains = 50  # generous: run.py's --n-chains defaults to 5
    offsets = sorted(_SEED_OFFSETS.values())
    for lower, upper in itertools.pairwise(offsets):
        assert upper - lower >= plausible_max_n_chains, (
            f"seed offsets {lower} and {upper} are closer than {plausible_max_n_chains} apart"
        )


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_tau_sets_both_pod_tolerance_and_target_error(monkeypatch: pytest.MonkeyPatch) -> None:
    targets: list[float] = []

    def recording_control(**kwargs: Any) -> AdaptiveSubchainControl:
        targets.append(kwargs["target_error"])
        return AdaptiveSubchainControl(**kwargs)

    monkeypatch.setattr(methods, "AdaptiveSubchainControl", recording_control)
    problem = _make_problem()
    surrogate, _X, _Y = build_initial_surrogate(problem, np.random.default_rng(0), n_init=8, kernel="rbf", tau=0.5)

    def adapted(tau: float | None) -> tuple[float, float | None]:
        state, _meta, _chain = _init_adaptive_stm_production_state(
            problem, surrogate=surrogate, gamma_threshold=0.005, max_adapt_coarse_evals=20, seed=0,
            online_learning=OnlineLearningConfig(tau=tau),
        )
        assert state.model is not None
        return targets[-1], state.model.lf_model.pod_error_tol

    assert adapted(None) == (problem.sigma_obs, None)
    target, pod_tol = adapted(0.5)
    assert target == pytest.approx(0.5 * problem.sigma_obs / np.sqrt(len(_T)))
    assert pod_tol == pytest.approx(0.5 * np.sqrt(len(_T)) * target)  # half of the allowed RMSE, as a norm

    with pytest.raises(ValueError, match="tau"):
        OnlineLearningConfig(tau=0.0)


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_patience_is_the_number_of_checks_that_end_adaptation() -> None:
    problem = _make_problem()
    surrogate, _X, _Y = build_initial_surrogate(problem, np.random.default_rng(0), n_init=8, kernel="rbf")

    def adapted(config: OnlineLearningConfig) -> tuple[dict[str, Any], Any]:
        _state, meta, chain = _init_adaptive_stm_production_state(
            problem, surrogate=surrogate, gamma_threshold=0.005, max_adapt_coarse_evals=5_000, seed=0,
            online_learning=config, max_subchain=5,
        )
        return meta, chain.samples

    default, samples = adapted(OnlineLearningConfig())
    same, samples_5 = adapted(OnlineLearningConfig(patience=5))
    longer, samples_15 = adapted(OnlineLearningConfig(patience=15))
    np.testing.assert_array_equal(samples, samples_5)
    assert default["converged_adaptive"] and longer["converged_adaptive"]
    assert longer["n_hf"] > default["n_hf"] == same["n_hf"]
    np.testing.assert_array_equal(samples_15[: len(samples)], samples)  # only the stopping point moves

    with pytest.raises(ValueError, match="patience"):
        OnlineLearningConfig(patience=0)


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
def test_pretrained_is_shared_frozen_and_hf_corrected() -> None:
    problem = _make_problem()
    surrogate, X, _Y = build_initial_surrogate(problem, np.random.default_rng(0), n_init=8, kernel="rbf")
    results, chains, surrogates = run_convergence_driven_comparison(
        problem, seed_X=X, seed_surrogate=surrogate, n_chains=2, gamma_threshold=1e-9, max_adapt_coarse_evals=50,
        convergence=ConvergenceConfig(chunk_size=200, max_total_coarse_evals=400), methods=("pretrained",),
        max_subchain=5, pretrained_budget=12,
    )
    (trained,) = surrogates["pretrained"]
    assert trained.gp.n_train == 12  # the unreachable threshold leaves the budget in charge
    assert surrogate.gp.n_train == 8  # the shared seed surrogate is untouched
    solves = [int(np.sum(c.extras.used_hf)) for c in chains["pretrained"]]
    assert solves == [1 + 400 // 5] * 2  # the start, then one HF solve per subchain
    pooled = results["pretrained"]["pooled"]
    assert pooled["n_hf_calls"] == 12 + sum(solves)  # training is paid once, not once per chain


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_adapt_rhat_ends_all_adaptive_phases_together(n_jobs: int) -> None:
    problem = _make_problem()
    surrogate, _X, _Y = build_initial_surrogate(problem, np.random.default_rng(0), n_init=8, kernel="rbf")
    starts = np.asarray([problem.prior.rvs(random_state=np.random.default_rng(i)) for i in range(3)], dtype=float)

    def adapted(config: OnlineLearningConfig, budget: int = 5_000) -> list[Any]:
        return _init_adaptive_stm_production_states_independent(
            problem, surrogate=surrogate, gamma_threshold=0.005, max_adapt_coarse_evals=budget, seed_base=0,
            n_chains=3, theta0=starts, online_learning=config, max_subchain=5, n_jobs=n_jobs, parallel_backend=None,
        )

    alone = adapted(OnlineLearningConfig())
    together = adapted(OnlineLearningConfig(adapt_rhat=1.1))
    assert all(meta["converged_adaptive"] and meta["adapt_rhat"] <= 1.1 for _state, meta, _chain in together)
    assert len({meta["adapt_coarse_evals_used"] for _state, meta, _chain in together}) == 1
    for (_s, _m, chain), (_state, meta, longer) in zip(alone, together, strict=True):
        assert longer.n_steps >= chain.n_steps
        np.testing.assert_array_equal(longer.samples[: chain.n_steps], chain.samples)  # rounds do not alter the chain
        assert meta["n_hf"] == _state.model.lf_model.gp.n_train - 8  # every solve is learned

    # A threshold that cannot be met: the budget ends the phase, and that is reported.
    impossible = adapted(OnlineLearningConfig(adapt_rhat=1.0 + 1e-12), budget=1_000)
    assert not any(meta["converged_adaptive"] for _state, meta, _chain in impossible)
    assert all(meta["adapt_coarse_evals_used"] == 1_000 for _state, meta, _chain in impossible)

    with pytest.raises(ValueError, match="adapt_rhat"):
        OnlineLearningConfig(adapt_rhat=1.0)


@_IGNORE_SUBSAMPLING_RATE_DEPRECATION
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_share_every_trains_one_common_surrogate(n_jobs: int) -> None:
    problem = _make_problem()
    surrogate, X, _Y = build_initial_surrogate(problem, np.random.default_rng(0), n_init=8, kernel="rbf")
    starts = np.asarray([problem.prior.rvs(random_state=np.random.default_rng(i)) for i in range(3)], dtype=float)
    phases = _init_adaptive_stm_production_states_independent(
        problem, surrogate=surrogate, gamma_threshold=0.005, max_adapt_coarse_evals=5_000, seed_base=0,
        n_chains=3, theta0=starts, online_learning=OnlineLearningConfig(adapt_rhat=1.1, share_every=50, pod_refit_every=5, pod_refit_max=1),
        max_subchain=5, n_jobs=n_jobs, parallel_backend=None,
    )
    assert all(meta["converged_adaptive"] for _state, meta, _chain in phases)
    histories = [state.model.lf_model.X_history for state, _meta, _chain in phases]
    for other in histories[1:]:
        np.testing.assert_array_equal(histories[0], other)
    np.testing.assert_array_equal(histories[0][: len(X)], X)
    assert len(histories[0]) == len(X) + sum(meta["n_hf"] for _state, meta, _chain in phases)  # every solve, once
    assert surrogate.gp.n_train == len(X)  # the shared seed surrogate is untouched
    assert len({id(state.model.lf_model) for state, _meta, _chain in phases}) == 3
    assert phases[0][0].model.lf_model._pod_refit_count == (len(histories[0]) - len(X)) // 5  # no refit limit

    with pytest.raises(ValueError, match="share_every"):
        OnlineLearningConfig(share_every=50)
