"""Offline/seed surrogate construction shared by every surrogate-based method."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gp_active_mcmc.surrogates import (
    POD,
    MultiOutputGP,
    PODGPSurrogate,
    pod_energy,
    select_pod_rank,
)
from gp_active_mcmc.surrogates.gp import KernelName
from gp_active_mcmc.verification.problem import Problem

FloatArray = NDArray[np.float64]

__all__ = [
    "DEFAULT_ONLINE_LEARNING",
    "OnlineLearningConfig",
    "PODRankSelection",
    "active_learning_offline_design",
    "build_initial_surrogate",
    "select_pod_rank_and_seed_design",
]


@dataclass(frozen=True)
class OnlineLearningConfig:
    """How an online-learning surrogate's POD basis and GP hyperparameters get
    refreshed as new HF points arrive, and how the adaptively-re-derived POD rank
    (`PODGPSurrogate.refit_pod`/`.adaptive_rank` -- always on, the methodological
    default) is tuned. Shared by every `adaptive_surrogate_mcmc`/`adaptive_stm` call
    site -- this just bundles those knobs into one value instead of four.
    """

    pod_refit_every: int | None = None  # refit every N accumulated HF points; None disables refitting
    pod_refit_max: int | None = None  # cap on total refit_pod() calls per surrogate lifetime; None = unbounded
    rank_energy_threshold: float = 0.999  # cumulative-energy threshold refit_pod() uses to pick the rank
    rank_max: int | None = None  # upper bound on the adaptively-derived rank; None = no bound
    # One accuracy setting for both the POD rank and the end of `adaptive_stm`'s adaptive
    # phase, roughly the tolerated log-likelihood error of the surrogate. None keeps
    # `rank_energy_threshold` and a target RMSE of `sigma_obs`. With tau, the target RMSE is
    # tau * sigma_obs / sqrt(m), and the discarded POD modes may use at most half of it.
    tau: float | None = None
    # Consecutive accuracy checks (one every 5 HF corrections) `adaptive_stm` must pass
    # before its adaptive phase ends.
    patience: int = 5
    # If set, `adaptive_stm`'s chains adapt in rounds and all stop together, once every
    # surrogate passes its checks and R-hat across the chains (second half of their samples)
    # is at most this value for every parameter. The chains only share samples, for this test;
    # surrogates and proposals stay separate. For M chains R-hat is about sqrt(1 + M / ESS), so 1.1 with
    # 4 chains means roughly 20 effective samples. None: each chain stops on its own checks.
    adapt_rhat: float | None = None
    # If set (needs `adapt_rhat`), the chains train one common surrogate: every `share_every`
    # surrogate steps, the HF points of all chains join it and every chain continues from a copy.
    # It is refitted every `pod_refit_every` points, without the `pod_refit_max` limit. Proposals
    # stay separate. None: one surrogate per chain.
    share_every: int | None = None
    # If set (needs `adapt_rhat`), training is given up, without having converged, at the end of
    # the round in which one surrogate reaches this many HF points, initial ones included.
    max_training_points: int | None = None
    # If True, `adaptive_stm`'s surrogates change only between subchains, never inside one, so every
    # HF correction of the training is exact (`ActiveMCMCModel.defer_updates`).
    defer_updates: bool = False
    hf_when_uncertain: bool = False  # with `defer_updates`: `ActiveMCMCModel.hf_when_uncertain`
    # `AdaptiveSubchainControl.error_memory` of `adaptive_stm`: None, or the weight of the past errors.
    error_memory: float | None = None
    # `AdaptiveSubchainControl.length_from_error`. The first subchain then has one step, and sampling
    # uses the longest subchain, whatever the last error was.
    length_from_error: bool = False
    # If True, the proposal too changes only between subchains, in the training and in sampling.
    defer_proposal: bool = False

    def __post_init__(self) -> None:
        if self.patience <= 0:
            raise ValueError("patience must be positive.")
        if self.adapt_rhat is not None and self.adapt_rhat <= 1.0:
            raise ValueError("adapt_rhat must be greater than 1.")
        if self.share_every is not None and (self.share_every <= 0 or self.adapt_rhat is None):
            raise ValueError("share_every must be positive and needs adapt_rhat.")
        if self.tau is not None and self.tau <= 0:
            raise ValueError("tau must be positive.")


# The "no refitting" default, as a module-level singleton (not a fresh call in every
# signature) so ruff's B008 doesn't flag `OnlineLearningConfig()` as a mutable-looking
# default -- it's frozen, so sharing one instance across every caller is safe.
DEFAULT_ONLINE_LEARNING = OnlineLearningConfig()


def _pod_error_tol(sigma_obs: float, tau: float | None) -> float | None:
    """`select_pod_rank`'s tolerance for a given `tau`: the discarded modes may use at most
    half of the RMSE allowed by `_target_rmse`. In Euclidean norm this is
    ``sqrt(m) * _target_rmse / 2 = tau * sigma_obs / 2``, whatever the number of outputs."""
    return None if tau is None else 0.5 * tau * sigma_obs


def _target_rmse(problem: Problem, tau: float | None) -> float:
    """LF-HF RMSE below which the surrogate counts as accurate. `sigma_obs` by default.
    With `tau`, ``tau * sigma_obs / sqrt(m)`` for `m` observations: small errors add up over
    all observations, so this keeps the log-likelihood error of order `tau`."""
    return problem.sigma_obs if tau is None else tau * problem.sigma_obs / float(np.sqrt(len(problem.y_obs)))


def _adaptive_pod_rank(
    Y: FloatArray, *, n_current: int, energy_threshold: float, r_max_cap: int | None, error_tol: float | None = None
) -> int:
    """POD rank for a plain HF sample, by the same criterion (`select_pod_rank`) that
    `PODGPSurrogate.refit_pod` uses online. `r_max_cap` (`None`: no cap) and `n_current`
    (the sample size) additionally bound the returned rank."""
    r_max = n_current - 1 if r_max_cap is None else min(r_max_cap, n_current - 1)
    return select_pod_rank(Y, energy_threshold=energy_threshold, error_tol=error_tol, r_max=r_max)


def build_initial_surrogate(
    problem: Problem,
    rng: np.random.Generator,
    *,
    n_init: int,
    kernel: KernelName,
    rank_energy_threshold: float = 0.999,
    rank_max: int | None = None,
    tau: float | None = None,
) -> tuple[PODGPSurrogate, FloatArray, FloatArray]:
    """Draws an `n_init`-point offline seed design and fits the shared surrogate every
    surrogate-based method starts learning from, at a POD rank adaptively derived from
    that seed sample (`_adaptive_pod_rank` -- there's no fixed-rank option: every
    surrogate this package builds re-derives its rank, first here and then at every
    `PODGPSurrogate.refit_pod()` call). The GP's `n_retrain_max` is fixed at 0:
    hyperparameters only ever change via a later `refit_pod()` call (see
    `_surrogate_for_online_learning`). Returns the fitted surrogate and the seed
    design's inputs/outputs (shapes ``(n_init, d)`` and ``(n_init, n_obs)``)."""
    X = np.asarray([problem.prior.rvs(random_state=rng) for _ in range(n_init)], dtype=float)
    Y = np.asarray([problem.hf_forward(theta) for theta in X], dtype=float)

    pod_rank = _adaptive_pod_rank(
        Y, n_current=n_init, energy_threshold=rank_energy_threshold, r_max_cap=rank_max,
        error_tol=_pod_error_tol(problem.sigma_obs, tau),
    )
    pod = POD(rank=pod_rank).fit(Y)
    A = pod.transform(Y)
    gp = MultiOutputGP(X_train=X, Y_train=A, kernel=kernel, ard=True, noise_variance=1e-6, n_retrain_max=0)
    # Seed X_history/Y_history with the design itself so a later refit_pod() draws
    # from the full history, not just points added after this surrogate is copied.
    surrogate = PODGPSurrogate(pod=pod, gp=gp, X_history=X.copy(), Y_history=Y.copy())
    return surrogate, X, Y


@dataclass
class PODRankSelection:
    """Result of `select_pod_rank_and_seed_design`."""

    pod_rank: int  # smallest rank whose cumulative explained energy reaches the requested threshold
    n_init: int  # sample size used, equal to X.shape[0]
    X: FloatArray  # the HF sample, reusable as-is as build_initial_surrogate/run_pretrained's seed_X/seed_Y
    Y: FloatArray
    energy_curve: FloatArray  # cumulative explained energy; index r - 1 corresponds to rank r


def select_pod_rank_and_seed_design(
    problem: Problem,
    rng: np.random.Generator,
    *,
    n_init: int = 60,
    energy_threshold: float = 0.999,
    r_max_cap: int | None = None,
) -> PODRankSelection:
    """Picks a POD rank from a single, plain `n_init`-size HF sample -- a one-shot
    model-selection step, not part of any method's active-learning budget. Rank is the
    smallest one whose cumulative explained energy (`gp_active_mcmc.surrogates.pod_energy`)
    reaches `energy_threshold`, optionally capped by `r_max_cap`. The sample doubles
    as the seed design (`X`/`Y`) passed to every method. Raises `ValueError` if
    `energy_threshold` isn't in ``(0, 1)``."""
    if not 0 < energy_threshold < 1:
        raise ValueError("energy_threshold must be in (0, 1).")

    X = np.asarray([problem.prior.rvs(random_state=rng) for _ in range(n_init)], dtype=float)
    Y = np.asarray([problem.hf_forward(theta) for theta in X], dtype=float)

    r_max = max(1, min(n_init - 1, Y.shape[1]) if r_max_cap is None else min(r_max_cap, n_init - 1, Y.shape[1]))
    energy_curve = pod_energy(Y, r_max=r_max)
    pod_rank = int(np.searchsorted(energy_curve, energy_threshold) + 1)
    pod_rank = min(pod_rank, r_max)

    return PODRankSelection(pod_rank=pod_rank, n_init=n_init, X=X, Y=Y, energy_curve=energy_curve)


def _surrogate_for_online_learning(
    surrogate: PODGPSurrogate, config: OnlineLearningConfig, *, sigma_obs: float
) -> PODGPSurrogate:
    """Deep-copies `surrogate` for a replicate that will call `.update()` during MCMC,
    applying `config`'s refit/rank settings to the copy's matching fields."""
    lf = copy.deepcopy(surrogate)
    lf.pod_refit_every = config.pod_refit_every
    # The common surrogate gathers the points of all chains, so a limit meant for one chain would
    # freeze its modes too early. Refits cost no HF solves.
    lf.pod_refit_max = None if config.share_every is not None else config.pod_refit_max
    lf.rank_energy_threshold = config.rank_energy_threshold
    lf.rank_max = config.rank_max
    lf.pod_error_tol = _pod_error_tol(sigma_obs, config.tau)
    return lf


def active_learning_offline_design(
    problem: Problem,
    seed_X: FloatArray,
    seed_Y: FloatArray,
    *,
    gamma_threshold: float,
    kernel: KernelName,
    rng: np.random.Generator,
    candidate_pool_size: int = 500,
    batch_size: int = 25,
    max_total_budget: int = 10_000,
    n_validation: int = 10000,
    rank_energy_threshold: float = 0.999,
    rank_max: int | None = None,
    pod_refit_every: int | None = None,
    pod_refit_max: int | None = None,
    tau: float | None = None,
    weight_by_prior: bool = False,
    stop_at_limit: bool = True,
    callback: Callable[[PODGPSurrogate], None] | None = None,
) -> PODGPSurrogate:
    """Greedy max-predictive-variance acquisition, purely offline (no MCMC path).

    Refitting is delegated entirely to `PODGPSurrogate.update()`/`.refit_pod()` -- the
    same mechanism the *online* path (`_surrogate_for_online_learning`) uses -- instead
    of this function doing its own from-scratch POD+GP rebuild. `pod_refit_every`
    defaults to `batch_size` (refit once per acquired batch, matching this function's
    own prior unconditional-every-batch behaviour exactly) and `pod_refit_max` defaults
    to `None` (unbounded, also matching prior behaviour); pass `online_learning`'s
    values explicitly (as `run_training_cost_comparison` does) to make the offline
    design's refit cadence actually match what the online adaptive phase uses for the
    same comparison, rather than merely being *capable* of matching it.

    Stops when the predicted RMSE is within the limit at every validation point. The limit
    is `_target_rmse` with `tau` (the one the online path uses), `gamma_threshold` without.
    `max_total_budget` is only a safety cap. `weight_by_prior` multiplies the acquired variance
    by the prior density: without it, an unbounded prior sends most points to its tails.
    `stop_at_limit=False` always spends the whole budget. `callback` sees the surrogate after
    the seed design and after every batch.
    """
    val_grid = np.asarray(problem.prior.rvs(size=n_validation, random_state=rng), dtype=float)

    limit = gamma_threshold if tau is None else _target_rmse(problem, tau)
    error_tol = _pod_error_tol(problem.sigma_obs, tau)
    pod_rank = _adaptive_pod_rank(
        seed_Y, n_current=seed_X.shape[0], energy_threshold=rank_energy_threshold, r_max_cap=rank_max,
        error_tol=error_tol,
    )
    pod = POD(rank=pod_rank).fit(seed_Y)
    A = pod.transform(seed_Y)
    gp = MultiOutputGP(X_train=seed_X, Y_train=A, kernel=kernel, ard=True, noise_variance=1e-6)
    surrogate = PODGPSurrogate(
        pod=pod, gp=gp, X_history=seed_X.copy(), Y_history=seed_Y.copy(),
        pod_refit_every=batch_size if pod_refit_every is None else pod_refit_every,
        pod_refit_max=pod_refit_max,
        rank_energy_threshold=rank_energy_threshold, rank_max=rank_max, pod_error_tol=error_tol,
    )

    n_current = seed_X.shape[0]
    if callback is not None:
        callback(surrogate)
    while n_current < max_total_budget:
        if stop_at_limit and float(np.max(surrogate.predict(val_grid)[1].mean(axis=1))) <= limit**2:
            break

        b = min(batch_size, max_total_budget - n_current)
        for _ in range(b):
            pool = np.asarray(problem.prior.rvs(size=candidate_pool_size, random_state=rng), dtype=float)
            _mean, var = surrogate.predict(pool)
            score = var.mean(axis=1)
            if weight_by_prior:
                score = score * np.exp(np.asarray(problem.prior.logpdf(pool), dtype=float))
            theta_new = pool[int(np.argmax(score))]
            y_new = problem.hf_forward(theta_new)
            # Updating immediately (rather than after the whole batch, as the old
            # from-scratch-rebuild version effectively did) also means later picks
            # within this same batch see this point's effect on predictive variance,
            # instead of every pick in a batch scoring against the same stale surrogate.
            surrogate.update(theta_new, y_new)

        n_current += b
        if callback is not None:
            callback(surrogate)

    return surrogate
