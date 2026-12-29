"""The method of Riccius et al. (2026), arXiv:2411.13361, Algorithm 1: MCMC on a Gaussian process of
the log-likelihood that is trained online.

The HF model is called where the predictive variance of the log-likelihood is above `gamma_v`; nothing
corrects the posterior. As in the paper, the GP has zero mean and a squared-exponential kernel with one
length scale, its hyperparameters are fitted again when the marginal likelihood has changed by more
than a factor `RETRAIN`, and are fixed after `BURN_IN` steps. For a fair comparison, everything else is
that of our studies and not of the paper: initial points and starts from the prior, the adaptive random
walk, one surrogate per chain, the convergence test, and the limit on the points of a surrogate.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import joblib
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize

from gp_active_mcmc.inference import MCMCChain
from gp_active_mcmc.verification.rounds import ConvergenceConfig, _check_round_convergence
from gp_active_mcmc.verification.sampling import make_proposal

RETRAIN = 2.5  # gamma_L in the paper
BURN_IN = 5_000  # steps after which the hyperparameters are fixed
FIT_STARTS = 20  # random starts of each fit


def loglike(problem: Any, y: Any) -> float:
    return float(-0.5 * np.sum((problem.y_obs - np.asarray(y)) ** 2) / problem.sigma_obs**2)


class LogLikeGP:
    """`p` holds the logarithms of the kernel variance, the length scale and the noise variance.
    Inputs are scaled by the prior; outputs only for numerical reasons, which changes no result."""

    BOUNDS = ((-5, 25), (-4, 5), (-28, 2))

    def __init__(self, X: np.ndarray, L: Any, centre: np.ndarray, scale: np.ndarray, rng: np.random.Generator) -> None:
        self.centre, self.x_scale, self.rng = centre, scale, rng
        self.X, self.L = np.array(X, dtype=float), np.array(L, dtype=float)
        self.p: np.ndarray | None = None
        self.optimise()

    def _kernel(self, A: np.ndarray, B: np.ndarray, p: np.ndarray) -> np.ndarray:
        d2 = (((A[:, None] - B[None]) / self.x_scale) ** 2).sum(-1)
        return np.asarray(np.exp(p[0] - 0.5 * d2 * np.exp(-2 * p[1])))

    def _objective(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        n, z = len(self.L), self.L / self.y_scale
        K = self._kernel(self.X, self.X, p)
        try:
            chol = np.linalg.cholesky(K + np.exp(p[2]) * np.eye(n))
        except np.linalg.LinAlgError:
            return 1e25, np.zeros(3)
        a = cho_solve((chol, True), z)
        W = np.outer(a, a) - cho_solve((chol, True), np.eye(n))
        gradient = -0.5 * np.array([(W * K).sum(), (W * K * 2 * (p[0] - np.log(np.maximum(K, 1e-300)))).sum(), np.trace(W) * np.exp(p[2])])
        return float(0.5 * z @ a + np.log(np.diag(chol)).sum() + 0.5 * n * np.log(2 * np.pi)), gradient

    def optimise(self) -> None:
        self.y_scale = float(np.std(self.L))
        starts = [np.array([self.rng.uniform(-1, 8), self.rng.uniform(-1.5, 2.5), self.rng.uniform(-25, -5)]) for _ in range(FIT_STARTS)]
        if self.p is not None:
            starts.append(self.p)
        fits = [minimize(self._objective, p, jac=True, method="L-BFGS-B", bounds=self.BOUNDS) for p in starts]
        self.p = np.asarray(min(fits, key=lambda r: r.fun).x)
        self._factorise()

    def _factorise(self) -> None:
        assert self.p is not None
        K, jitter, n, z = self._kernel(self.X, self.X, self.p), np.exp(self.p[2]), len(self.L), self.L / self.y_scale
        while True:
            try:
                self.chol = np.linalg.cholesky(K + jitter * np.eye(n))
                break
            except np.linalg.LinAlgError:
                jitter = max(10 * jitter, 1e-14 * np.exp(self.p[0]))
        self.alpha = cho_solve((self.chol, True), z)
        self.log_marginal = -float(0.5 * z @ self.alpha + np.log(np.diag(self.chol)).sum() + n * (0.5 * np.log(2 * np.pi) + np.log(self.y_scale)))

    def add(self, x: np.ndarray, value: float) -> None:
        self.X, self.L = np.vstack([self.X, x]), np.append(self.L, value)
        self._factorise()

    def predict(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of the log-likelihood."""
        assert self.p is not None
        k = self._kernel(np.atleast_2d(X), self.X, self.p)
        v = solve_triangular(self.chol, k.T, lower=True, check_finite=False)
        return self.y_scale * (k @ self.alpha), self.y_scale**2 * np.maximum(np.exp(self.p[0]) - (v**2).sum(0), 0.0)


def _advance(chain: Any, problem: Any, gamma_v: float, steps: int) -> Any:
    np.random.set_state(chain.rng_state)  # the proposal draws from the global generator
    gp = chain.gp
    for _ in range(steps):
        proposal, previous, accepted, used_hf = chain.proposal.make_proposal(SimpleNamespace(parameters=chain.theta)), chain.theta, False, False
        log_prior = problem.prior.logpdf(proposal)
        if np.isfinite(log_prior):
            value, variance = (float(a[0]) for a in gp.predict(proposal))
            if not variance < gamma_v:
                gp.add(proposal, loglike(problem, problem.hf_forward(proposal)))
                used_hf = True
                if chain.n < BURN_IN and abs(gp.log_marginal / chain.log_marginal) > RETRAIN:
                    gp.optimise()
                    chain.log_marginal = gp.log_marginal
                value, chain.value = (float(a) for a in gp.predict(np.array([proposal, chain.theta]))[0])
            accepted = bool(np.log(np.random.rand()) < value + log_prior - chain.value - problem.prior.logpdf(chain.theta))
        if accepted:
            chain.theta, chain.value = proposal, value
        chain.accepted.append(accepted)
        chain.samples.append(chain.theta)
        chain.used_hf.append(used_hf)
        chain.n += 1
        chain.proposal.adapt(parameters=chain.theta, parameters_previous=previous, accepted=chain.accepted)
    chain.rng_state = np.random.get_state()
    return chain


def run(
    problem: Any, X: np.ndarray, Y: np.ndarray, starts: np.ndarray, *, gamma_v: float, seed: int, config: ConvergenceConfig, max_points: int,
) -> dict[str, Any]:
    """One surrogate per chain, all from the same initial solves `X`, `Y`."""
    prior, L = problem.prior, [loglike(problem, y) for y in Y]
    chains = []
    for i, start in enumerate(np.array(starts, dtype=float)):
        gp = LogLikeGP(X, L, np.asarray(prior.mean), np.sqrt(np.diag(prior.cov)), np.random.default_rng([seed, i]))
        proposal = make_proposal(problem)
        proposal.setup_proposal(parameters=start, posterior=None)
        chains.append(SimpleNamespace(
            gp=gp, proposal=proposal, theta=start, value=float(gp.predict(start)[0][0]), samples=[start], accepted=[], used_hf=[False], n=0,
            log_marginal=gp.log_marginal, rng_state=np.random.RandomState(1_000 * seed + i).get_state(),
        ))
    streak = 0
    with joblib.Parallel(n_jobs=config.n_jobs or 1) as parallel:
        while True:
            chains = parallel(joblib.delayed(_advance)(c, problem, gamma_v, config.chunk_size) for c in chains)
            records = [MCMCChain.from_arrays(samples=np.array(c.samples), used_hf=np.array(c.used_hf)) for c in chains]
            conv, streak = _check_round_convergence(
                records, rhat_threshold=config.rhat_threshold, min_ess=config.min_ess, patience=config.patience,
                param_names=problem.param_names, burn_in_fraction=config.burn_in_fraction, stable_streak=streak,
            )
            largest = max(len(c.gp.L) for c in chains)
            print(f"{time.strftime('%H:%M:%S')}  steps {chains[0].n}, largest surrogate {largest} points, R-hat {conv['rhat']}, converged {conv['converged']}")
            if conv["converged"] or largest >= max_points or chains[0].n >= config.max_total_coarse_evals:
                break
    return {**conv, "chains": records, "surrogates": [c.gp for c in chains], "too_many_points": not conv["converged"] and largest >= max_points}
