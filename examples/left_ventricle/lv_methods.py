"""Left-ventricle inverse problem: eight unknowns, wired to `gp_active_mcmc.verification`."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import multivariate_normal, norm
from solver_hf import LeftVentricle, Tissue

from gp_active_mcmc.inference import ActiveGPLogLike
from gp_active_mcmc.verification import methods

FloatArray = NDArray[np.float64]
RESULTS_DIR = Path(__file__).parent / "results"

# theta = (log C/2kPa, log scar factor, scar angle [rad], scar height, log radius/18mm,
#          endocardial fibre angle [deg], epicardial fibre angle [deg], log b_f/8)
PARAM_NAMES = ("log_C", "log_scar", "scar_angle", "scar_height", "log_radius", "fibre_endo", "fibre_epi", "log_bf")
# The scar position prior stands for an approximate location from contrast MRI: about 17 deg and
# 0.1 of the height. Its centre is one standard deviation off the true position on purpose.
PRIOR_MEAN = np.array([0.0, 1.0, 1.0, 0.4, 0.0, 60.0, -60.0, 0.0])
PRIOR_STD = np.array([0.3, 0.5, 0.3, 0.1, 0.25, 8.0, 8.0, 0.25])
THETA_TRUE = np.array([0.1, 1.4, 0.7, 0.5, 0.1, 54.0, -66.0, 0.15])

SIGMA_OBS = 0.5  # mm
H_INFERENCE, H_DATA = 9.0, 5.5  # data come from a finer mesh, avoiding an inverse crime


def to_tissue(theta: ArrayLike) -> Tissue:
    t = np.asarray(theta, dtype=float)
    return Tissue(
        stiffness=2.0 * np.exp(t[0]), scar_factor=np.exp(t[1]), scar_angle=t[2], scar_height=t[3],
        scar_radius=18.0 * np.exp(t[4]), fibre_endo=t[5], fibre_epi=t[6], b_f=8.0 * np.exp(t[7]),
    )


class DiagonalGPLogLike(ActiveGPLogLike):
    """Same value as `ActiveGPLogLike` for a diagonal covariance, without the dense
    (n_obs x n_obs) inverse and determinant it computes at every coarse step."""

    def loglike(self, y_pred: Any) -> float:
        mean = np.asarray(y_pred, dtype=float)
        variance = getattr(y_pred, "variance", None)
        var = np.diag(self.cov) + (0.0 if variance is None else np.asarray(variance))
        return float(-0.5 * np.sum((self.data - mean) ** 2 / var + np.log(var)))


# Set on import, so that worker processes, which import this module to unpickle the
# problem, use it as well.
methods.ActiveGPLogLike = DiagonalGPLogLike  # type: ignore[misc]


class StifferScarPrior:
    """Independent Gaussian prior restricted to scars at least as stiff as healthy muscle.

    Without the restriction the posterior has a second, physically meaningless mode: a soft
    patch on the opposite wall deforms the ventricle much like a stiff scar does.
    """

    def __init__(self) -> None:
        self.mean, self.cov = PRIOR_MEAN.copy(), np.diag(PRIOR_STD**2)
        self._i = PARAM_NAMES.index("log_scar")
        self._gaussian = multivariate_normal(mean=self.mean, cov=self.cov)
        self._log_mass = float(norm.logsf(0.0, PRIOR_MEAN[self._i], PRIOR_STD[self._i]))

    def logpdf(self, theta: ArrayLike) -> Any:
        t = np.asarray(theta, dtype=float)
        return np.where(t[..., self._i] >= 0.0, self._gaussian.logpdf(t) - self._log_mass, -np.inf)[()]

    def rvs(self, size: int = 1, random_state: Any = None) -> FloatArray:
        random_state = np.random.default_rng() if random_state is None else random_state
        x = np.atleast_2d(self._gaussian.rvs(size=size, random_state=random_state))
        while (bad := x[:, self._i] < 0.0).any():
            x[bad, self._i] = norm.rvs(
                PRIOR_MEAN[self._i], PRIOR_STD[self._i], size=int(bad.sum()), random_state=random_state
            )
        return x[0] if size == 1 else x


@functools.lru_cache(maxsize=2)
def _solver(h: float) -> LeftVentricle:
    return LeftVentricle(h)  # per process: dolfinx objects cannot be pickled to workers


@dataclass
class HFForward:
    """Picklable theta -> y; `memo` lets a design solved in parallel be reused serially."""

    h: float = H_INFERENCE
    memo: dict[bytes, FloatArray] = field(default_factory=dict)

    def __call__(self, theta: ArrayLike) -> FloatArray:
        t = np.asarray(theta, dtype=float).ravel()
        key = t.tobytes()
        if key in self.memo:
            return self.memo[key]
        return np.asarray(_solver(self.h).solve(to_tissue(t)).ravel())


@dataclass
class Problem:
    prior: Any
    theta_true: FloatArray
    y_obs: FloatArray
    sigma_obs: float
    hf_forward: Any
    param_names: tuple[str, ...] = PARAM_NAMES


def build_problem(*, problem_seed: int = 0, sigma_obs: float = SIGMA_OBS) -> Problem:
    prior = StifferScarPrior()
    clean = HFForward(H_DATA)(THETA_TRUE)
    noise = np.random.default_rng(problem_seed).standard_normal(clean.shape)
    return Problem(prior, THETA_TRUE.copy(), clean + sigma_obs * noise, sigma_obs, HFForward())
