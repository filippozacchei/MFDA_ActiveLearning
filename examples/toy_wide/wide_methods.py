"""The mass-spring-damper of `toy_problem` with a wide uniform prior: k in [10, 100], c in [0.1, 2].

Only the prior differs, and with it the true parameters, which are drawn from it. The posterior is
about three times smaller relative to the prior, and the truth is as likely near its edge as near
its centre.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "toy_problem"))

from msd import IndependentUniformPrior, make_forward_model, make_observation, make_timeline
from msd_methods import GAMMA_THRESHOLD, KERNEL, PARAM_NAMES, Problem

from gp_active_mcmc.utils.rng import set_seed

__all__ = ["GAMMA_THRESHOLD", "KERNEL", "PARAM_NAMES", "RESULTS_DIR", "build_problem"]

RESULTS_DIR = Path(__file__).parent / "results"


def build_problem(*, problem_seed: int, sigma_obs: float = 0.1) -> Problem:
    rng = set_seed(problem_seed)
    t = make_timeline(T=300, t_end=4.0)
    prior = IndependentUniformPrior(low=[10.0, 0.1], high=[100.0, 2.0])
    theta_true = prior.rvs(random_state=rng)
    y_obs = make_observation(rng, theta_true, t, sigma_obs)
    return Problem(t=t, prior=prior, theta_true=theta_true, y_obs=y_obs, sigma_obs=sigma_obs, hf_forward=make_forward_model(t))
