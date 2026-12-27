"""Compares `adaptive_stm` with and without the `tau` setting on the mass-spring-damper.

`default` keeps 99% of the POD energy and stops adapting at RMSE <= sigma_obs. `tau_<tau>`
sets both the POD rank and that target from `tau`. Everything else is identical, seeds
included, and matches the settings of the stored sweep. Uses that sweep's HF-only posterior as reference.

    python compare_stopping_rules.py --n-seeds 25 --n-jobs 5
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time

import joblib
import msd_methods as m
import numpy as np

from gp_active_mcmc.inference import ActiveGPLogLike
from gp_active_mcmc.utils.rng import set_seed
from gp_active_mcmc.verification import methods
from gp_active_mcmc.verification.methods import _SEED_OFFSETS, _init_adaptive_stm_production_state

N_CHAINS = 5
SEED_STRIDE = 10_000  # as in run.py


class DiagonalGPLogLike(ActiveGPLogLike):
    """Same value as `ActiveGPLogLike`, without inverting a covariance that is diagonal here."""

    def loglike(self, y_pred):
        var = getattr(y_pred, "variance", None)
        total = np.diag(self.cov) + (0.0 if var is None else np.asarray(var))
        return float(-0.5 * np.sum((np.asarray(y_pred) - self.data) ** 2 / total + np.log(total)))


def loglike_error(problem, y_hf, y_lf) -> float:
    """HF minus surrogate log-likelihood, up to a constant."""
    noise = problem.sigma_obs**2
    total = noise + np.asarray(y_lf.variance)
    hf = np.sum((problem.y_obs - y_hf) ** 2) / noise
    lf = np.sum((problem.y_obs - np.asarray(y_lf)) ** 2 / total + np.log(total / noise))
    return float(-0.5 * (hf - lf))


def run_one(ref: dict, tau: float | None) -> dict:
    methods.ActiveGPLogLike = DiagonalGPLogLike
    seed, t0 = ref["seed"], time.time()
    np.random.seed(seed)  # tinyDA draws from numpy's global generator
    learning = m.OnlineLearningConfig(
        pod_refit_every=ref["pod_refit_every"], pod_refit_max=ref["pod_refit_max"],
        rank_energy_threshold=ref["rank_energy_threshold"], rank_max=ref["rank_max"], tau=tau,
    )
    problem = m.build_problem(problem_seed=seed, sigma_obs=ref["sigma_obs"])
    surrogate, X, _ = m.build_initial_surrogate(
        problem, set_seed(1_000 + seed), n_init=ref["n_init"], kernel=m.KERNEL,
        rank_energy_threshold=learning.rank_energy_threshold, rank_max=learning.rank_max, tau=tau,
    )
    base = seed * SEED_STRIDE
    theta0 = np.asarray(problem.prior.rvs(random_state=set_seed(999 + len(X) + base)), dtype=float)
    phases = [
        _init_adaptive_stm_production_state(
            problem, surrogate=surrogate, gamma_threshold=ref["gamma_threshold"],
            max_adapt_coarse_evals=ref["max_adapt_coarse_evals"], seed=base + _SEED_OFFSETS["adaptive_stm"] + i,
            theta0=theta0, online_learning=learning, max_subchain=ref["max_subchain"],
        )
        for i in range(N_CHAINS)
    ]
    config = m.ConvergenceConfig(chunk_size=100, max_total_coarse_evals=30_000, min_ess=400.0, burn_in_fraction=0.1)
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        run = m.run_until_rhat_converged([lambda s=p[0]: s for p in phases], config=config, param_names=m.PARAM_NAMES)

    hf = ref["posterior"]["hf_only"]["pooled"]
    ref_mean, ref_cov = np.array(hf["posterior_mean"]), np.array(hf["posterior_cov"])
    post = np.concatenate([c.samples[run["burn_in"] or 0:] for c in run["chains"]])
    # Actual log-likelihood error of each frozen surrogate, on points from the reference posterior.
    test = np.random.default_rng(seed).multivariate_normal(ref_mean, ref_cov, size=100)
    y_hf = [np.asarray(problem.hf_forward(x)) for x in test]
    spread = [
        float(np.std([loglike_error(problem, y, p[0].model.coarse(x)) for x, y in zip(test, y_hf, strict=True)]))
        for p in phases
    ]
    adapt = [int(np.sum(p[2].extras.used_hf)) for p in phases]
    production = [int(np.sum(c.extras.used_hf)) for c in run["chains"]]
    return {
        "seed": seed, "rule": "default" if tau is None else f"tau_{tau:g}",
        "converged": bool(run["converged"]), "ess_min": float(min(run["ess_bulk"].values())),
        "hf_design": len(X), "hf_adapt": sum(adapt), "hf_production": sum(production),
        "hf_total": len(X) + sum(adapt) + sum(production),
        "adapt_converged": [p[1]["converged_adaptive"] for p in phases],
        "adapt_coarse": [p[1]["adapt_coarse_evals_used"] for p in phases],
        "pod_rank": [int(p[0].model.lf_model.pod.rank) for p in phases],
        "subchain": [p[0].subsampling_rate for p in phases],
        "acceptance": [float(np.mean(np.any(np.diff(c.samples, axis=0) != 0, axis=1))) for c in run["chains"]],
        "loglike_error_sd": spread,
        "w2_ref": float(m.gaussian_wasserstein2(post.mean(0), np.cov(post.T), ref_mean, ref_cov)),
        "posterior_mean": post.mean(0).tolist(), "wall_s": time.time() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-seeds", type=int, default=25)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--tau", type=float, nargs="*", default=[0.5])
    parser.add_argument("--n-jobs", type=int, default=1, help="Problems run in parallel; chains stay sequential.")
    args = parser.parse_args()
    with open(m.RESULTS_DIR / "sweep_convergence_driven.jsonl") as f:
        refs = {r["seed"]: r for r in map(json.loads, f)}
    seeds = range(args.start_seed, args.start_seed + args.n_seeds)
    jobs = [joblib.delayed(run_one)(refs[s], tau) for s in seeds for tau in (None, *args.tau)]
    out = m.RESULTS_DIR / "tau_setting.jsonl"
    with open(out, "w") as f:
        for row in joblib.Parallel(n_jobs=args.n_jobs, return_as="generator")(jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print({k: v for k, v in row.items() if k != "posterior_mean"}, flush=True)


if __name__ == "__main__":
    main()
