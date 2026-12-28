"""Compares ways to end `adaptive_stm`'s adaptive phase on the mass-spring-damper or Navier-Stokes.

All rules use the same `tau`, problems, random starts and seeds. `checks_5` and `checks_15`:
each chain stops after that many accuracy checks in a row. `rhat`: 5 checks, and R-hat across
the adapting chains at most 1.1. `pretrained`: one surrogate trained offline until its predicted
error meets the same limit over the prior (safety cap 10,000 HF solves), shared by all chains, with
the same HF correction; `pretrained_N` stops at N solves instead, if that comes first. The stored
sweep's HF-only posterior is the reference, unless it was computed on another mesh: then the surrogates are tested on the run's own posterior.

    python compare_adaptation_rules.py --case toy_problem --n-seeds 10 --n-jobs 5
    python compare_adaptation_rules.py --case navier_stokes --n-seeds 6 --n-jobs 6 --rules checks_5 rhat
    python compare_adaptation_rules.py --rules pretrained_100 pretrained_600 --out pretrained_budgets.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np

from gp_active_mcmc.inference import ActiveGPLogLike
from gp_active_mcmc.utils.rng import set_seed
from gp_active_mcmc.verification import methods
from gp_active_mcmc.verification.harness import (
    _chain_starts,
    _init_adaptive_stm_production_states_independent,
)
from gp_active_mcmc.verification.methods import (
    _SEED_OFFSETS,
    _init_pretrained_production_states,
    _train_pretrained_surrogate,
)

CASES = {"toy_problem": "msd_methods", "navier_stokes": "ns_methods"}
N_CHAINS = 5
SEED_STRIDE = 10_000  # as in run.py
RULES = {"checks_5": {"patience": 5}, "checks_15": {"patience": 15}, "rhat": {"patience": 5, "adapt_rhat": 1.1}}
BUDGETS = {"pretrained": 10_000} | {f"pretrained_{n}": n for n in (50, 100, 200, 400, 600)}


class DiagonalGPLogLike(ActiveGPLogLike):
    """Same value as `ActiveGPLogLike`, without inverting a covariance that is diagonal here."""

    def loglike(self, y_pred):
        var = getattr(y_pred, "variance", None)
        total = np.diag(self.cov) + (0.0 if var is None else np.asarray(var))
        return float(-0.5 * np.sum((np.asarray(y_pred) - self.data) ** 2 / total + np.log(total)))


def load_case(case: str):
    folder = str(Path(__file__).resolve().parent / case)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(CASES[case])


def loglike_error(problem, y_hf, y_lf) -> float:
    """HF minus surrogate log-likelihood, up to a constant."""
    noise = problem.sigma_obs**2
    total = noise + np.asarray(y_lf.variance)
    hf = np.sum((problem.y_obs - y_hf) ** 2) / noise
    lf = np.sum((problem.y_obs - np.asarray(y_lf)) ** 2 / total + np.log(total / noise))
    return float(-0.5 * (hf - lf))


def run_one(case: str, ref: dict, rule: str, tau: float, max_adapt: int, n_test: int) -> dict:
    m = load_case(case)
    methods.ActiveGPLogLike = DiagonalGPLogLike
    seed, t0 = ref["seed"], time.time()
    learning = m.OnlineLearningConfig(
        pod_refit_every=ref["pod_refit_every"], pod_refit_max=ref["pod_refit_max"],
        rank_energy_threshold=ref["rank_energy_threshold"], rank_max=ref["rank_max"], tau=tau, **RULES.get(rule, {}),
    )
    problem = m.build_problem(problem_seed=seed, sigma_obs=ref["sigma_obs"])
    surrogate, X, Y = m.build_initial_surrogate(
        problem, set_seed(1_000 + seed), n_init=ref["n_init"], kernel=m.KERNEL,
        rank_energy_threshold=learning.rank_energy_threshold, rank_max=learning.rank_max, tau=tau,
    )
    base = seed * SEED_STRIDE
    starts = _chain_starts(problem, None, n_chains=N_CHAINS, seed_base=base)
    n_design = len(X)
    if rule in BUDGETS:
        trained, n_design = _train_pretrained_surrogate(
            problem, seed_X=X, seed_Y=Y, gamma_threshold=ref["gamma_threshold"], kernel=m.KERNEL,
            seed=base + _SEED_OFFSETS["training_cost_offline"], rank_energy_threshold=learning.rank_energy_threshold,
            rank_max=learning.rank_max, pod_refit_every=learning.pod_refit_every,
            pod_refit_max=None, tau=tau, max_total_budget=BUDGETS[rule],
        )
        states = _init_pretrained_production_states(
            problem, surrogate=trained, theta0=starts, seed_base=base + _SEED_OFFSETS["pretrained"],
            subsampling_rate=ref["max_subchain"],
        )
        metas, adapt = [{}] * N_CHAINS, [0] * N_CHAINS
    else:
        with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
            phases = _init_adaptive_stm_production_states_independent(
                problem, surrogate=surrogate, gamma_threshold=ref["gamma_threshold"], max_adapt_coarse_evals=max_adapt,
                seed_base=base + _SEED_OFFSETS["adaptive_stm"], n_chains=N_CHAINS, theta0=starts,
                online_learning=learning, max_subchain=ref["max_subchain"], n_jobs=1, parallel_backend=None,
            )
        states, metas = [p[0] for p in phases], [p[1] for p in phases]
        adapt = [int(np.sum(p[2].extras.used_hf)) for p in phases]
    config = m.ConvergenceConfig(chunk_size=100, max_total_coarse_evals=50_000, min_ess=400.0, burn_in_fraction=0.1)
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        run = m.run_until_rhat_converged([lambda s=s: s for s in states], config=config, param_names=m.PARAM_NAMES)

    hf = ref["posterior"]["hf_only"]["pooled"]
    ref_mean, ref_cov = np.array(hf["posterior_mean"]), np.array(hf["posterior_cov"])
    post = np.concatenate([c.samples[run["burn_in"] or 0:] for c in run["chains"]])
    mesh_size = getattr(m, "MESH_SIZE", None)
    has_reference = ref.get("mesh_size") == mesh_size
    if not has_reference:
        ref_mean, ref_cov = post.mean(0), np.cov(post.T)
    # Actual log-likelihood error of each frozen surrogate, on points from the reference posterior.
    test = np.random.default_rng(seed).multivariate_normal(ref_mean, ref_cov, size=n_test)
    test = [x for x in test if np.isfinite(problem.prior.logpdf(x))]
    y_hf = [np.asarray(problem.hf_forward(x)) for x in test]
    spread = [
        float(np.std([loglike_error(problem, y, s.model.coarse(x)) for x, y in zip(test, y_hf, strict=True)]))
        for s in states
    ]
    production = [int(np.sum(c.extras.used_hf)) for c in run["chains"]]
    return {
        "seed": seed, "rule": rule, "tau": tau, "adapt_rhat": metas[0].get("adapt_rhat"),
        "converged": bool(run["converged"]), "ess_min": float(min((run["ess_bulk"] or {"none": 0.0}).values())),
        "hf_design": n_design, "hf_adapt": sum(adapt), "hf_production": sum(production),
        "hf_total": n_design + sum(adapt) + sum(production),
        "adapt_converged": [meta.get("converged_adaptive") for meta in metas],
        "adapt_coarse": [meta.get("adapt_coarse_evals_used", 0) for meta in metas],
        "pod_rank": [int(s.model.lf_model.pod.rank) for s in states],
        "subchain": [s.subsampling_rate for s in states],
        "acceptance": [float(np.mean(np.any(np.diff(c.samples, axis=0) != 0, axis=1))) for c in run["chains"]],
        "loglike_error_sd": spread,
        "mesh_size": mesh_size,
        "w2_ref": float(m.gaussian_wasserstein2(post.mean(0), np.cov(post.T), ref_mean, ref_cov)) if has_reference else None,
        "posterior_mean": post.mean(0).tolist(), "wall_s": time.time() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=list(CASES), default="toy_problem")
    parser.add_argument("--n-seeds", type=int, default=25)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--rules", nargs="+", choices=[*RULES, *BUDGETS], default=list(RULES))
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--max-adapt", type=int, default=10_000, help="Surrogate steps allowed in the adaptive phase.")
    parser.add_argument("--n-test", type=int, default=100, help="Reference-posterior points for the surrogate error.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Problems run in parallel; chains stay sequential.")
    parser.add_argument("--out", default="adaptation_rules.jsonl", help="Output file in the case's results folder.")
    args = parser.parse_args()
    m = load_case(args.case)
    with open(m.RESULTS_DIR / "sweep_convergence_driven.jsonl") as f:
        refs = {r["seed"]: r for r in map(json.loads, f)}
    seeds = range(args.start_seed, args.start_seed + args.n_seeds)
    jobs = [joblib.delayed(run_one)(args.case, refs[s], rule, args.tau, args.max_adapt, args.n_test) for s in seeds for rule in args.rules]
    out = m.RESULTS_DIR / args.out
    with open(out, "w") as f:
        for row in joblib.Parallel(n_jobs=args.n_jobs, return_as="generator")(jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print({k: v for k, v in row.items() if k != "posterior_mean"}, flush=True)


if __name__ == "__main__":
    main()
