"""Compares hf_only, adaptive_surrogate_mcmc and adaptive_stm on the left ventricle.

One seed per job is the intended use on a cluster:

    python run.py --seeds 0 --n-jobs 5 --tau 0.5
    python run.py --seeds 0 --n-jobs 5 --only-reference     # HF-only chains alone

The HF-only reference does not depend on any surrogate setting. It is saved as soon as it is
done and reused by later runs with the same seed, starts and convergence settings. The truth
is the same for every seed; the seed changes the measurement noise, designs and chains.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from lv_methods import PARAM_NAMES, RESULTS_DIR, HFForward, Problem, build_problem

from gp_active_mcmc.verification.design import OnlineLearningConfig, build_initial_surrogate
from gp_active_mcmc.verification.harness import (
    run_convergence_driven_comparison,
    run_hf_only_reference,
)
from gp_active_mcmc.verification.rounds import ConvergenceConfig

SEED_STRIDE = 10_000
MAX_BASELINE_HF = 2_000  # HF cap of adaptive_surrogate_mcmc, as in the other cases


def solve_design(problem: Problem, *, seed: int, n_init: int, learning: OnlineLearningConfig, n_jobs: int) -> Any:
    """`build_initial_surrogate`, with its HF solves run in parallel beforehand."""
    rng = np.random.default_rng(1_000 + seed)
    X = [np.asarray(problem.prior.rvs(random_state=rng), dtype=float) for _ in range(n_init)]
    Y = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(HFForward())(x) for x in X)
    problem.hf_forward.memo = {x.tobytes(): y for x, y in zip(X, Y, strict=True)}
    result = build_initial_surrogate(
        problem, np.random.default_rng(1_000 + seed), n_init=n_init, kernel="matern52",
        rank_energy_threshold=learning.rank_energy_threshold, tau=learning.tau,
    )
    problem.hf_forward.memo = {}
    return result


def chain_starts(problem: Problem, how: str, X: Any, Y: Any, *, n_chains: int, seed_base: int) -> Any:
    """`prior`: independent prior draws (the harness default). `design`: the initial HF
    solves with the highest posterior density, one per chain. No extra solves either way."""
    if how == "prior":
        rng = np.random.default_rng(999 + seed_base)
        return np.array([problem.prior.rvs(random_state=rng) for _ in range(n_chains)])
    logpost = -0.5 * np.sum((Y - problem.y_obs) ** 2, axis=1) / problem.sigma_obs**2 + problem.prior.logpdf(X)
    return np.asarray(X)[np.argsort(logpost)[::-1][:n_chains]]


def reference(problem: Problem, path: Path, key: dict[str, Any], **kwargs: Any) -> Any:
    if path.exists():
        saved = joblib.load(path)
        if saved["key"] == key:
            print(f"reusing {path.name}", flush=True)
            return saved["reference"]
        raise SystemExit(f"{path} was computed with other settings. Move it away or use another --tag.")
    result = run_hf_only_reference(problem, **kwargs)
    joblib.dump({"key": key, "reference": result}, path, compress=3)
    return result


def run_seed(seed: int, args: argparse.Namespace) -> None:
    t0, seed_base = time.time(), seed * SEED_STRIDE
    out = RESULTS_DIR / f"comparison{'_' + args.tag if args.tag else ''}"
    out.mkdir(parents=True, exist_ok=True)
    problem = build_problem(problem_seed=seed)
    learning = OnlineLearningConfig(
        pod_refit_every=25, pod_refit_max=10, rank_energy_threshold=args.rank_energy_threshold, tau=args.tau,
        patience=args.patience, adapt_rhat=args.adapt_rhat,
    )
    surrogate, X, Y = solve_design(problem, seed=seed, n_init=args.n_init, learning=learning, n_jobs=args.n_jobs)
    starts = chain_starts(problem, args.starts, X, Y, n_chains=args.n_chains, seed_base=seed_base)
    print(f"[seed {seed}] design done, POD rank {surrogate.pod.rank}, {time.time() - t0:.0f}s", flush=True)

    shared = {"min_ess": args.min_ess, "burn_in_fraction": 0.1, "n_jobs": args.n_jobs}
    hf_config = ConvergenceConfig(chunk_size=args.hf_chunk, max_total_coarse_evals=args.max_hf_steps, **shared)
    config = ConvergenceConfig(chunk_size=args.chunk, max_total_coarse_evals=args.max_coarse, **shared)
    key = {"starts": starts.tolist(), "min_ess": args.min_ess, "chunk": args.hf_chunk, "max": args.max_hf_steps}
    hf_reference = reference(
        problem, out / f"hf_only_seed_{seed}.joblib", key,
        n_chains=args.n_chains, convergence=hf_config, seed_base=seed_base, theta0=starts,
    )
    if args.only_reference:
        return

    results, chains, surrogates = run_convergence_driven_comparison(
        problem, seed_X=X, seed_surrogate=surrogate, n_chains=args.n_chains, gamma_threshold=0.1 * problem.sigma_obs,
        max_adapt_coarse_evals=MAX_BASELINE_HF, adaptive_stm_adapt_coarse_evals=args.max_adapt,
        convergence=config, theta0=starts, seed_base=seed_base,
        methods=("adaptive_surrogate_mcmc", "adaptive_stm"), online_learning=learning, max_subchain=50,
        hf_only_reference=hf_reference,
    )
    row = {
        "seed": seed, "settings": {k: v for k, v in vars(args).items() if k != "seeds"}, "starts": starts.tolist(),
        "theta_true": problem.theta_true.tolist(), "param_names": PARAM_NAMES, "posterior": results,
        "pod_rank": {k: [int(s.pod.rank) for s in v] for k, v in surrogates.items()}, "wall_s": time.time() - t0,
    }
    (out / f"seed_{seed}.json").write_text(json.dumps(row, indent=1, default=float))
    np.savez_compressed(
        out / f"seed_{seed}_chains.npz",
        **{f"{name}_{i}": c.samples for name, cs in chains.items() for i, c in enumerate(cs)},
    )
    for name, r in results.items():
        p = r["pooled"]
        print(f"[seed {seed}] {name}: converged={r['converged']} hf={p['n_hf_calls']} "
              f"w2={p.get('wasserstein2_to_reference', float('nan')):.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--tag", default="", help="Suffix of the results folder.")
    parser.add_argument("--n-chains", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=5, help="Worker processes, at most one per chain is useful.")
    parser.add_argument("--n-init", type=int, default=50, help="Initial HF solves.")
    parser.add_argument("--tau", type=lambda s: None if s == "none" else float(s), default=0.5,
                        help="Accuracy setting, see OnlineLearningConfig ('none' to switch off).")
    parser.add_argument("--patience", type=int, default=5, help="Accuracy checks in a row that end adaptation.")
    parser.add_argument("--adapt-rhat", type=lambda s: None if s == "none" else float(s), default=1.1,
                        help="End adaptation once R-hat across the chains is at most this value ('none' to switch off).")
    parser.add_argument("--rank-energy-threshold", type=float, default=0.9999, help="Used with --tau none.")
    parser.add_argument("--starts", choices=["prior", "design"], default="prior", help="Where the chains start.")
    parser.add_argument("--max-adapt", type=int, default=10_000, help="Surrogate steps allowed in the adaptive phase.")
    parser.add_argument("--chunk", type=int, default=500, help="Surrogate steps per round.")
    parser.add_argument("--max-coarse", type=int, default=50_000, help="Surrogate steps allowed per chain.")
    parser.add_argument("--hf-chunk", type=int, default=100, help="HF-only steps per round.")
    parser.add_argument("--max-hf-steps", type=int, default=20_000, help="HF-only steps allowed per chain.")
    parser.add_argument("--min-ess", type=float, default=400.0)
    parser.add_argument("--only-reference", action="store_true", help="Stop after the HF-only chains.")
    args = parser.parse_args()
    for seed in args.seeds:
        run_seed(seed, args)


if __name__ == "__main__":
    main()
