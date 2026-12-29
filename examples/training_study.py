"""Training study: how fast does the surrogate error near the posterior fall with the number of solves?

The methods differ only in where they put their training points:

- `ours`: the points of our chains. Every chain has a surrogate of its own, and so a curve of its own
  (`repeat` is the chain) against the points of that surrogate; the `N_CHAINS` chains together make
  about as many times more solves. A chain solves at the end of every subchain, and at any step at which the surrogate's own predicted error exceeds `study_common.hf_threshold`. After training has ended, the
  production chains go on proposing points, so that every curve reaches the same size;
- `lhs`: a new Latin hypercube over the prior for every size, repeated `--lhs-repeats` times;
- `active`: active learning over the prior, adding the candidate with the largest predictive
  variance times prior density.

First the points are chosen, then a new POD-GP is fitted from scratch on the first n of them, in the
same way for every method. The POD keeps more modes than the sampler needs (`--mode-tol`), so that the
curves show what the points achieve and not where the POD is cut. The error is measured on points of
the HF-only posterior; those solves are not counted.

    python training_study.py --case toy_problem --seeds 0 1 2
    python plot_studies.py --case toy_problem

Finished parts are kept, so starting again only adds what is missing. A GP with 1,000 points needs
several GB of memory. Only chains and HF solves run in parallel (`--n-jobs`), not the GP fits.
"""

from __future__ import annotations

import contextlib
import gc
import os
import subprocess
import time
from typing import Any

import joblib
import numpy as np
from study_common import (
    MAX_SUBCHAIN,
    N_CHAINS,
    POD_REFIT_EVERY,
    SEED_STRIDE,
    TAU,
    add_row,
    fit,
    hf_posteriors,
    initial_design,
    latin_hypercube,
    load_case,
    load_rows,
    loglike_error,
    solve_all,
    study_parser,
    train_ours,
)

from gp_active_mcmc.inference.coarse_output import CoarseOutput
from gp_active_mcmc.utils.rng import set_seed
from gp_active_mcmc.verification.design import active_learning_offline_design
from gp_active_mcmc.verification.methods import _SEED_OFFSETS
from gp_active_mcmc.verification.rounds import _run_chunk

METHODS = ("ours", "lhs", "active")
SIZES = (25, 35, 50, 75, 100, 150, 200, 300, 400, 600, 1000)


def memory_gb() -> float:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024**2


def proposed_points(state: Any, steps: int) -> list[np.ndarray]:
    """Points at which one production chain calls the HF model within `steps` surrogate steps."""
    solves: list[np.ndarray] = []
    hf_model = state.model.hf_model

    def record(theta: Any) -> Any:
        solves.append(np.array(theta, dtype=float))
        return hf_model(theta)

    state.model.hf_model = record
    _run_chunk(state, steps)
    return solves


def points_ours(m: Any, problem: Any, seed: int, n: int, n_jobs: int) -> dict[str, Any]:
    """The first `n` training points of every chain's own surrogate, in the order in which they are
    solved; the initial design is common to all chains."""
    surrogate, X, _ = initial_design(m, problem, seed)
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        states = [state for state, _meta, _chain in train_ours(m, problem, seed, surrogate, n_jobs=n_jobs, share=False)]
        trained = [state.model.lf_model.X_history for state in states]
        steps = [MAX_SUBCHAIN * (2 + n - len(x)) if n > len(x) else 0 for x in trained]
        proposed = joblib.Parallel(n_jobs=n_jobs)(
            joblib.delayed(proposed_points)(state, k) if k else joblib.delayed(list)() for state, k in zip(states, steps, strict=True)
        )
    points = [np.array([*x, *new][:n]).tolist() for x, new in zip(trained, proposed, strict=True)]
    return {"X": points, "n_trained": [len(x) for x in trained], "n_init": len(X)}


def points_active(m: Any, problem: Any, seed: int, n: int, max_memory_gb: float) -> dict[str, Any]:
    _, X, Y = initial_design(m, problem, seed)

    def guard(surrogate: Any) -> None:
        gc.collect()  # GPy models hold reference cycles, so replaced ones linger otherwise
        if (used := memory_gb()) > max_memory_gb:
            raise MemoryError(f"{used:.1f} GB at {surrogate.gp.n_train} points; raise --max-memory-gb if there is room.")

    trained = active_learning_offline_design(
        problem, X, Y, gamma_threshold=0.0, kernel=m.KERNEL, tau=TAU, weight_by_prior=True, callback=guard,
        rng=set_seed(seed * SEED_STRIDE + _SEED_OFFSETS["training_cost_offline"]), pod_refit_every=POD_REFIT_EVERY,
        max_total_budget=n, stop_at_limit=False,
    )
    assert trained.X_history is not None
    return {"X": trained.X_history.tolist(), "n_init": len(X)}


def choose_points(case: str, seed: int, method: str, n: int, n_jobs: int, max_memory_gb: float) -> dict[str, Any]:
    m, t0 = load_case(case), time.time()
    problem = m.build_problem(problem_seed=seed)
    chosen = points_ours(m, problem, seed, n, n_jobs) if method == "ours" else points_active(m, problem, seed, n, max_memory_gb)
    return {"seed": seed, "method": method, "tau": TAU, **chosen, "wall_s": time.time() - t0}


def error_curve(
    case: str, seed: int, method: str, repeat: int, points: list[Any] | None, posterior: Any, sizes: list[int], mode_tol: float,
    n_test: int, n_jobs: int,
) -> dict[str, Any]:
    m, t0 = load_case(case), time.time()
    problem = m.build_problem(problem_seed=seed)
    test = np.random.default_rng(seed).multivariate_normal(*posterior, size=n_test)
    test = np.array([x for x in test if np.isfinite(problem.prior.logpdf(x))])
    y_test = solve_all(problem, test, n_jobs)
    X_all = None if points is None else np.array(points)
    Y_all = None if X_all is None else solve_all(problem, X_all[: sizes[-1]], n_jobs)
    tau = 2 * mode_tol * np.sqrt(len(problem.y_obs))  # the POD may discard an RMSE of tau * sigma / (2 sqrt(m))
    curve = []
    for n in sizes:
        if X_all is None or Y_all is None:
            X = latin_hypercube(problem.prior, n, np.random.default_rng([seed, n, repeat]))
            Y = solve_all(problem, X, n_jobs)
        else:
            X, Y = X_all[:n], Y_all[:n]
        surrogate = fit(problem, m.KERNEL, X, Y, tau=tau)
        mean, var = surrogate.predict(test)
        discarded = surrogate.pod.inverse_transform(surrogate.pod.transform(y_test)) - y_test
        errors = [loglike_error(problem, y, CoarseOutput(a, b)) for y, a, b in zip(y_test, mean, var, strict=True)]
        curve.append({
            "n": n, "rank": int(surrogate.pod.rank),
            "rmse_over_sigma": float(np.sqrt(np.mean((mean - y_test) ** 2)) / problem.sigma_obs),
            "discarded_over_sigma": float(np.sqrt(np.mean(discarded**2)) / problem.sigma_obs),
            "loglike_error_sd": float(np.std(errors)),
        })
        del surrogate
        gc.collect()
    return {
        "seed": seed, "method": method, "repeat": repeat, "mode_tol": mode_tol, "tau": TAU,
        "limit_over_sigma": TAU / np.sqrt(len(problem.y_obs)), "curve": curve, "wall_s": time.time() - t0,
    }


def main() -> None:
    parser = study_parser(__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--max-size", type=int, default=SIZES[-1])
    parser.add_argument("--lhs-repeats", type=int, default=5)
    parser.add_argument("--mode-tol", type=float, default=1e-4, help="RMSE of the discarded POD part, over the noise.")
    parser.add_argument("--n-test", type=int, default=100, help="Posterior points on which the error is measured.")
    parser.add_argument("--max-memory-gb", type=float, default=8.0, help="Limit while active learning runs.")
    args = parser.parse_args()
    posteriors = hf_posteriors(args.case)
    if missing := [s for s in args.seeds if s not in posteriors]:
        raise SystemExit(f"No HF-only posterior for problems {missing}: run reference_study.py first.")
    for study in ("training_points", "training"):
        if any(r.get("tau", 0.5) != TAU for r in load_rows(args.case, study)):
            raise SystemExit(f"`{study}` has results with another tau than {TAU:g}: move them away first.")
    sizes = [n for n in SIZES if n <= args.max_size]
    points: dict[tuple[int, str, int], list[Any]] = {}  # of every surrogate: one per chain for `ours`
    for r in load_rows(args.case, "training_points"):
        for repeat, x in enumerate(r["X"] if r["method"] == "ours" else [r["X"]]):
            if len(x) >= sizes[-1]:
                points[r["seed"], r["method"], repeat] = x
    done = {(r["seed"], r["method"], r["repeat"]) for r in load_rows(args.case, "training") if r["curve"][-1]["n"] >= sizes[-1]}
    for seed in args.seeds:
        for method in args.methods:
            if method != "lhs" and (seed, method, 0) not in points:
                row = choose_points(args.case, seed, method, sizes[-1], args.n_jobs, args.max_memory_gb)
                add_row(args.case, "training_points", row)
                for repeat, x in enumerate(row["X"] if method == "ours" else [row["X"]]):
                    points[seed, method, repeat] = x
                print("points", seed, method, f"{row['wall_s']:.0f}s", flush=True)
            for repeat in range({"lhs": args.lhs_repeats, "ours": N_CHAINS}.get(method, 1)):
                if (seed, method, repeat) in done:
                    continue
                row = error_curve(
                    args.case, seed, method, repeat, points.get((seed, method, repeat)), posteriors[seed], sizes, args.mode_tol,
                    args.n_test, args.n_jobs,
                )
                add_row(args.case, "training", row)
                print("curve", seed, method, repeat, row["curve"][-1], f"{row['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
