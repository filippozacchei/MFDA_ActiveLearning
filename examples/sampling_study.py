"""Sampling study: how many HF solves does each method need until its chains have converged?

- `ours`: every chain trains a surrogate of its own (`study_common.train_ours`), which is then frozen;
- `riccius_loglike`: the method of Riccius et al. itself, with a GP of the log-likelihood (`riccius.py`);
- `lhs_N`: a surrogate trained on a Latin hypercube of N points over the prior;
- `active_N`: a surrogate trained on N points chosen by active learning over the prior;
- `riccius`, shown as "no DA correction": every chain samples a surrogate of its own and trains it
  online: the HF model is called only where the surrogate is uncertain, and nothing corrects the
  posterior. The idea is that of Riccius et al. (2026), but it is not their method: it has our POD-GP,
  sampler and starts, so that it differs from ours in the correction.

Ours, `lhs_N` and `active_N` sample alike: frozen surrogate, HF correction after every subchain. All methods
have the same random starts and the same convergence test, and all solves count, training included.

    python sampling_study.py --case toy_problem --seeds 0 1 2 --n-jobs 5
    python plot_studies.py --case toy_problem

Every run also leaves `seed_N_<method>.npz`, its posterior samples, and `seed_N_<method>.joblib`, its
full chains, HF solves and surrogate predictions, for figures. Finished runs are kept, so starting again only adds what is missing.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

import numpy as np
import riccius
import study_common
from study_common import (
    LEARNING,
    MAX_SAMPLING,
    MAX_SUBCHAIN,
    MIN_ESS,
    RHAT,
    SEED_STRIDE,
    TAU,
    add_row,
    chain_starts,
    fit,
    hf_posteriors,
    hf_threshold,
    initial_design,
    latin_hypercube,
    load_case,
    load_rows,
    loglike_error,
    points_active,
    save_details,
    save_samples,
    solve_all,
    study_parser,
    train_ours,
)

from gp_active_mcmc.verification.methods import (
    _SEED_OFFSETS,
    _init_adaptive_surrogate_mcmc_state,
    _init_pretrained_production_states,
)
from gp_active_mcmc.verification.metrics import gaussian_wasserstein2
from gp_active_mcmc.verification.rounds import ConvergenceConfig, run_until_rhat_converged

PRETRAINED_SIZES = (50, 100, 200, 400, 1000, 1500)
PRETRAINED = tuple(f"{design}_{n}" for design in ("lhs", "active") for n in PRETRAINED_SIZES)
METHODS = ("ours", "riccius", "riccius_loglike", *PRETRAINED)


def pretraining_points(case: str, m: Any, problem: Any, seed: int, method: str) -> np.ndarray:
    """The points of `lhs_N` or `active_N`. Those of active learning are chosen once, for the largest N,
    and kept in `training_points`, where the training study may already have left them."""
    design, n = method.split("_")[0], int(method.split("_")[1])
    if design == "lhs":
        return latin_hypercube(problem.prior, n, np.random.default_rng([seed, n, 0]))
    stored = [
        r["X"] for r in load_rows(case, "training_points")
        if (r["seed"], r["method"], r["tau"]) == (seed, "active", TAU) and len(r["X"]) >= n
    ]
    if not stored:
        chosen = points_active(m, problem, seed, max(PRETRAINED_SIZES), max_memory_gb=8.0)
        add_row(case, "training_points", {"seed": seed, "method": "active", "tau": TAU, **chosen})
        stored = [chosen["X"]]
    return np.array(stored[0][:n])


def count_points(n_initial: int) -> Any:
    """Counts the training points of every surrogate after a round, for the limit on them."""
    def hook(states: list[Any], _hf_evals: list[int]) -> tuple[list[Any], list[int]]:
        sizes = [len(s.model.lf_model.X_history) for s in states]
        hook.total, hook.largest = n_initial + sum(n - n_initial for n in sizes), max(sizes)
        return states, sizes
    return hook


def run_one(case: str, seed: int, method: str, posterior: Any, n_test: int, n_jobs: int) -> tuple[dict[str, Any], list[np.ndarray], dict[str, Any]]:
    """Returns the row of results, the posterior samples of every chain without the burn-in, and the
    details of the run for figures."""
    m, t0, hook, trained = load_case(case), time.time(), None, []
    problem = m.build_problem(problem_seed=seed)
    config = ConvergenceConfig(
        chunk_size=MAX_SUBCHAIN, max_total_coarse_evals=MAX_SAMPLING, rhat_threshold=RHAT, min_ess=MIN_ESS,
        burn_in_fraction=0.1, n_jobs=n_jobs,
    )
    live = m.RESULTS_DIR / "logs" / f"live_{method}_{seed}.log"  # R-hat after every round of the current problem
    live.parent.mkdir(parents=True, exist_ok=True)
    with open(live, "w", buffering=1) as log, contextlib.redirect_stdout(log):
        print(f"problem {seed}, {method}, {study_common.N_INIT} initial solves, started {time.strftime('%H:%M:%S')}")
        if method == "ours":
            surrogate, X, _ = initial_design(m, problem, seed)
            trained = train_ours(m, problem, seed, surrogate, n_jobs=n_jobs)
            states, metas = [t[0] for t in trained], [t[1] for t in trained]
            hf_training = len(X) + sum(meta["n_hf"] for meta in metas)
            training = {
                "trained_to_limit": bool(metas[0]["converged_adaptive"]), "training_rhat": metas[0]["adapt_rhat"],
                "training_steps": [meta["adapt_coarse_evals_used"] for meta in metas],
            }
        elif method == "riccius_loglike":
            _, X, Y = initial_design(m, problem, seed)
            hf_training, training, states = len(X), {"gamma_v": TAU**2}, []
            run = riccius.run(
                problem, X, Y, chain_starts(problem, seed), gamma_v=TAU**2, seed=seed, config=config,
                max_points=study_common.LEARNING.max_training_points,
            )
        elif method == "riccius":
            surrogate, X, _ = initial_design(m, problem, seed)
            hf_training, training = len(X), {}
            states = [
                _init_adaptive_surrogate_mcmc_state(
                    problem, surrogate=surrogate, gamma_threshold=hf_threshold(problem), theta0=start,
                    seed=seed * SEED_STRIDE + _SEED_OFFSETS["adaptive_surrogate_mcmc"] + i, online_learning=LEARNING,
                )
                for i, start in enumerate(chain_starts(problem, seed))
            ]
            hook = count_points(len(X))
        else:
            X = pretraining_points(case, m, problem, seed, method)
            hf_training, training = len(X), {}
            surrogate = fit(problem, m.KERNEL, X, solve_all(problem, X, n_jobs))
            states = _init_pretrained_production_states(
                problem, surrogate=surrogate, theta0=chain_starts(problem, seed),
                seed_base=seed * SEED_STRIDE + _SEED_OFFSETS["pretrained"], subsampling_rate=MAX_SUBCHAIN,
            )
        gave_up = method == "ours" and metas[0]["gave_up"]
        if gave_up:  # too many training points: there is no sampling, and the training chains are kept
            run = {"converged": False, "burn_in": 0, "ess_bulk": None, "chains": [t[2] for t in trained], "final_states": states}
        elif states:
            run = run_until_rhat_converged(
                [lambda s=s: s for s in states], param_names=problem.param_names, config=config,
                post_round_hook=hook, max_hf_evals=study_common.LEARNING.max_training_points if hook else None,
            )
    chains = [np.asarray(c.samples[run["burn_in"] or 0:]) for c in run["chains"]]
    samples = np.concatenate(chains)
    mean, cov = samples.mean(0), np.cov(samples.T)
    # Error of each final surrogate on points of the HF-only posterior.
    test = np.random.default_rng(seed).multivariate_normal(*posterior, size=n_test)
    test = [x for x in test if np.isfinite(problem.prior.logpdf(x))]
    y_hf = solve_all(problem, test, n_jobs)
    if method == "riccius_loglike":
        surrogates, gave_up = run["surrogates"], run["too_many_points"]
        hf_sampling = sum(len(gp.X) - hf_training for gp in surrogates)
        data = [(gp.X, gp.L) for gp in surrogates]
        predictions = [gp.predict(np.array(test)) for gp in surrogates]
        hf_values = np.array([riccius.loglike(problem, y) for y in y_hf])
        errors = [hf_values - mean_ for mean_, _ in predictions]
    elif method == "riccius":  # every HF solve became a training point
        models = [s.model.freeze() for s in run["final_states"]]
        hf_sampling = hook.total - hf_training
        gave_up = not run["converged"] and hook.largest >= study_common.LEARNING.max_training_points
    else:
        models = [s.model for s in states]
        hf_sampling = 0 if gave_up else sum(int(np.sum(c.extras.used_hf)) for c in run["chains"])
    if method != "riccius_loglike":
        fitted = [model.lf_model for model in models]
        data = [(s.X_history, s.Y_history) for s in fitted]
        predictions = [s.predict(np.array(test)) for s in fitted]
        errors = [np.array([loglike_error(problem, y, model.coarse(x)) for x, y in zip(test, y_hf, strict=True)]) for model in models]
    one = slice(0, 1 if method in PRETRAINED else None)  # these chains have the same surrogate
    details = {
        "seed": seed, "method": method, "tau": TAU, "n_init": hf_training if method in PRETRAINED else study_common.N_INIT,
        "burn_in": run["burn_in"], "chains": [c.samples for c in run["chains"]], "used_hf": [c.extras.used_hf for c in run["chains"]],
        "training_chains": [t[2].samples for t in trained], "training_used_hf": [t[2].extras.used_hf for t in trained],
        "surrogate_X": [x for x, _ in data][one], "surrogate_Y": [y for _, y in data][one],  # Y is the log-likelihood for `riccius_loglike`
        "test_theta": np.array(test), "test_hf": y_hf, "test_mean": [a for a, _ in predictions][one], "test_var": [b for _, b in predictions][one],
    }
    row = {
        "seed": seed, "method": method, "converged": bool(run["converged"]),
        "hf_training": hf_training, "hf_sampling": hf_sampling, "hf_total": hf_training + hf_sampling,
        "too_many_points": gave_up, "points_per_surrogate": [len(x) for x, _ in data],
        "tau": study_common.TAU,
        "threshold_over_sigma": None if method in PRETRAINED or method == "riccius_loglike" else hf_threshold(problem) / problem.sigma_obs,
        **training, "subchain": [s.subsampling_rate for s in states] or [1] * len(chains),
        "ess_min": float(min((run["ess_bulk"] or {"none": 0.0}).values())),
        "acceptance": [float(np.mean(np.any(np.diff(c.samples, axis=0) != 0, axis=1))) for c in run["chains"]],
        "loglike_error_sd": [float(np.std(e)) for e in errors],
        "pod_rank": None if method == "riccius_loglike" else int(fitted[0].pod.rank),
        "w2_to_hf_only": float(gaussian_wasserstein2(mean, cov, *posterior)),
        "posterior_mean": mean.tolist(), "posterior_cov": cov.tolist(), "wall_s": time.time() - t0,
    }
    return row, chains, details


def main() -> None:
    parser = study_parser(__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--n-test", type=int, default=100, help="Posterior points for the surrogate error (not counted).")
    parser.add_argument(
        "--n-init", type=int, default=study_common.N_INIT,
        help="Initial HF solves of the online methods. Another number than the default is kept in `sampling_initN`.",
    )
    args = parser.parse_args()
    study = "sampling" if args.n_init == study_common.N_INIT else f"sampling_init{args.n_init}"
    study_common.N_INIT = args.n_init  # read by `initial_design`, in this process only
    posteriors = hf_posteriors(args.case)
    if missing := [s for s in args.seeds if s not in posteriors]:
        raise SystemExit(f"No HF-only posterior for problems {missing}: run reference_study.py first.")
    rows = load_rows(args.case, study)
    if any(r.get("tau", 0.5) != study_common.TAU for r in rows):  # tau sets the POD modes too, so also for the pretrained surrogates
        raise SystemExit(f"`{study}` has runs with another tau than {study_common.TAU:g}: move them away first.")
    done = {(r["seed"], r["method"]) for r in rows}
    for seed in args.seeds:
        for method in args.methods:
            if (seed, method) not in done:
                row, chains, details = run_one(args.case, seed, method, posteriors[seed], args.n_test, args.n_jobs)
                save_samples(args.case, seed, method, chains, study)  # first, so that every row has its samples
                save_details(args.case, seed, method, details, study)
                add_row(args.case, study, row)
                print({k: v for k, v in row.items() if not k.startswith("posterior")}, flush=True)


if __name__ == "__main__":
    main()
