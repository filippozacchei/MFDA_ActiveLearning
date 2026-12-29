"""Sampling study: how many HF solves does each method need until its chains have converged?

- `ours_separate`: every chain trains a surrogate of its own, which stops by its own rule and is then frozen;
- `lhs_N`: a surrogate trained on a Latin hypercube of N points over the prior;
- `riccius`: every chain samples a surrogate of its own and trains it online: the HF model is called
  only where the surrogate is uncertain, and nothing corrects the posterior. This follows Algorithm 1
  of Riccius et al. (2026), with our POD-GP in place of their GP of the log-likelihood;
- `ours` and `riccius_shared`: the same two, but the chains train one common surrogate. They then
  agree on its error too, which R-hat cannot show, so they only run when asked for with `--methods`.

Ours and `lhs_N` sample alike: frozen surrogate, HF correction after every subchain. All methods
have the same random starts and the same convergence test, and all solves count, training included.

    python sampling_study.py --case toy_problem --seeds 0 1 2 --n-jobs 5
    python plot_studies.py --case toy_problem

Finished runs are kept, so starting again only adds what is missing.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

import numpy as np
import study_common
from study_common import (
    LEARNING,
    MAX_SAMPLING,
    MAX_SUBCHAIN,
    MIN_ESS,
    RHAT,
    SEED_STRIDE,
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
    save_samples,
    solve_all,
    study_parser,
    train_ours,
)

from gp_active_mcmc.surrogates import PODGPSurrogate
from gp_active_mcmc.verification.harness import _share_points
from gp_active_mcmc.verification.methods import (
    _SEED_OFFSETS,
    _init_adaptive_surrogate_mcmc_state,
    _init_pretrained_production_states,
)
from gp_active_mcmc.verification.metrics import gaussian_wasserstein2
from gp_active_mcmc.verification.rounds import ConvergenceConfig, run_until_rhat_converged

LHS_SIZES = (50, 100, 200, 400)
DEFAULT_METHODS = ("ours_separate", "riccius", *(f"lhs_{n}" for n in LHS_SIZES))
METHODS = (*DEFAULT_METHODS, "ours", "riccius_shared")


def after_round(common: PODGPSurrogate | None, n_initial: int) -> Any:
    """Counts the training points of every surrogate, for the limit on them. With `common`, it is then
    trained on the new points of all chains and each chain gets a copy, as in the training of `ours`."""
    def hook(states: list[Any], _hf_evals: list[int]) -> tuple[list[Any], list[int]]:
        known = n_initial if common is None else len(common.X_history)
        sizes = [len(s.model.lf_model.X_history) for s in states]
        total = known + sum(n - known for n in sizes)
        if common is not None and known < total < study_common.LEARNING.max_training_points:
            _share_points(states, common)  # not beyond the limit, where the surrogate gets too large
        hook.total, hook.largest = total, max(sizes) if common is None else total
        return states, [hook.largest] * len(states)
    return hook


def run_one(case: str, seed: int, method: str, posterior: Any, n_test: int, n_jobs: int) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Returns the row of results, and the posterior samples of every chain without the burn-in."""
    m, t0, hook = load_case(case), time.time(), None
    problem = m.build_problem(problem_seed=seed)
    live = m.RESULTS_DIR / "logs" / f"live_{method}_{seed}.log"  # R-hat after every round of the current problem
    live.parent.mkdir(parents=True, exist_ok=True)
    with open(live, "w", buffering=1) as log, contextlib.redirect_stdout(log):
        print(f"problem {seed}, {method}, {study_common.N_INIT} initial solves, started {time.strftime('%H:%M:%S')}")
        if method.startswith("ours"):
            surrogate, X, _ = initial_design(m, problem, seed)
            trained = train_ours(m, problem, seed, surrogate, n_jobs=n_jobs, share=method == "ours")
            states, metas = [t[0] for t in trained], [t[1] for t in trained]
            hf_training = len(X) + sum(meta["n_hf"] for meta in metas)
            training = {
                "trained_to_limit": bool(metas[0]["converged_adaptive"]), "training_rhat": metas[0]["adapt_rhat"],
                "training_steps": [meta["adapt_coarse_evals_used"] for meta in metas],
            }
        elif method in ("riccius", "riccius_shared"):
            surrogate, X, _ = initial_design(m, problem, seed)
            hf_training, training = len(X), {}
            states = [
                _init_adaptive_surrogate_mcmc_state(
                    problem, surrogate=surrogate, gamma_threshold=hf_threshold(problem), theta0=start,
                    seed=seed * SEED_STRIDE + _SEED_OFFSETS["adaptive_surrogate_mcmc"] + i, online_learning=LEARNING,
                )
                for i, start in enumerate(chain_starts(problem, seed))
            ]
            hook = after_round(states[0].model.lf_model.copy() if method == "riccius_shared" else None, len(X))
        else:
            hf_training, training = int(method.removeprefix("lhs_")), {}
            X = latin_hypercube(problem.prior, hf_training, np.random.default_rng([seed, hf_training, 0]))
            surrogate = fit(problem, m.KERNEL, X, solve_all(problem, X, n_jobs))
            states = _init_pretrained_production_states(
                problem, surrogate=surrogate, theta0=chain_starts(problem, seed),
                seed_base=seed * SEED_STRIDE + _SEED_OFFSETS["pretrained"], subsampling_rate=MAX_SUBCHAIN,
            )
        gave_up = method.startswith("ours") and metas[0]["gave_up"]
        run = {  # too many training points: there is no sampling, and the training chains are kept
            "converged": False, "burn_in": 0, "ess_bulk": None, "chains": [t[2] for t in trained], "final_states": states,
        } if gave_up else run_until_rhat_converged(
            [lambda s=s: s for s in states], param_names=problem.param_names,
            config=ConvergenceConfig(
                chunk_size=MAX_SUBCHAIN, max_total_coarse_evals=MAX_SAMPLING, rhat_threshold=RHAT, min_ess=MIN_ESS,
                burn_in_fraction=0.1, n_jobs=n_jobs,
            ),
            post_round_hook=hook, max_hf_evals=study_common.LEARNING.max_training_points if hook else None,
        )
    chains = [np.asarray(c.samples[run["burn_in"] or 0:]) for c in run["chains"]]
    samples = np.concatenate(chains)
    mean, cov = samples.mean(0), np.cov(samples.T)
    # Error of each final surrogate on points of the HF-only posterior.
    test = np.random.default_rng(seed).multivariate_normal(*posterior, size=n_test)
    test = [x for x in test if np.isfinite(problem.prior.logpdf(x))]
    y_hf = solve_all(problem, test, n_jobs)
    if method.startswith("riccius"):  # every HF solve became a training point
        models = [s.model.freeze() for s in run["final_states"]]
        hf_sampling = hook.total - hf_training
        gave_up = not run["converged"] and hook.largest >= study_common.LEARNING.max_training_points
    else:
        models = [s.model for s in states]
        hf_sampling = 0 if gave_up else sum(int(np.sum(c.extras.used_hf)) for c in run["chains"])
    row = {
        "seed": seed, "method": method, "converged": bool(run["converged"]),
        "hf_training": hf_training, "hf_sampling": hf_sampling, "hf_total": hf_training + hf_sampling,
        "too_many_points": gave_up, "points_per_surrogate": [len(model.lf_model.X_history) for model in models],
        "threshold_over_sigma": None if method.startswith("lhs") else hf_threshold(problem) / problem.sigma_obs,
        **training, "subchain": [s.subsampling_rate for s in states],
        "ess_min": float(min((run["ess_bulk"] or {"none": 0.0}).values())),
        "acceptance": [float(np.mean(np.any(np.diff(c.samples, axis=0) != 0, axis=1))) for c in run["chains"]],
        "loglike_error_sd": [
            float(np.std([loglike_error(problem, y, model.coarse(x)) for x, y in zip(test, y_hf, strict=True)])) for model in models
        ],
        "pod_rank": int(models[0].lf_model.pod.rank),
        "w2_to_hf_only": float(gaussian_wasserstein2(mean, cov, *posterior)),
        "posterior_mean": mean.tolist(), "posterior_cov": cov.tolist(), "wall_s": time.time() - t0,
    }
    return row, chains


def main() -> None:
    parser = study_parser(__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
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
    rows, problem = load_rows(args.case, study), load_case(args.case).build_problem(problem_seed=args.seeds[0])
    threshold = hf_threshold(problem) / problem.sigma_obs
    if any(not r["method"].startswith("lhs") and not np.isclose(r.get("threshold_over_sigma", 0.1), threshold) for r in rows):
        raise SystemExit(f"`{study}` has runs with another HF threshold than {threshold:.3g} sigma: move them away first.")
    done = {(r["seed"], r["method"]) for r in rows}
    for seed in args.seeds:
        for method in args.methods:
            if (seed, method) not in done:
                row, chains = run_one(args.case, seed, method, posteriors[seed], args.n_test, args.n_jobs)
                save_samples(args.case, seed, method, chains, study)  # first, so that every row has its samples
                add_row(args.case, study, row)
                print({k: v for k, v in row.items() if not k.startswith("posterior")}, flush=True)


if __name__ == "__main__":
    main()
