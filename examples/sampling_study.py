"""Sampling study: how many HF solves does each method need until its chains have converged?

- `ours`: the common surrogate is trained by the chains, stops by its own rule and is then frozen;
- `lhs_N`: a surrogate trained on a Latin hypercube of N points over the prior;
- `riccius`: every chain samples a surrogate of its own and trains it online: the HF model is called
  only where the surrogate is uncertain, and nothing corrects the posterior. This follows Algorithm 1
  of Riccius et al. (2026), with our POD-GP in place of their GP of the log-likelihood;
- `riccius_shared`: the same, but the chains train one common surrogate, as those of `ours` do. It
  separates what sharing brings from what the HF correction brings.

`ours` and `lhs_N` sample alike: frozen surrogate, HF correction after every subchain. All methods
have the same random starts and the same convergence test, and all solves count, training included.

    python sampling_study.py --case toy_problem --seeds 0 1 2 --n-jobs 5
    python plot_studies.py --case toy_problem

Finished runs are kept, so starting again only adds what is missing.
"""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any

import numpy as np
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
METHODS = ("ours", "riccius", "riccius_shared", *(f"lhs_{n}" for n in LHS_SIZES))


def sharing(common: PODGPSurrogate) -> Any:
    """After every round, trains `common` on the new points of all chains and gives each chain a
    copy, as in the training of `ours`."""
    def share(states: list[Any], hf_evals: list[int]) -> tuple[list[Any], list[int]]:
        if any(len(s.model.lf_model.X_history) > len(common.X_history) for s in states):
            _share_points(states, common)
        return states, hf_evals
    return share


def run_one(case: str, seed: int, method: str, posterior: Any, n_test: int, n_jobs: int) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Returns the row of results, and the posterior samples of every chain without the burn-in."""
    m, t0, share = load_case(case), time.time(), None
    problem = m.build_problem(problem_seed=seed)
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        if method == "ours":
            surrogate, X, _ = initial_design(m, problem, seed)
            trained = train_ours(m, problem, seed, surrogate, n_jobs=n_jobs)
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
                    problem, surrogate=surrogate, gamma_threshold=m.GAMMA_THRESHOLD, theta0=start,
                    seed=seed * SEED_STRIDE + _SEED_OFFSETS["adaptive_surrogate_mcmc"] + i, online_learning=LEARNING,
                )
                for i, start in enumerate(chain_starts(problem, seed))
            ]
            if method == "riccius_shared":
                common = states[0].model.lf_model.copy()
                share = sharing(common)
        else:
            hf_training, training = int(method.removeprefix("lhs_")), {}
            X = latin_hypercube(problem.prior, hf_training, np.random.default_rng([seed, hf_training, 0]))
            surrogate = fit(problem, m.KERNEL, X, solve_all(problem, X, n_jobs))
            states = _init_pretrained_production_states(
                problem, surrogate=surrogate, theta0=chain_starts(problem, seed),
                seed_base=seed * SEED_STRIDE + _SEED_OFFSETS["pretrained"], subsampling_rate=MAX_SUBCHAIN,
            )
        run = run_until_rhat_converged(
            [lambda s=s: s for s in states], param_names=problem.param_names,
            config=ConvergenceConfig(
                chunk_size=MAX_SUBCHAIN, max_total_coarse_evals=MAX_SAMPLING, rhat_threshold=RHAT, min_ess=MIN_ESS,
                burn_in_fraction=0.1, n_jobs=n_jobs,
            ),
            post_round_hook=share,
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
        learned = [len(model.lf_model.X_history) - hf_training for model in models]
        hf_sampling = learned[0] if share else sum(learned)
    else:
        models = [s.model for s in states]
        hf_sampling = sum(int(np.sum(c.extras.used_hf)) for c in run["chains"])
    row = {
        "seed": seed, "method": method, "converged": bool(run["converged"]),
        "hf_training": hf_training, "hf_sampling": hf_sampling, "hf_total": hf_training + hf_sampling,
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
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--n-test", type=int, default=100, help="Posterior points for the surrogate error (not counted).")
    args = parser.parse_args()
    posteriors = hf_posteriors(args.case)
    if missing := [s for s in args.seeds if s not in posteriors]:
        raise SystemExit(f"No HF-only posterior for problems {missing}: run reference_study.py first.")
    done = {(r["seed"], r["method"]) for r in load_rows(args.case, "sampling")}
    for seed in args.seeds:
        for method in args.methods:
            if (seed, method) not in done:
                row, chains = run_one(args.case, seed, method, posteriors[seed], args.n_test, args.n_jobs)
                save_samples(args.case, seed, method, chains)  # first, so that every row has its samples
                add_row(args.case, "sampling", row)
                print({k: v for k, v in row.items() if not k.startswith("posterior")}, flush=True)


if __name__ == "__main__":
    main()
