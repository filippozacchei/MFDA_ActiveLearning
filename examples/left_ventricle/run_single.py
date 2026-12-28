"""Runs Adaptive STM on one left-ventricle problem and saves chains and a summary.

Differs from the sweep harness in four deliberate ways: after the surrogate is frozen the
proposal is tuned on it (`tune_proposal`, no HF solves) before production; chains start from different prior
draws (so R-hat is informative), the proposal is frozen with the surrogate (so production is
a genuinely fixed kernel), and HF solves spent in the adaptive phase are counted.
No HF-only reference is run here, so this checks convergence and recovery, not posterior accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import tinyDA as tda
from lv_methods import (
    PARAM_NAMES,
    PRIOR_STD,
    RESULTS_DIR,
    DiagonalGPLogLike,
    HFForward,
    build_problem,
)

from gp_active_mcmc.surrogates import PODGPSurrogate
from gp_active_mcmc.surrogates.gp import MultiOutputGP
from gp_active_mcmc.surrogates.pod import POD
from gp_active_mcmc.verification.design import (
    OnlineLearningConfig,
    _adaptive_pod_rank,
    build_initial_surrogate,
)
from gp_active_mcmc.verification.harness import _init_adaptive_stm_production_states_independent
from gp_active_mcmc.verification.methods import _init_adaptive_stm_production_state
from gp_active_mcmc.verification.rounds import ConvergenceConfig, run_until_rhat_converged

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--n-chains", type=int, default=4)
parser.add_argument("--n-init", type=int, default=50)
parser.add_argument("--max-adapt", type=int, default=2000)
parser.add_argument("--max-coarse", type=int, default=50_000)
parser.add_argument("--reuse-adapt", action="store_true", help="Reuse the saved adaptive phase.")
parser.add_argument("--subchain", type=int, default=None, help="Override the production subchain length.")
parser.add_argument("--enrich", type=int, nargs="*", default=[], metavar="N",
                    help="Pool all chains' HF points into one shared surrogate, then add N posterior points per round.")
parser.add_argument("--no-tune", action="store_true", help="Freeze the proposal as adaptation left it.")
parser.add_argument("--tau", type=float, default=None,
                    help="Run the library's method unchanged with this accuracy setting: separate surrogates, and the "
                    "proposal keeps adapting in production (no pooling, tuning or freezing of the proposal).")
parser.add_argument("--patience", type=int, default=5, help="Accuracy checks in a row that end adaptation.")
parser.add_argument("--adapt-rhat", type=float, default=None,
                    help="With --tau: end adaptation once R-hat across the chains is at most this value.")
parser.add_argument("--tag", default="", help="Suffix for the production outputs.")
args = parser.parse_args()


class LoggedHF(HFForward):
    """Appends one line per HF solve to `log`, to follow a run from outside."""

    log = ""

    def __call__(self, theta):
        y = super().__call__(theta)
        if self.log:
            with open(self.log, "a") as f:
                f.write(f"{os.getpid()} {time.time():.0f}\n")
        return y


def drop_stale_outputs(states, hf_evals):
    """`CoarseOutput` loses `variance` when pickled, so a cached output returned by a worker
    process would be re-scored without the surrogate's uncertainty. Force a re-evaluation."""
    for state in states:
        state.model._last_coarse_theta = state.model._last_coarse_output = None
    return states, hf_evals


def fit_surrogate(X, Y):
    pod = POD(rank=_adaptive_pod_rank(Y, n_current=len(X), energy_threshold=0.9999, r_max_cap=None)).fit(Y)
    gp = MultiOutputGP(X_train=X, Y_train=pod.transform(Y), kernel="matern52", ard=True, noise_variance=1e-6)
    return PODGPSurrogate(pod=pod, gp=gp, X_history=X.copy(), Y_history=Y.copy())


def pool_and_enrich(res, problem, t0):
    """One shared surrogate from every chain's HF points, refined at its own posterior.

    `target_error` compares the surrogate's per-output RMSE with the noise, but errors add up
    over all outputs in the likelihood. What controls delayed acceptance is the spread of the
    log-likelihood error over the posterior, so that is reported here, on points not yet used."""
    lfs = [r[0].model.lf_model for r in res]
    X, idx = np.unique(np.vstack([lf.X_history for lf in lfs]), axis=0, return_index=True)
    Y = np.vstack([lf.Y_history for lf in lfs])[idx]
    noise, report = problem.sigma_obs**2, []
    surrogate = fit_surrogate(X, Y)
    for k, n_new in enumerate(args.enrich):
        for state, _, _ in res:
            state.model.lf_model = surrogate
        draws = joblib.Parallel(n_jobs=args.n_chains)(
            joblib.delayed(tune_proposal)(r[0], problem, 700 + 10 * k + i) for i, r in enumerate(res)
        )
        pool = np.concatenate([d[2] for d in draws])
        new = pool[np.random.default_rng(50 + k).choice(len(pool), n_new, replace=False)]
        Y_new = np.array(joblib.Parallel(n_jobs=args.n_chains)(joblib.delayed(HFForward())(x) for x in new))
        errors = {}
        for name, lf in [("pooled" if k == 0 else f"round_{k}", surrogate)] + ([(f"chain_{i + 1}", lf) for i, lf in enumerate(lfs)] if k == 0 else []):
            mean, var = (np.asarray(a) for a in lf.predict(new))
            approx = -0.5 * np.sum((problem.y_obs - mean) ** 2 / (var + noise) + np.log1p(var / noise), axis=1)
            exact = -0.5 * np.sum((problem.y_obs - Y_new) ** 2, axis=1) / noise
            errors[name] = {"loglik_error_sd": float(np.std(approx - exact)),
                            "rmse_over_sigma": float(np.sqrt(np.mean((mean - Y_new) ** 2) / noise)), "n_train": int(lf.gp.n_train)}
        report.append(errors)
        print(f"[{time.time() - t0:.0f}s] errors on {n_new} new posterior points: {json.dumps(errors)}", flush=True)
        X, Y = np.vstack([X, new]), np.vstack([Y, Y_new])
        surrogate = fit_surrogate(X, Y)
    for state, _, _ in res:
        state.model.lf_model = surrogate
    return report


def tune_proposal(state, problem, seed, n_walkers=32, n_steps=1500, n_stages=4):
    """Random-walk proposal shaped by the frozen surrogate's own posterior.

    Uses only surrogate evaluations. Production then runs with this proposal fixed, so
    the delayed-acceptance kernel stays time-homogeneous."""
    rng = np.random.default_rng(seed)
    lf, noise = state.model.lf_model, problem.sigma_obs**2

    def logpost(theta):
        mean, var = (np.asarray(a) for a in lf.predict(theta))
        var = var + noise
        return -0.5 * np.sum((problem.y_obs - mean) ** 2 / var + np.log(var), axis=1) + problem.prior.logpdf(theta)

    d = len(state.theta_current)
    cov = np.array(state.proposal.C) * state.proposal.scaling**2
    x = np.repeat(state.theta_current[None], n_walkers, axis=0)
    lp = logpost(x)
    scale = 1.0
    for _ in range(n_stages):
        root, kept, accepted = np.linalg.cholesky(cov), [], []
        for step in range(n_steps // n_stages):
            prop = x + scale * rng.standard_normal(x.shape) @ root.T
            lp_prop = logpost(prop)
            ok = np.log(rng.random(n_walkers)) < lp_prop - lp
            x[ok], lp[ok] = prop[ok], lp_prop[ok]
            accepted.append(ok.mean())
            if step >= n_steps // n_stages // 3:
                kept.append(x.copy())
        cov, scale = np.cov(np.concatenate(kept).T) * 2.38**2 / d, 1.0
    state.proposal = tda.GaussianRandomWalk(C=cov, scaling=1.0, adaptive=False)
    return state, float(np.mean(accepted)), np.concatenate(kept)


def adapt(problem, surrogate, theta0, seed):
    t = time.time()
    state, meta, chain = _init_adaptive_stm_production_state(
        problem, surrogate=surrogate, gamma_threshold=0.1 * problem.sigma_obs, max_adapt_coarse_evals=args.max_adapt,
        seed=seed, theta0=theta0, max_subchain=50,
        # 0.99 keeps too few modes to represent the scar; see the POD ranks in the output.
        online_learning=OnlineLearningConfig(pod_refit_every=25, pod_refit_max=10, rank_energy_threshold=0.9999, tau=args.tau,
                                             patience=args.patience),
    )
    old = state.proposal
    meta = {**meta, "n_hf": int(np.sum(chain.extras.used_hf)), "scaling": float(old.scaling), "wall_s": time.time() - t}
    if args.tau is not None:
        return state, meta, chain
    state.proposal = tda.GaussianRandomWalk(C=np.array(old.C), scaling=float(old.scaling), adaptive=False)
    return state, meta, chain


def run_adaptive_phase(problem, t0):
    # Same draws build_initial_surrogate makes, solved in parallel first.
    rng = np.random.default_rng(1_000 + args.seed)
    X = [np.asarray(problem.prior.rvs(random_state=rng), dtype=float) for _ in range(args.n_init)]
    Y = joblib.Parallel(n_jobs=args.n_chains)(joblib.delayed(HFForward())(x) for x in X)
    problem.hf_forward.memo = {x.tobytes(): y for x, y in zip(X, Y, strict=True)}
    surrogate, _, _ = build_initial_surrogate(
        problem, np.random.default_rng(1_000 + args.seed), n_init=args.n_init, kernel="matern52", rank_energy_threshold=0.9999,
        tau=args.tau,
    )
    problem.hf_forward.memo = {}
    print(f"[{time.time() - t0:.0f}s] design done, POD rank {surrogate.pod.rank}", flush=True)

    starts = problem.prior.rvs(size=args.n_chains, random_state=np.random.default_rng(77 + args.seed))
    if args.adapt_rhat is not None:
        assert args.tau is not None, "--adapt-rhat needs --tau"
        return _init_adaptive_stm_production_states_independent(
            problem, surrogate=surrogate, gamma_threshold=0.1 * problem.sigma_obs, max_adapt_coarse_evals=args.max_adapt,
            seed_base=400 + args.seed * 10_000, n_chains=args.n_chains, theta0=starts, max_subchain=50,
            online_learning=OnlineLearningConfig(pod_refit_every=25, pod_refit_max=10, tau=args.tau, patience=args.patience,
                                                 adapt_rhat=args.adapt_rhat),
            n_jobs=args.n_chains, parallel_backend=None,
        )
    res = joblib.Parallel(n_jobs=args.n_chains)(
        joblib.delayed(adapt)(problem, surrogate, s, 400 + args.seed * 10_000 + i) for i, s in enumerate(starts)
    )
    return res


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / (f"single_seed_{args.seed}" + ("" if args.tau is None else f"_tau{args.tau:g}{args.tag}"))
    t0 = time.time()
    problem = build_problem(problem_seed=args.seed)
    if args.tau is not None:
        assert not args.enrich, "--tau keeps the surrogates separate"
        problem.hf_forward = LoggedHF()
        problem.hf_forward.log = f"{out}_progress.txt"

    if args.reuse_adapt:
        res = joblib.load(f"{out}_adapt.joblib")["res"]
    else:
        res = run_adaptive_phase(problem, t0)
        joblib.dump({"res": res, "problem_seed": args.seed}, f"{out}_adapt.joblib", compress=3)
    metas = [r[1] for r in res]
    for r in res:
        print(f"[{time.time() - t0:.0f}s] adapted: {r[1]} L={r[0].subsampling_rate} rank={r[0].model.lf_model.pod.rank} "
              f"end z={np.round((r[0].theta_current - problem.theta_true) / PRIOR_STD, 2)}", flush=True)

    enrichment = pool_and_enrich(res, problem, t0) if args.enrich else []
    if not args.no_tune and args.tau is None:
        tuned = joblib.Parallel(n_jobs=args.n_chains)(
            joblib.delayed(tune_proposal)(r[0], problem, 900 + i) for i, r in enumerate(res)
        )
        res = [(state, meta, chain) for (state, _, _), (_, meta, chain) in zip(tuned, res, strict=True)]
        print(f"[{time.time() - t0:.0f}s] proposals tuned, surrogate acceptance {[round(a, 2) for _, a, _ in tuned]}", flush=True)
    for state, _, _ in res:
        state.subsampling_rate = args.subchain or state.subsampling_rate
        state.model._last_coarse_theta = state.model._last_coarse_output = None
        coarse = state.posterior[0]
        coarse.likelihood = DiagonalGPLogLike(data=problem.y_obs, covariance=problem.sigma_obs**2 * np.eye(len(problem.y_obs)))

    run = run_until_rhat_converged(
        [lambda s=r[0]: s for r in res], param_names=PARAM_NAMES, label="adaptive_stm",
        post_round_hook=drop_stale_outputs,
        config=ConvergenceConfig(chunk_size=10 * max(r[0].subsampling_rate for r in res), max_total_coarse_evals=args.max_coarse, min_ess=400.0, patience=3,
                                 n_jobs=args.n_chains, burn_in_fraction=0.1),
    )
    # Chains differ in length when their subchains do: save them one by one, before anything else.
    chains = [np.asarray(c.samples) for c in run["chains"]]
    burn = [int(0.1 * len(c)) for c in chains]
    if args.tau is None:
        out = out.with_name(out.name + args.tag)
    np.savez(f"{out}_chains.npz", burn_in=burn, **{f"chain_{i + 1}": c for i, c in enumerate(chains)})
    post = np.concatenate([c[b:] for c, b in zip(chains, burn, strict=True)])
    prod_hf = sum(int(np.sum(c.extras.used_hf)) for c in run["chains"])
    accept = [float(np.mean(np.any(np.diff(c, axis=0) != 0, axis=1))) for c in chains]
    summary = {
        "stop_reason": run["stop_reason"], "rhat": run["rhat"], "ess_bulk": run["ess_bulk"], "da_acceptance": accept,
        "subchain": [r[0].subsampling_rate for r in res], "hf_design": args.n_init, "hf_adapt": sum(m["n_hf"] for m in metas), "hf_enrich": sum(args.enrich), "hf_production": prod_hf, "enrichment": enrichment,
        "tau": args.tau, "patience": args.patience, "adapt_rhat": args.adapt_rhat, "pod_rank": [r[0].model.lf_model.pod.rank for r in res],
        "truth": problem.theta_true.tolist(), "mean": post.mean(0).tolist(), "std": post.std(0).tolist(),
        "adapt": metas, "wall_s": time.time() - t0,
    }
    (RESULTS_DIR / f"{out.name}.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n" + json.dumps(summary, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
