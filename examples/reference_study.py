"""HF-only reference: the posterior without any surrogate, against which both studies are judged.

    python reference_study.py --case toy_problem --seeds 0 --n-jobs 5

Every step of these chains is an HF solve, so this is the most expensive part of a case. Finished
problems are skipped, and an interrupted one continues from its last save (about one a minute, between
rounds of 100 steps).
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
from study_common import (
    MAX_SAMPLING,
    MIN_ESS,
    N_CHAINS,
    RHAT,
    SEED_STRIDE,
    add_row,
    chain_starts,
    hf_posteriors,
    load_case,
    study_parser,
)

from gp_active_mcmc.verification.harness import run_hf_only_reference
from gp_active_mcmc.verification.rounds import ConvergenceConfig


def main() -> None:
    args = study_parser(__doc__).parse_args()
    m, done = load_case(args.case), hf_posteriors(args.case)
    for seed in args.seeds:
        if seed in done:
            print(f"problem {seed}: already done")
            continue
        t0, problem = time.time(), m.build_problem(problem_seed=seed)
        folder = m.RESULTS_DIR / "reference"
        # The name depends on the data (rounded, as machines differ in the last digits), so a
        # changed problem never continues from another one's chains.
        data = hashlib.sha256((np.round(problem.y_obs, 6) + 0.0).tobytes()).hexdigest()[:8]
        checkpoint = folder / f"seed_{seed}_mesh{getattr(m, 'MESH_SIZE', None)}_{data}.partial"
        run, chains = run_hf_only_reference(
            problem, n_chains=N_CHAINS, seed_base=seed * SEED_STRIDE, theta0=chain_starts(problem, seed),
            convergence=ConvergenceConfig(
                chunk_size=100, max_total_coarse_evals=MAX_SAMPLING, rhat_threshold=RHAT, min_ess=MIN_ESS,
                burn_in_fraction=0.1, n_jobs=args.n_jobs,
            ),
            checkpoint=checkpoint,
        )
        samples = np.concatenate([c.samples[run["burn_in"] or 0:] for c in chains])
        row = {
            "seed": seed, "converged": bool(run["converged"]), "hf_total": sum(c.n_steps for c in chains),
            "ess_min": float(min((run["ess_bulk"] or {"none": 0.0}).values())), "mesh_size": getattr(m, "MESH_SIZE", None),
            "theta_true": np.asarray(problem.theta_true).tolist(), "posterior_mean": samples.mean(0).tolist(),
            "posterior_cov": np.cov(samples.T).tolist(), "wall_s": time.time() - t0,
        }
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"seed_{seed}_chains.npz", **{f"chain_{i}": c.samples for i, c in enumerate(chains)})
        add_row(args.case, "reference", row)
        checkpoint.unlink(missing_ok=True)
        print({k: v for k, v in row.items() if k != "posterior_cov"}, flush=True)


if __name__ == "__main__":
    main()
