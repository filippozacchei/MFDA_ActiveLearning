"""Check a case before the long runs: every problem is built and solved once at its true parameters.

    python prepare_case.py --case left_ventricle --n-jobs 5

The first problem runs alone, so that meshes and compiled solver code are stored before several
processes need them at the same time. Prints the time of one HF solve.
"""

from __future__ import annotations

import time

import joblib
import numpy as np
from study_common import load_case, study_parser


def check(case: str, seed: int) -> tuple[int, float, bool]:
    problem = load_case(case).build_problem(problem_seed=seed)
    problem.hf_forward(problem.theta_true)  # loads the solver
    t0 = time.time()
    y = np.asarray(problem.hf_forward(problem.theta_true))
    return seed, time.time() - t0, bool(np.isfinite(y).all() and np.isfinite(problem.y_obs).all())


def main() -> None:
    args = study_parser(__doc__).parse_args()
    first, *others = args.seeds
    rows = [check(args.case, first)]
    print(f"problem {first}: {rows[0][1]:.2f} s per HF solve", flush=True)
    rows += joblib.Parallel(n_jobs=args.n_jobs)(joblib.delayed(check)(args.case, s) for s in others)
    seconds = [r[1] for r in rows]
    print(f"{len(rows)} problems solved, {np.median(seconds):.2f} s per HF solve (slowest {max(seconds):.2f} s)")
    if bad := [r[0] for r in rows if not r[2]]:
        raise SystemExit(f"Not finite: problems {bad}")


if __name__ == "__main__":
    main()
