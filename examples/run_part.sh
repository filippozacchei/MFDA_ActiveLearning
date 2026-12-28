#!/usr/bin/env bash
# Runs one part of the paper's studies for one case.
#
#   ./run_part.sh <ode|ns|lv> <part> [problem ...]
#
#   part 0  check: builds meshes, compiles the solver, times one HF solve per problem
#   part 1  HF-only reference (needed by parts 2 and 3)
#   part 2  training study
#   part 3  sampling study
#   part 4  figures and table
#
# Problems default to 0 1 ... 24. In a Slurm job array the array index is the problem.
# JOBS sets the number of processes (default 5, one per chain). Finished work is skipped,
# so an interrupted part can simply be started again; part 1 even continues within a problem.
set -euo pipefail

usage() { sed -n '2,15p' "$0"; exit 1; }
[ $# -ge 2 ] || usage
case "$1" in ode) name=toy_problem ;; ns) name=navier_stokes ;; lv) name=left_ventricle ;; *) usage ;; esac
part=$2; shift 2
if [ $# -gt 0 ]; then problems=("$@"); else read -r -a problems <<< "${SLURM_ARRAY_TASK_ID:-0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24}"; fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1  # one core per process
cd "$(dirname "$0")"
run() { python -u "$1" --case "$name" --seeds "${problems[@]}" --n-jobs "${JOBS:-5}"; }
case "$part" in
  0) run prepare_case.py ;;
  1) run reference_study.py ;;
  2) run training_study.py ;;
  3) run sampling_study.py ;;
  4) python plot_studies.py --case "$name" ;;
  *) usage ;;
esac
