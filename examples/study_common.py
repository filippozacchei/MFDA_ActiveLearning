"""What the training and sampling studies share: the cases, the settings and the baseline design.

Every setting is the same in all cases. The accuracy of the surrogate is set by `TAU` alone: its
RMSE must stay below tau * sigma / sqrt(m), and the discarded POD modes may use half of that.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.stats import qmc

from gp_active_mcmc.surrogates import PODGPSurrogate
from gp_active_mcmc.utils.rng import set_seed
from gp_active_mcmc.verification import methods
from gp_active_mcmc.verification.design import (
    OnlineLearningConfig,
    active_learning_offline_design,
    build_initial_surrogate,
)
from gp_active_mcmc.verification.harness import (
    _chain_starts,
    _init_adaptive_stm_production_states_independent,
)

CASES = {"toy_problem": "msd_methods", "navier_stokes": "ns_methods", "left_ventricle": "lv_methods"}

TAU = 1.0  # tolerated surrogate error in the log-likelihood
N_INIT = 25  # initial solves, drawn from the prior; as many as between two refits
MAX_SUBCHAIN = 100  # most surrogate steps between two HF solves, in training and in sampling
POD_REFIT_EVERY = 25  # new solves between two refits of the POD and the GP
N_CHAINS = 5
ERROR_MEMORY = 0.8  # the subchain length follows an average of the last errors, about five of them
ADAPT_RHAT, PATIENCE, MAX_ADAPT = 1.1, 5, 10_000  # end of training; the last is a cap per chain
MAX_TRAINING_POINTS = 1_000  # per surrogate; a GP with more is too expensive. HF checks in sampling do not count
RHAT, MIN_ESS, MAX_SAMPLING = 1.01, 400.0, 50_000  # end of sampling, HF-only chains included
SEED_STRIDE = 10_000  # as in the cases' run.py

LEARNING = OnlineLearningConfig(
    pod_refit_every=POD_REFIT_EVERY, pod_refit_max=None, tau=TAU, patience=PATIENCE, adapt_rhat=ADAPT_RHAT,
    max_training_points=MAX_TRAINING_POINTS, defer_updates=True, error_memory=ERROR_MEMORY,
)


def load_case(case: str) -> Any:
    folder = str(Path(__file__).resolve().parent / case)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    module = importlib.import_module(CASES[case])
    module.RESULTS_DIR.mkdir(exist_ok=True)
    return module


def load_rows(case: str, study: str) -> list[dict[str, Any]]:
    """All results of a study. There is one file per problem, so that jobs running different
    problems never write to the same file."""
    files = sorted((load_case(case).RESULTS_DIR / study).glob("seed_*.jsonl"))
    return [json.loads(line) for file in files for line in file.read_text().splitlines()]


def add_row(case: str, study: str, row: dict[str, Any]) -> None:
    folder = load_case(case).RESULTS_DIR / study
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"seed_{row['seed']}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def samples_file(case: str, seed: int, method: str, study: str = "sampling") -> Path:
    return load_case(case).RESULTS_DIR / study / f"seed_{seed}_{method}.npz"


def save_samples(case: str, seed: int, method: str, chains: list[np.ndarray], study: str = "sampling") -> None:
    """Posterior samples of every chain of the sampling study, without the burn-in."""
    file = samples_file(case, seed, method, study)
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(".partial")
    with open(partial, "wb") as f:
        np.savez_compressed(f, **{f"chain_{i}": x for i, x in enumerate(chains)})
    partial.replace(file)  # never leaves a half-written file


def save_details(case: str, seed: int, method: str, details: dict[str, Any], study: str = "sampling") -> None:
    """Everything needed to draw one run: see `run_one` in `sampling_study.py`."""
    file = samples_file(case, seed, method, study).with_suffix(".joblib")
    file.parent.mkdir(parents=True, exist_ok=True)
    partial = file.with_suffix(".partial")
    joblib.dump(details, partial, compress=3)
    partial.replace(file)


def hf_posteriors(case: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Mean and covariance of the HF-only posterior of every problem solved by `reference_study.py`."""
    mesh_size = getattr(load_case(case), "MESH_SIZE", None)
    return {
        r["seed"]: (np.array(r["posterior_mean"]), np.array(r["posterior_cov"]))
        for r in load_rows(case, "reference") if r["mesh_size"] == mesh_size
    }


def hf_threshold(problem: Any) -> float:
    """The online methods call the HF model where the surrogate's uncertainty, averaged over the
    measurements, is above this: the same limit as for the real error that ends the training of `ours`."""
    return float(TAU * problem.sigma_obs / np.sqrt(np.size(problem.y_obs)))


def solve_all(problem: Any, X: Any, n_jobs: int = 1) -> np.ndarray:
    return np.array(joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(problem.hf_forward)(x) for x in X))


def study_parser(doc: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=list(CASES), default="toy_problem")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(25)), help="Problems to run (default 0 to 24).")
    parser.add_argument("--n-jobs", type=int, default=1, help="Processes: chains or HF solves in parallel.")
    return parser


def loglike_error(problem: Any, y_hf: Any, y_lf: Any) -> float:
    """HF minus surrogate log-likelihood, up to a constant."""
    noise = problem.sigma_obs**2
    total = noise + np.asarray(y_lf.variance)
    hf = np.sum((problem.y_obs - y_hf) ** 2) / noise
    lf = np.sum((problem.y_obs - np.asarray(y_lf)) ** 2 / total + np.log(total / noise))
    return float(-0.5 * (hf - lf))


def latin_hypercube(prior: Any, n: int, rng: np.random.Generator) -> np.ndarray:
    """Latin hypercube with the prior's marginals; exact for independent parameters, as in all cases."""
    marginals = np.asarray(prior.rvs(size=200_000, random_state=np.random.default_rng(0)))
    u = qmc.LatinHypercube(d=marginals.shape[1], seed=rng).random(n)
    return np.column_stack([np.quantile(marginals[:, j], u[:, j]) for j in range(u.shape[1])])


def fit(problem: Any, kernel: Any, X: np.ndarray, Y: np.ndarray, *, tau: float = TAU) -> PODGPSurrogate:
    """A POD-GP fitted from scratch on these solves."""
    return active_learning_offline_design(  # the budget equals the design, so nothing is added
        problem, X, Y, gamma_threshold=0.0, kernel=kernel, rng=np.random.default_rng(0), max_total_budget=len(X), tau=tau,
    )


def initial_design(m: Any, problem: Any, seed: int) -> tuple[PODGPSurrogate, np.ndarray, np.ndarray]:
    return build_initial_surrogate(problem, set_seed(1_000 + seed), n_init=N_INIT, kernel=m.KERNEL, tau=TAU)


def memory_gb() -> float:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024**2


def points_active(m: Any, problem: Any, seed: int, n: int, max_memory_gb: float) -> dict[str, Any]:
    """Active learning over the prior, without data: from the same initial solves as `ours`, the next point is
    always the one with the largest surrogate variance times prior density. Fewer points are the first of these."""
    _, X, Y = initial_design(m, problem, seed)

    def guard(surrogate: Any) -> None:
        gc.collect()  # GPy models hold reference cycles, so replaced ones linger otherwise
        if (used := memory_gb()) > max_memory_gb:
            raise MemoryError(f"{used:.1f} GB at {surrogate.gp.n_train} points; raise --max-memory-gb if there is room.")

    trained = active_learning_offline_design(
        problem, X, Y, gamma_threshold=0.0, kernel=m.KERNEL, tau=TAU, weight_by_prior=True, callback=guard,
        rng=set_seed(seed * SEED_STRIDE + methods._SEED_OFFSETS["training_cost_offline"]), pod_refit_every=POD_REFIT_EVERY,
        max_total_budget=n, stop_at_limit=False,
    )
    assert trained.X_history is not None
    return {"X": trained.X_history.tolist(), "n_init": len(X)}


def chain_starts(problem: Any, seed: int) -> np.ndarray:
    return _chain_starts(problem, None, n_chains=N_CHAINS, seed_base=seed * SEED_STRIDE)


def train_ours(m: Any, problem: Any, seed: int, surrogate: PODGPSurrogate, *, n_jobs: int = 1) -> list[Any]:
    """Posterior-guided training of one surrogate per chain, all from the same initial one:

    1. a subchain runs on "HF if the surrogate is uncertain, surrogate otherwise";
    2. the HF model is solved at its last point, which is accepted or rejected (`fine`);
    3. only then does the surrogate learn the new solves and the proposal adapt;
    4. every five corrections, the subchain is doubled or halved according to the surrogate's error.

    It ends when the chains agree (`ADAPT_RHAT`) and the errors have stayed small (`PATIENCE`).
    Returns one (production state with the frozen surrogate, summary, training chain) per chain."""
    return _init_adaptive_stm_production_states_independent(
        problem, surrogate=surrogate, gamma_threshold=hf_threshold(problem), max_adapt_coarse_evals=MAX_ADAPT,
        seed_base=seed * SEED_STRIDE + methods._SEED_OFFSETS["adaptive_stm"], n_chains=N_CHAINS,
        theta0=chain_starts(problem, seed), online_learning=LEARNING, max_subchain=MAX_SUBCHAIN, n_jobs=n_jobs,
        parallel_backend=None,
    )
