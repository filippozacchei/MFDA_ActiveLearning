"""Three figures that look inside single runs of `sampling_study.py`, from their `.joblib` files:

1. `run_points_N`: where each method spends its HF solves, over the prior and close to the posterior;
2. `run_traces_N`: the chains of each method, with their HF solves;
3. `run_surrogates_N`: the surrogates against the HF model near the posterior.

    python plot_runs.py --case toy_problem --seeds 1 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from plot_studies import INK, MUTED, STYLE, save
from riccius import loglike
from study_common import CASES, hf_posteriors, load_case, load_rows, samples_file

METHODS = {
    "ours_separate": ("Ours", STYLE["ours"][1]),
    "riccius": ("No DA correction", "#f47230"),
    "riccius_loglike": ("Riccius et al.", "#7a4cc2"),
}
GREY = "#d4d4d4"


def ellipse(posterior: Any, **style: Any) -> Ellipse:
    """95% region of the first two parameters, for the Gaussian with the HF-only mean and covariance."""
    mean, cov = posterior
    w, v = np.linalg.eigh(np.asarray(cov)[:2, :2])
    return Ellipse(mean[:2], *(2 * np.sqrt(5.991 * w)), angle=np.degrees(np.arctan2(v[1, 0], v[0, 0])), **style)


def worst_chain(run: dict[str, Any], posterior: Any) -> int:
    """The chain whose posterior mean is the furthest from the HF-only one, in posterior sd."""
    mean, sd = posterior[0], np.sqrt(np.diag(posterior[1]))
    return int(np.argmax([np.max(np.abs(c[run["burn_in"] or 0:].mean(0) - mean) / sd) for c in run["chains"]]))


def outcome(row: dict[str, Any]) -> str:
    return f"{row['hf_total']:,} HF solves, " + ("converged" if row["converged"] else "not converged")


def plot_points(runs: dict[str, Any], rows: dict[str, Any], problem: Any, posterior: Any, out: Path, *, zoom: float = 8.0) -> None:
    mean, sd = np.asarray(posterior[0]), np.sqrt(np.diag(posterior[1]))
    everything = np.concatenate([x[:, :2] for run in runs.values() for x in run["surrogate_X"]])
    lo, hi = everything.min(0), everything.max(0)
    lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
    fig, axes = plt.subplots(2, len(runs), figsize=(3.6 * len(runs), 7.2), sharex="row", sharey="row", layout="constrained", squeeze=False)
    for j, (k, run) in enumerate(runs.items()):
        label, color = METHODS[k]
        n0 = run["n_init"]
        initial, added = run["surrogate_X"][0][:n0], np.concatenate([x[n0:] for x in run["surrogate_X"]])
        # In the sampling of ours, the HF model is solved where a subchain ends.
        checks = np.concatenate(run["chains"]) if k == "ours_separate" else np.empty((0, len(mean)))
        for ax in axes[:, j]:
            ax.add_patch(ellipse(posterior, facecolor=GREY, edgecolor="none", zorder=1))
            ax.add_patch(ellipse(posterior, fill=False, edgecolor=INK, lw=1.2, zorder=5))
            ax.scatter(*checks[:, :2].T, s=7, color=MUTED, alpha=0.35, lw=0, zorder=2)
            ax.scatter(*added[:, :2].T, s=17, color=color, alpha=0.75, edgecolor="white", linewidth=0.4, zorder=3)
            ax.scatter(*initial[:, :2].T, s=26, marker="x", color=INK, linewidth=1, zorder=4)
        near = int(np.sum(np.all(np.abs(added - mean) <= zoom * sd, axis=1)))
        axes[0, j].set_title(f"{label}\n{outcome(rows[k])}", fontsize=10, loc="left")
        axes[1, j].set_title(f"{near:,} of {len(added):,} added points", fontsize=10, loc="left")
        axes[1, j].set_xlabel(problem.param_names[0])
    axes[0, 0].set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
    axes[1, 0].set(xlim=(mean[0] - zoom * sd[0], mean[0] + zoom * sd[0]), ylim=(mean[1] - zoom * sd[1], mean[1] + zoom * sd[1]))
    axes[0, 0].set_ylabel(f"{problem.param_names[1]}  (all points)")
    axes[1, 0].set_ylabel(f"{problem.param_names[1]}  (close to the posterior)")
    fig.legend(
        handles=[
            Patch(facecolor=GREY, edgecolor=INK, label="HF-only posterior, 95%"),
            Line2D([], [], color=INK, marker="x", ls="", label="Initial points"),
            Line2D([], [], color=MUTED, marker="o", ms=6, mec="white", ls="", label="Added training points (colour of the method)"),
            Line2D([], [], color=MUTED, alpha=0.5, marker=".", ls="", label="HF checks in sampling (ours)"),
        ],
        loc="outside upper center", ncols=2, fontsize=9,
    )
    save(fig, out)


def plot_traces(runs: dict[str, Any], rows: dict[str, Any], problem: Any, posterior: Any, out: Path) -> None:
    """Chains in posterior sd from the HF-only mean; linear within 4 sd and logarithmic beyond."""
    mean, sd = np.asarray(posterior[0]), np.sqrt(np.diag(posterior[1]))
    d = min(3, len(mean))
    fig, axes = plt.subplots(len(runs), d, figsize=(5.2 * d, 2.5 * len(runs) + 0.5), sharey=True, layout="constrained", squeeze=False)
    for i, (k, run) in enumerate(runs.items()):
        label, color = METHODS[k]
        worst = worst_chain(run, posterior)
        for c in sorted(range(len(run["chains"])), key=lambda c: c == worst):
            x, used, step = run["chains"][c], np.asarray(run["used_hf"][c], bool), np.arange(len(run["chains"][c]))
            end = 0
            if run["training_chains"]:  # one state per surrogate step in training, one per subchain in sampling
                before = run["training_chains"][c]
                end = len(before)
                subchain = rows[k]["subchain"][c]
                x, step = np.concatenate([before, x]), np.concatenate([np.arange(end), end + subchain * np.arange(len(x))])
                used = np.concatenate([np.asarray(run["training_used_hf"][c], bool), used])
            z = (x - mean) / sd
            thin = np.unique(np.linspace(0, len(z) - 1, 4_000).astype(int))
            for j, ax in enumerate(axes[i]):
                ax.plot(step[thin], z[thin, j], color=color if c == worst else "#c4c4c4", lw=0.6, zorder=3 if c == worst else 2)
                ax.plot(step[used], np.full(used.sum(), 0.02 + 0.03 * c), "|", ms=4, mew=0.5, color=INK, transform=ax.get_xaxis_transform(), zorder=5)
                if end and c == worst:
                    ax.axvline(end, color=INK, lw=1, ls=":", zorder=4)
                    ax.annotate("training ends", (end, 0.98), xycoords=ax.get_xaxis_transform(), xytext=(4, 0), textcoords="offset points", va="top", fontsize=8, color=MUTED)
        axes[i, 0].set_title(f"{label}: {outcome(rows[k])}", fontsize=10, loc="left")
        for j, ax in enumerate(axes[i]):
            ax.axhspan(-2, 2, color="#eeeeee", lw=0, zorder=0)
            ax.set_yscale("symlog", linthresh=4, linscale=1.6)
            ax.set_ylim(-3_000, 200)  # room for the HF solves below the chains
            ax.set_yticks([-100, -10, -2, 0, 2, 10, 100], ["-100", "-10", "-2", "0", "2", "10", "100"])
            ax.minorticks_off()
            ax.set_xlim(0)
            if i == 0:
                ax.annotate(problem.param_names[j], (0.99, 1.02), xycoords="axes fraction", ha="right", fontsize=11, color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("Surrogate steps per chain")
    fig.supylabel("Distance from the HF-only posterior mean (posterior sd)", fontsize=10)
    fig.legend(
        handles=[
            Line2D([], [], color=MUTED, lw=2, label="Chain furthest from the HF-only posterior (colour of the method)"),
            Line2D([], [], color="#c4c4c4", lw=2, label="Other four chains"),
            Line2D([], [], color=INK, marker="|", ls="", label="HF solves, one line per chain"),
            Patch(color="#eeeeee", label=r"HF-only posterior, $\pm$2 sd"),
        ],
        loc="outside upper center", ncols=2, fontsize=9,
    )
    save(fig, out)


def surrogate_loglike(k: str, run: dict[str, Any], c: int, problem: Any) -> np.ndarray:
    """Log-likelihood that chain `c` sampled with, at the test points."""
    mean, var = run["test_mean"][c], run["test_var"][c]
    if k == "riccius_loglike":
        return np.asarray(mean)
    total = problem.sigma_obs**2 + var  # the POD-GP adds its variance to the noise
    return -0.5 * np.sum((problem.y_obs - mean) ** 2 / total + np.log(total / problem.sigma_obs**2), axis=1)


def plot_surrogates(runs: dict[str, Any], rows: dict[str, Any], problem: Any, out: Path) -> None:
    """Every column shows the surrogate with the largest log-likelihood error of that method."""
    noise, t = problem.sigma_obs, getattr(problem, "t", None)
    worst = {k: int(np.argmax(rows[k]["loglike_error_sd"])) for k in runs}
    pod = [k for k in runs if k != "riccius_loglike"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained")
    t = np.arange(len(problem.y_obs)) if t is None or len(t) != len(problem.y_obs) else t
    # Top: displacement at one test point, then the error at all of them.
    k = pod[-1]
    run, c = runs[k], worst[k]
    i = int(np.argmax(np.sum((run["test_mean"][c] - run["test_hf"]) ** 2, axis=1)))
    ax = axes[0, 0]
    ax.plot(t, problem.y_obs, ".", ms=3, color="#b0b0b0", label="Data")
    ax.plot(t, run["test_hf"][i], color=INK, lw=2, label="HF model")
    ax.plot(t, run["test_mean"][c][i], color=METHODS[k][1], lw=1.8, ls="--", label="Surrogate")
    ax.set_title(f"{METHODS[k][0]}: output at the test point\nwith the largest error", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="best")
    ax.set(xlabel="t", ylabel="Output")
    limit = 0.0
    for ax, k in zip(axes[0, 1:], pod, strict=False):
        run, c = runs[k], worst[k]
        error, band = (run["test_mean"][c] - run["test_hf"]) / noise, 2 * np.sqrt(np.median(run["test_var"][c], axis=0)) / noise
        ax.plot(t, error.T, color=METHODS[k][1], lw=0.5, alpha=0.35)
        ax.fill_between(t, -band, band, color=INK, alpha=0.18, lw=0, zorder=3)
        real, claimed = np.sqrt(np.mean(error**2)), np.sqrt(np.mean(run["test_var"][c])) / noise
        ax.set_title(f"{METHODS[k][0]}: error at {len(error)} test points\nreal {real:.2g}$\\sigma$, claimed {claimed:.2g}$\\sigma$", fontsize=10, loc="left")
        ax.set(xlabel="t", ylabel=r"(Surrogate $-$ HF) / $\sigma$")
        limit = max(limit, 1.1 * np.abs(error).max(), 1.1 * band.max())
    for ax in axes[0, 1:]:
        ax.set_ylim(-limit, limit)
    axes[0, 1].legend(handles=[Patch(color=INK, alpha=0.18, label=r"$\pm$2 sd claimed by the surrogate")], fontsize=8, loc="upper left")
    # Bottom: the log-likelihood, which all methods can be compared on.
    top = max(loglike(problem, y) for y in runs[pod[0]]["test_hf"])
    for ax, (k, run) in zip(axes[1], runs.items(), strict=False):
        c = worst[k]
        hf = np.array([loglike(problem, y) for y in run["test_hf"]]) - top
        ax.plot([hf.min(), 0], [hf.min(), 0], color=MUTED, lw=1, zorder=1)
        lf = surrogate_loglike(k, run, c, problem) - top
        lf = lf - np.mean(lf - hf)  # a constant does not matter to the chains
        ax.scatter(hf, lf, s=20, color=METHODS[k][1], alpha=0.75, edgecolor="white", linewidth=0.4, zorder=3)
        ax.set_title(f"{METHODS[k][0]}: error {rows[k]['loglike_error_sd'][c]:.2f} (sd)", fontsize=10, loc="left")
        ax.set(xlabel="HF log-likelihood", ylabel="Surrogate log-likelihood\n(without its mean offset)")
    for ax in (*axes[0, 1 + len(pod):], *axes[1, len(runs):]):
        ax.set_visible(False)
    both = [f(a) for a in axes[1, : len(runs)] for f in (lambda a: a.get_ylim()[0], lambda a: a.get_ylim()[1])]
    for ax in axes[1, : len(runs)]:
        ax.set_ylim(min(both), max(both))
    save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=list(CASES), default="toy_problem")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 3], help="Problems to draw.")
    args = parser.parse_args()
    m = load_case(args.case)
    results = {(r["seed"], r["method"]): r for r in load_rows(args.case, "sampling")}
    for seed in args.seeds:
        files = {k: samples_file(args.case, seed, k).with_suffix(".joblib") for k in METHODS}
        missing = [k for k, f in files.items() if not f.exists() or (seed, k) not in results]
        if missing:
            print(f"problem {seed}: no saved run of {', '.join(missing)}")
        runs = {k: joblib.load(f) for k, f in files.items() if k not in missing}
        if not {"ours_separate", "riccius"} & set(runs):
            continue
        rows, problem, posterior = {k: results[seed, k] for k in runs}, m.build_problem(problem_seed=seed), hf_posteriors(args.case)[seed]
        folder = m.RESULTS_DIR / "figures"
        plot_points(runs, rows, problem, posterior, folder / f"run_points_{seed}")
        plot_traces(runs, rows, problem, posterior, folder / f"run_traces_{seed}")
        plot_surrogates(runs, rows, problem, folder / f"run_surrogates_{seed}")


if __name__ == "__main__":
    main()
