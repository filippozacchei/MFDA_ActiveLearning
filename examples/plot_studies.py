"""Figures and table of `training_study.py` and `sampling_study.py`.

    python plot_studies.py --case toy_problem --seed 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from matplotlib.ticker import NullFormatter, ScalarFormatter
from study_common import CASES, hf_posteriors, latin_hypercube, load_case, load_rows

STYLE = {  # fixed order and colours in every figure
    "ours": ("Posterior-guided (ours)", "#257de0", "o"),
    "lhs": ("Latin hypercube over the prior", "#00b894", "^"),
    "active": ("Active learning over the prior", "#f47230", "s"),
}
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK, "legend.frameon": False,
})


def save(fig: Any, out: Path) -> None:
    out.parent.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200)
    print("saved", out.with_suffix(".pdf"))


def plot_decay(rows: list[dict[str, Any]], out: Path) -> None:
    """Surrogate error against training size: median and 10-90% band over the problems."""
    methods = [k for k in STYLE if any(r["method"] == k for r in rows)]
    seeds = sorted(set.intersection(*({r["seed"] for r in rows if r["method"] == k} for k in methods)))
    rows = [r for r in rows if r["seed"] in seeds]  # every method faces the same problems
    n = sorted(set.intersection(*({p["n"] for p in r["curve"]} for r in rows)))
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    for k in methods:
        label, color, marker = STYLE[k]
        errors = np.array([[p["rmse_over_sigma"] for p in r["curve"] if p["n"] in n] for r in rows if r["method"] == k])
        lo, mid, hi = np.quantile(errors, [0.1, 0.5, 0.9], axis=0)
        ax.fill_between(n, lo, hi, color=color, alpha=0.13, lw=0)
        ax.plot(n, mid, color=color, lw=2, marker=marker, ms=5, label=label)
        print(k, {size: (float(f"{a:.2g}"), float(f"{b:.2g}")) for size, a, b in zip(n, mid, hi, strict=True)}, "(median, 90%)")
    limit = rows[0]["limit_over_sigma"]
    ax.axhline(limit, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(r"limit  $\tau/\sqrt{m}$", (n[-1], limit), xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    ax.set(
        xscale="log", yscale="log", xlim=(n[0] * 0.96, n[-1] * 1.05), xlabel="High-fidelity solves used for training",
        ylabel="Surrogate error near the posterior\n(RMSE / noise $\\sigma$)",
    )
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([k for k in (25, 50, 100, 200, 400, 1000) if k <= n[-1]])
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title(f"Median and 10-90% band over {len(seeds)} problems", fontsize=10, loc="left")
    save(fig, out)


def plot_points(points: dict[str, np.ndarray], problem: Any, posterior: Any, out: Path, *, zoom: float = 12.0) -> None:
    """Where each method puts the same number of solves: over the prior, and close to the posterior."""
    (mean, cov), names = posterior, problem.param_names
    prior = np.asarray(problem.prior.rvs(size=20_000, random_state=np.random.default_rng(0)))
    centre, spread, sd = prior.mean(0), prior.std(0), np.sqrt(np.diag(cov))
    w, v = np.linalg.eigh(cov[:2, :2])
    fig, axes = plt.subplots(
        2, len(points), figsize=(3.5 * len(points), 6.8), sharex="row", sharey="row", layout="constrained", squeeze=False
    )
    for j, (k, x) in enumerate(points.items()):
        label, color, _ = STYLE[k]
        near = int(np.sum(np.all(np.abs(x - mean) <= zoom * sd, axis=1)))
        for ax, title in zip(axes[:, j], (f"{label}\n{len(x)} solves", f"Close to the posterior: {near} solves"), strict=True):
            ax.scatter(*x[:, :2].T, s=16, color=color, alpha=0.65, edgecolor="white", linewidth=0.4, zorder=3)
            ax.add_patch(Ellipse(
                mean[:2], *(4 * np.sqrt(w)), angle=np.degrees(np.arctan2(v[1, 0], v[0, 0])), fill=False, color=INK, lw=1.2, zorder=4,
            ))
            ax.set_title(title, fontsize=10, loc="left")
        axes[1, j].set_xlabel(names[0])
    axes[0, 0].set(xlim=(centre[0] - 4 * spread[0], centre[0] + 4 * spread[0]), ylim=(centre[1] - 4 * spread[1], centre[1] + 4 * spread[1]))
    axes[1, 0].set(xlim=(mean[0] - zoom * sd[0], mean[0] + zoom * sd[0]), ylim=(mean[1] - zoom * sd[1], mean[1] + zoom * sd[1]))
    for ax in axes[:, 0]:
        ax.set_ylabel(names[1])
    save(fig, out)


def print_table(rows: list[dict[str, Any]]) -> None:
    """Medians over the problems; the totals of runs that did not converge are what they had spent."""
    print(f"{'method':<15}{'converged':>11}{'training':>10}{'sampling':>10}{'total':>8}{'accepted':>10}{'W2 to HF-only':>15}")
    for k in sorted({r["method"] for r in rows}, key=lambda k: (k != "ours", k.startswith("lhs"), int(k[4:]) if k.startswith("lhs") else len(k))):
        q = [r for r in rows if r["method"] == k]
        med = {c: np.median([r[c] for r in q]) for c in ("hf_training", "hf_sampling", "hf_total")}
        print(
            f"{k:<15}{sum(r['converged'] for r in q):>5} of {len(q):<3}{med['hf_training']:>9.0f}{med['hf_sampling']:>10.0f}"
            f"{med['hf_total']:>8.0f}{np.median([np.mean(r['acceptance']) for r in q]):>10.1%}"
            f"{np.median([r['w2_to_hf_only'] for r in q]):>15.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=list(CASES), default="toy_problem")
    parser.add_argument("--seed", type=int, default=5, help="Problem shown in the figure of the training points.")
    parser.add_argument("--n-points", type=int, default=300, help="Solves per method in that figure.")
    args = parser.parse_args()
    m = load_case(args.case)
    if curves := load_rows(args.case, "training"):
        plot_decay(curves, m.RESULTS_DIR / "figures" / "training_decay")
    chosen = {r["method"]: np.array(r["X"])[: args.n_points] for r in load_rows(args.case, "training_points") if r["seed"] == args.seed}
    if chosen:
        problem = m.build_problem(problem_seed=args.seed)
        size = min(len(x) for x in chosen.values())
        chosen["lhs"] = latin_hypercube(problem.prior, size, np.random.default_rng([args.seed, size, 0]))
        plot_points(
            {k: chosen[k][:size] for k in STYLE if k in chosen}, problem, hf_posteriors(args.case)[args.seed],
            m.RESULTS_DIR / "figures" / "training_points",
        )
    if hf := load_rows(args.case, "reference"):
        print(f"HF-only: {sum(r['converged'] for r in hf)} of {len(hf)} converged, median {np.median([r['hf_total'] for r in hf]):.0f} solves")
    if sampled := load_rows(args.case, "sampling"):
        print_table(sampled)


if __name__ == "__main__":
    main()
