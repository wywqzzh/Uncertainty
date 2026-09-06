#!/usr/bin/env python
"""Plot gamma sensitivity on the actual task distances, with fixed endpoints."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uncertainty.task import make_geometry
from uncertainty.categorical import information_weight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-far", type=float, default=0.44920507888245725,
                        help="Fixed endpoint for the retained gamma sensitivity illustration (not the regularized fit).")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=ROOT / "exploration" / "categorical_gamma_profile" / "figs"
                        / "categorical_gamma_distance_functions.png")
    args = parser.parse_args()
    if not 0 <= args.a_far <= 1 or args.scale <= 0:
        parser.error("a-far must be in [0, 1] and scale must be positive")

    geometry = make_geometry(args.scale)
    raw_distances = geometry.distances.ravel()
    _, indices = np.unique(np.round(raw_distances, 12), return_index=True)
    distances = raw_distances[indices].copy()
    dmax = float(geometry.distances.max())
    distances[-1] = dmax
    dmin = float(geometry.distances[geometry.distances > 0].min())

    def weight(d, gamma):
        d = np.asarray(d)
        return np.array([information_weight(float(x), dmax, args.a_far, gamma)
                         for x in d.ravel()]).reshape(d.shape)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), layout="constrained")
    fig.suptitle("Categorical observation: distance-function sensitivity to gamma\n"
                 f"Fixed a_far={args.a_far:.4f}; task scale={args.scale:g}; "
                 f"{len(distances)} distinct pairwise distances including zero", fontsize=14)
    colors = ["#153E54", "#30708E", "#619EB5", "#926445", "#C38B5A"]
    styles = ["-", "--", "-.", ":", "-"]
    for ax, gammas, xmax, title in [
        (axes[0], [0.05, 0.2, 1, 3, 5], dmax, "A. Small gamma: full task range"),
        (axes[1], [10, 20, 40, 70, 100], 1.5 * args.scale,
         "B. Large gamma: near-distance zoom"),
    ]:
        grid = np.unique(np.r_[np.linspace(0, xmax, 1500), distances[distances <= xmax]])
        ax.axvspan(0, dmin, color="#EFEFEF", zorder=0)
        ax.axvline(dmin, color="#666666", lw=1)
        ax.axhline(args.a_far, color="#666666", lw=1, ls="--")
        for gamma, color, style in zip(gammas, colors, styles):
            ax.plot(grid, weight(grid, gamma), color=color, ls=style, lw=1.8,
                    label=f"gamma={gamma:g}")
            present = distances[distances <= xmax]
            ax.scatter(present, weight(present, gamma), color=color, s=14, zorder=3)
        ax.set(title=title, xlabel="Distance d (task units)", ylabel="Information weight a(d)",
               xlim=(0, xmax), ylim=(0, 1.03))
        ax.legend(loc="lower left", ncol=2, fontsize=10)
        ax.text(0.98, 0.97, f"First nonzero distance = {dmin:.3f}",
                ha="right", va="top", transform=ax.transAxes, fontsize=10)

    gamma_grid = np.linspace(0.05, 100, 1000)
    residual = (1 - dmin / dmax) ** gamma_grid
    ax = axes[2]
    ax.plot(gamma_grid, residual, color="#153E54", lw=2)
    for epsilon, color, label_y in [(0.05, "#926445", 0.26), (0.01, "#30708E", 0.12)]:
        cutoff = np.log(epsilon) / np.log1p(-dmin / dmax)
        ax.axvline(cutoff, color=color, ls="--", lw=1.2)
        ax.scatter([cutoff], [epsilon], color=color, s=25)
        ax.text(cutoff + 1, label_y, f"{epsilon:.0%} at gamma={cutoff:.1f}",
                color=color, fontsize=10)
        print(f"Residual below {epsilon:.0%} of endpoint span at gamma >= {cutoff:.6f}")
    ax.set(title="C. Maximum nonzero-distance residual", xlabel="Gamma",
           ylabel=r"max$_{d>0}$ [a(d)-a_far] / (1-a_far)", xlim=(0, 100), ylim=(0, 1.03))
    ax.text(0.98, 0.96, "Geometric sensitivity only\nNot a statistical cutoff",
            transform=ax.transAxes, ha="right", va="top", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.supxlabel("Dots in A/B: actual task distances. Shaded interval contains no nonzero task distance.",
                  fontsize=11)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)

    for low, high in [(5, 10), (10, 20), (20, 40), (40, 70), (70, 100), (40, 100)]:
        difference = np.abs(weight(distances, low) - weight(distances, high))
        print(f"gamma {low:3d} vs {high:3d}: max task-distance |delta a|={difference.max():.8f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
