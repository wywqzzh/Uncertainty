#!/usr/bin/env python
"""Plot per-dataset fixation count distributions with fitted long-tail families."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS


DATASETS = (
    "Xixi15_dedup",
    "Xixi_mask_bhv-c1_dedup",
    "Xixi_mask_bhv-c0.25_dedup",
    "Xixi_mask_bhv-c0.125_dedup",
    "Xixi_mask_bhv-c0.0625_dedup",
    "Yaya20_dedup",
    "Yaya_mask_bhv-c1_dedup",
    "Yaya_mask_bhv-c0.25_dedup",
    "Yaya_mask_bhv-c0.125_dedup",
    "Yaya_mask_bhv-c0.0625_dedup",
)

TITLES = (
    "Xixi", "Xixi c=1", "Xixi c=0.25", "Xixi c=0.125", "Xixi c=0.0625",
    "Yaya", "Yaya c=1", "Yaya c=0.25", "Yaya c=0.125", "Yaya c=0.0625",
)

COLORS = {
    "real": "#222222",
    "gamma": "#1f77b4",
    "lognormal": "#d55e00",
    "inverse_gaussian": "#009e73",
    "weibull": "#7b3294",
}


def fixation_counts(dataset: str) -> np.ndarray:
    frame = joblib.load(DATASET_PATHS[dataset])
    frame = frame.loc[frame.choice_valid]
    return frame.fixation_seq.map(len).to_numpy(dtype=int)


def bin_probabilities(distribution, params: tuple, counts: np.ndarray) -> np.ndarray:
    # Fit distributions to y = count + 1, then integrate each count bin over y.
    y_left = np.maximum(counts + 0.5, 0.0)
    y_right = counts + 1.5
    probabilities = distribution.cdf(y_right, *params) - distribution.cdf(y_left, *params)
    return probabilities / probabilities.sum()


def fitted_curves(counts: np.ndarray, support: np.ndarray) -> dict[str, np.ndarray]:
    y = counts.astype(float) + 1.0
    gamma_params = stats.gamma.fit(y, floc=0)
    lognormal_params = stats.lognorm.fit(y, floc=0)
    inverse_gaussian_params = stats.invgauss.fit(y, floc=0)
    weibull_params = stats.weibull_min.fit(y, floc=0)
    return {
        "gamma": bin_probabilities(stats.gamma, gamma_params, support),
        "lognormal": bin_probabilities(stats.lognorm, lognormal_params, support),
        "inverse_gaussian": bin_probabilities(stats.invgauss, inverse_gaussian_params, support),
        "weibull": bin_probabilities(stats.weibull_min, weibull_params, support),
    }


def empirical_distribution(counts: np.ndarray, support: np.ndarray) -> np.ndarray:
    observed = np.bincount(counts, minlength=int(support.max()) + 1).astype(float)
    return observed[support] / observed.sum()


def plot(output: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharey=False)
    for axis, dataset, title in zip(axes.ravel(), DATASETS, TITLES):
        counts = fixation_counts(dataset)
        support = np.arange(0, int(counts.max()) + 1)
        empirical = empirical_distribution(counts, support)
        curves = fitted_curves(counts, support)

        axis.bar(support, empirical, color=COLORS["real"], alpha=0.28, width=0.85, label="Real")
        axis.plot(support, empirical, "o", color=COLORS["real"], markersize=3)
        axis.plot(support, curves["gamma"], color=COLORS["gamma"], linewidth=1.8, label="Gamma")
        axis.plot(support, curves["lognormal"], color=COLORS["lognormal"], linewidth=1.8, label="Lognormal")
        axis.plot(support, curves["inverse_gaussian"], color=COLORS["inverse_gaussian"], linewidth=1.8, label="Inverse Gaussian")
        axis.plot(support, curves["weibull"], color=COLORS["weibull"], linewidth=1.8, label="Weibull")

        axis.set_title(title)
        axis.set_xlabel("Fixation count")
        axis.set_ylabel("Probability")
        axis.grid(axis="y", alpha=0.22)
        axis.set_xlim(-0.5, max(6, support.max()) + 0.5)
        axis.text(0.98, 0.96, f"n={len(counts)}\nmean={counts.mean():.2f}",
                  transform=axis.transAxes, ha="right", va="top", fontsize=8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Fixation count distributions with fitted long-tail families", y=1.08, fontsize=15)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision_linear" / "mechanism_comparison" / "fixation_count_shape" / "fixation_count_long_tail_fits.png")
    args = parser.parse_args(argv)
    plot(args.output)
    print(args.output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
