#!/usr/bin/env python
"""Compare fitted categorical observation-accuracy functions across datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.descriptive.categorical.plot_diagnostics import (
    DEFAULT_FIGURES,
    DEFAULT_RESULTS,
    _load_results,
    _params,
    _select_first_basin,
)
from uncertainty.categorical import observation_accuracy
from uncertainty.task import make_geometry


DEFAULT_DATASETS = (
    "Xixi_mask_8_mask-15",
    "Xixi_mask_8_mask-18",
    "Xixi_mask_8_mask-20",
    "Yaya20",
    "Xixi15",
)


def q_curves(results: list[dict], distances: np.ndarray, maximum: float) -> np.ndarray:
    """Evaluate q(d) for each fitted parameter set."""
    return np.asarray([
        observation_accuracy(distances, maximum, params.q_near, params.a_far, params.gamma)
        for params in map(_params, results)
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FIGURES / "q_functions_across_datasets.png",
    )
    args = parser.parse_args(argv)
    datasets = list(dict.fromkeys(args.datasets))

    figure, axis = plt.subplots(figsize=(11, 7), layout="constrained")
    figure.suptitle("Fitted categorical observation functions", fontsize=15)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = plt.get_cmap("tab10").colors

    for index, dataset in enumerate(datasets):
        results = _load_results(args.results_dir / dataset)
        selected = _select_first_basin(results)
        scale = float(selected[0]["config"]["task"]["scale"])
        geometry = make_geometry(scale)
        maximum = float(geometry.distances.max())
        distances = np.linspace(0.0, maximum, 301)
        curves = q_curves(selected, distances, maximum)
        mean = curves.mean(axis=0)
        standard_deviation = curves.std(axis=0)

        color = colors[index % len(colors)]
        if len(selected) > 1:
            axis.fill_between(
                distances,
                mean - standard_deviation,
                mean + standard_deviation,
                color=color,
                alpha=0.12,
            )
        axis.plot(
            distances,
            mean,
            color=color,
            linewidth=2.2,
            label=f"{dataset} ({len(selected)}/{len(results)} fits)",
        )

        task_distances = np.unique(np.round(geometry.distances, 12))
        task_q = q_curves(selected, task_distances, maximum).mean(axis=0)
        axis.scatter(task_distances, task_q, color=color, s=12, alpha=0.75, zorder=3)
        print(
            f"{dataset}: selected={len(selected)}/{len(results)}, "
            f"q(0)={mean[0]:.4f}, q(dmax)={mean[-1]:.4f}",
            flush=True,
        )

    axis.axhline(1.0 / 6.0, color="#777777", linestyle=":", linewidth=1.2,
                 label="Uniform observation: 1/6")
    axis.set(
        xlabel="Distance d",
        ylabel="Correct-observation probability q(d)",
        xlim=(0.0, maximum),
        ylim=(0.0, 1.0),
    )
    axis.grid(alpha=0.18)
    axis.legend(fontsize=9, loc="best")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180, facecolor="white")
    plt.close(figure)
    print(f"saved {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
