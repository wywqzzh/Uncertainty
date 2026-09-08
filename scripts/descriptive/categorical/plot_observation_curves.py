#!/usr/bin/env python
"""Compare fitted categorical observation curves across datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.descriptive.categorical.fit_multiseed import (
    result_objective,
    select_first_basin,
)
from uncertainty.categorical import observation_accuracy
from uncertainty.task import make_geometry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    labels = {
        "Xixi_mask_8_mask-15_width-0.050_dedup": "Xixi mask 15",
        "Xixi_mask_8_mask-18_width-0.050_dedup": "Xixi mask 18",
        "Xixi_mask_8_mask-20_width-0.050_dedup": "Xixi mask 20",
        "Xixi15_dedup": "Xixi no mask",
        "Yaya20_dedup": "Yaya no mask",
    }
    normalized_distance = np.linspace(0.0, 1.0, 301)
    figure, axis = plt.subplots(figsize=(10, 6.5), constrained_layout=True)

    for dataset in dict.fromkeys(args.datasets):
        results = [joblib.load(path) for path in sorted((args.results_dir / dataset).glob("*.joblib"))]
        results = [result for result in results if np.isfinite(result_objective(result))]
        selected = select_first_basin(results)
        scale = float(selected[0]["config"]["task"]["scale"])
        maximum = float(make_geometry(scale).distances.max())
        distance = normalized_distance * maximum
        curves = []
        for result in selected:
            params = result["fit_result"]["params"]
            curves.append(observation_accuracy(
                distance, maximum, float(params["q_near"]),
                float(params["a_far"]), float(params["gamma"]),
            ))
        curves = np.asarray(curves)
        line, = axis.plot(
            normalized_distance, curves.mean(axis=0), linewidth=2.2,
            label=f"{labels.get(dataset, dataset)} (n={len(selected)})",
        )
        lower, upper = np.quantile(curves, (0.025, 0.975), axis=0)
        axis.fill_between(normalized_distance, lower, upper, color=line.get_color(), alpha=0.13)

    axis.axhline(1.0 / 6.0, color="#555555", linestyle=":", linewidth=1.2,
                 label="Uniform perception (1/6)")
    axis.set(
        title=("Categorical observation function across datasets\n"
               "Mean across first-basin fits; shading is the 2.5-97.5% fit-seed range"),
        xlabel="Normalized eccentricity  d / dmax",
        ylabel="Correct-perception probability  q(d)",
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
