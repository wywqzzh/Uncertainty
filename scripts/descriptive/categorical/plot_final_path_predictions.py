#!/usr/bin/env python
"""Predict final chosen/optimal path from terminal categorical belief."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
for root in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts.descriptive.categorical import plot_diagnostics as diagnostics
from scripts.descriptive.categorical.fit_multiseed import dataset_path
from uncertainty.categorical import node_path_joint_probabilities, parse_model_config, run_model
from uncertainty.task import make_geometry


DEFAULT_DATASETS = (
    "Xixi_mask_8_mask-20_width-0.050_dedup",
    "Xixi_mask_bhv-c0.0625_dedup",
    "Xixi_mask_bhv-c0.125_dedup",
    "Xixi_mask_bhv-c0.25_dedup",
    "Xixi_mask_bhv-c1_dedup",
    "Yaya_mask_bhv-c0.0625_dedup",
    "Yaya_mask_bhv-c0.125_dedup",
    "Yaya_mask_bhv-c0.25_dedup",
    "Yaya_mask_bhv-c1_dedup",
)


def path_indices(paths: np.ndarray, geometry) -> np.ndarray:
    matches = np.all(paths[:, None, :] == geometry.paths[None, :, :], axis=2)
    if not np.all(matches.any(axis=1)):
        raise ValueError("Every path must match one legal task path.")
    return np.argmax(matches, axis=1)


def path_probabilities(belief: np.ndarray, paths: np.ndarray) -> np.ndarray:
    joint = node_path_joint_probabilities(belief, paths)
    probabilities = joint[0].sum(axis=0)
    total = probabilities.sum()
    return probabilities / total if total > 0 else probabilities


def evaluate_dataset(dataset: str, results_dir: Path, data_dir: Path) -> dict:
    results = diagnostics._load_results(results_dir / dataset)
    selected = diagnostics._select_first_basin(results)
    best = selected[0]
    geometry = make_geometry(float(best["config"]["task"]["scale"]))
    model = parse_model_config(best["config"]["model"])
    data_path = dataset_path(data_dir, dataset)
    data = diagnostics.load_data(data_path, geometry, model)
    chosen_paths, optimal_paths = diagnostics._load_trial_paths(data_path, data.trial_ids)
    run = run_model(data, geometry, model, diagnostics._params(best))

    chosen = path_indices(chosen_paths, geometry)
    optimal = path_indices(optimal_paths, geometry)
    predicted = np.empty(data.trial_count, dtype=np.int64)
    probabilities = np.empty((data.trial_count, 8), dtype=np.float64)
    for trial in range(data.trial_count):
        terminal = run.belief_trajectory[trial, data.lengths[trial] + 1]
        probabilities[trial] = path_probabilities(terminal, geometry.paths)
        predicted[trial] = int(np.argmax(probabilities[trial]))

    chosen_confusion = confusion(chosen, predicted)
    optimal_confusion = confusion(optimal, predicted)
    return {
        "dataset": dataset,
        "seed": best["fit_seed"],
        "selected": len(selected),
        "total": len(results),
        "trials": data.trial_count,
        "predictions": int(data.lengths.sum()),
        "chosen_accuracy": float(np.mean(predicted == chosen)),
        "optimal_accuracy": float(np.mean(predicted == optimal)),
        "mean_max_path_probability": float(probabilities.max(axis=1).mean()),
        "chosen_confusion": chosen_confusion,
        "optimal_confusion": optimal_confusion,
    }


def confusion(target: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    matrix = np.zeros((8, 8), dtype=np.float64)
    np.add.at(matrix, (target, predicted), 1.0)
    denominator = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, denominator, out=np.full_like(matrix, np.nan), where=denominator > 0)


def write_table(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        stream.write(
            "dataset\tseed\tselected_fits\ttotal_fits\ttrials\tfixation_predictions"
            "\tchosen_path_accuracy\toptimal_path_accuracy\tmean_max_path_probability\n"
        )
        for row in rows:
            stream.write(
                f"{row['dataset']}\t{row['seed']}\t{row['selected']}\t{row['total']}"
                f"\t{row['trials']}\t{row['predictions']}"
                f"\t{row['chosen_accuracy']:.8f}\t{row['optimal_accuracy']:.8f}"
                f"\t{row['mean_max_path_probability']:.8f}\n"
            )


def plot(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    labels = [row["dataset"].replace("_dedup", "").replace("Xixi_mask_bhv-", "Xixi ")
              .replace("Yaya_mask_bhv-", "Yaya ").replace("Xixi_mask_8_mask-", "Xixi8 ")
              .replace("_width-0.050", " w0.05")
              for row in rows]
    x = np.arange(len(rows))
    width = 0.36
    figure, axes = plt.subplots(2, 2, figsize=(17, 11), layout="constrained")
    figure.suptitle("Final path prediction from terminal belief", fontsize=15)

    chosen = np.array([row["chosen_accuracy"] for row in rows])
    optimal = np.array([row["optimal_accuracy"] for row in rows])
    axes[0, 0].bar(x - width / 2, chosen, width, label="Chosen path", color="#287b9b")
    axes[0, 0].bar(x + width / 2, optimal, width, label="Optimal path", color="#c05843")
    axes[0, 0].set(ylabel="Accuracy", ylim=(0, 1), title="Argmax path accuracy")
    axes[0, 0].set_xticks(x, labels, rotation=45, ha="right")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(frameon=False)
    for index, (a, b) in enumerate(zip(chosen, optimal)):
        axes[0, 0].text(index - width / 2, a + 0.015, f"{a:.1%}", ha="center", fontsize=8)
        axes[0, 0].text(index + width / 2, b + 0.015, f"{b:.1%}", ha="center", fontsize=8)

    maxp = np.array([row["mean_max_path_probability"] for row in rows])
    axes[0, 1].bar(x, maxp, color="#458651")
    axes[0, 1].set(ylabel="Mean probability", ylim=(0, 1), title="Mean confidence in predicted path")
    axes[0, 1].set_xticks(x, labels, rotation=45, ha="right")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))

    chosen_mean = np.nanmean([row["chosen_confusion"] for row in rows], axis=0)
    optimal_mean = np.nanmean([row["optimal_confusion"] for row in rows], axis=0)
    for axis, matrix, title in (
        (axes[1, 0], chosen_mean, "Chosen path confusion, averaged datasets"),
        (axes[1, 1], optimal_mean, "Optimal path confusion, averaged datasets"),
    ):
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        axis.set(title=title, xlabel="Predicted path", ylabel="Target path")
        axis.set_xticks(range(8), range(1, 9))
        axis.set_yticks(range(8), range(1, 9))
        for row in range(8):
            for column in range(8):
                value = matrix[row, column]
                if np.isfinite(value) and value >= 0.05:
                    axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                              fontsize=8, color="white" if value > 0.55 else "black")
    figure.colorbar(image, ax=axes[1].tolist(), shrink=0.78, label="Row probability")
    figure.supxlabel("Each dataset uses the best total-objective seed; final belief is after the last fixation.")
    figure.savefig(output / "final_path_prediction.png", dpi=170, facecolor="white")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--results-dir", type=Path,
                        default=PROJECT_ROOT / "exploration" / "categorical_static_raw_eye" / "data")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed_eye")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "exploration" / "categorical_static_raw_eye" / "figs" / "comparison" / "final_path")
    args = parser.parse_args(argv)
    rows = [evaluate_dataset(dataset, args.results_dir, args.data_dir)
            for dataset in dict.fromkeys(args.datasets)]
    plot(rows, args.output_dir)
    write_table(rows, args.output_dir / "final_path_prediction.tsv")
    for row in rows:
        print(f"{row['dataset']}: chosen={row['chosen_accuracy']:.4%}, "
              f"optimal={row['optimal_accuracy']:.4%}, "
              f"mean max path prob={row['mean_max_path_probability']:.4%}, "
              f"seed={row['seed']}", flush=True)
    print(f"saved {args.output_dir / 'final_path_prediction.png'}", flush=True)
    print(f"saved {args.output_dir / 'final_path_prediction.tsv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
