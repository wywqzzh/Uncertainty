#!/usr/bin/env python
"""Fit final-path softmax models from terminal belief path features."""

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
from scipy.optimize import minimize

from scripts.descriptive.categorical import plot_diagnostics as diagnostics
from scripts.descriptive.categorical.fit_multiseed import dataset_path
from uncertainty.categorical import parse_model_config, run_model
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


def legal_path_indices(paths: np.ndarray, geometry) -> np.ndarray:
    matches = np.all(paths[:, None, :] == geometry.paths[None, :, :], axis=2)
    if not np.all(matches.any(axis=1)):
        raise ValueError("Every final path must match one legal task path.")
    return np.argmax(matches, axis=1)


def terminal_path_features(run, data, geometry, value_levels: np.ndarray) -> np.ndarray:
    features = np.empty((data.trial_count, geometry.path_count, 2), dtype=np.float64)
    log_classes = np.log(len(value_levels))
    for trial in range(data.trial_count):
        belief = run.belief_trajectory[trial, data.lengths[trial] + 1]
        node_mean = belief @ value_levels
        node_entropy = np.zeros(belief.shape[0], dtype=np.float64)
        positive = belief > 0
        node_entropy = -np.sum(np.where(positive, belief * np.log(np.where(positive, belief, 1.0)), 0.0),
                               axis=1) / log_classes
        for path_index, path in enumerate(geometry.paths):
            nodes = path - 1
            features[trial, path_index, 0] = node_mean[nodes].sum() / value_levels[-1] / len(path)
            features[trial, path_index, 1] = node_entropy[nodes].mean()
    return features


def softmax(logits: np.ndarray) -> np.ndarray:
    centered = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(centered)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_conditional_softmax(features: np.ndarray, target: np.ndarray) -> dict:
    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        logits = features @ beta
        probabilities = softmax(logits)
        nll = -np.log(np.maximum(probabilities[np.arange(len(target)), target], 1e-300)).sum()
        expected = np.einsum("np,npf->nf", probabilities, features)
        gradient = (expected - features[np.arange(len(target)), target]).sum(axis=0)
        return float(nll), gradient

    result = minimize(
        lambda beta: objective(beta)[0],
        x0=np.zeros(features.shape[2], dtype=np.float64),
        jac=lambda beta: objective(beta)[1],
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
    )
    probabilities = softmax(features @ result.x)
    top1 = np.argmax(probabilities, axis=1)
    top2 = np.argsort(-probabilities, axis=1, kind="stable")[:, :2]
    return {
        "beta": result.x,
        "nll": float(result.fun),
        "top1": float(np.mean(top1 == target)),
        "top2": float(np.any(top2 == target[:, None], axis=1).mean()),
        "mean_target_probability": float(probabilities[np.arange(len(target)), target].mean()),
        "success": bool(result.success),
    }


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
    features = terminal_path_features(run, data, geometry, model.value_levels)
    chosen = legal_path_indices(chosen_paths, geometry)
    optimal = legal_path_indices(optimal_paths, geometry)
    return {
        "dataset": dataset,
        "seed": best["fit_seed"],
        "selected": len(selected),
        "total": len(results),
        "trials": data.trial_count,
        "chosen": fit_conditional_softmax(features, chosen),
        "optimal": fit_conditional_softmax(features, optimal),
    }


def write_table(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        stream.write(
            "dataset\tseed\tselected_fits\ttotal_fits\ttrials\ttarget"
            "\ttop1\ttop2\tmean_target_probability\tnll\tbeta_mean\tbeta_entropy\tsuccess\n"
        )
        for row in rows:
            for target in ("chosen", "optimal"):
                fit = row[target]
                stream.write(
                    f"{row['dataset']}\t{row['seed']}\t{row['selected']}\t{row['total']}"
                    f"\t{row['trials']}\t{target}\t{fit['top1']:.8f}\t{fit['top2']:.8f}"
                    f"\t{fit['mean_target_probability']:.8f}\t{fit['nll']:.8f}"
                    f"\t{fit['beta'][0]:.8f}\t{fit['beta'][1]:.8f}\t{fit['success']}\n"
                )


def plot(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    labels = [
        row["dataset"].replace("_dedup", "")
        .replace("Xixi_mask_bhv-", "Xixi ")
        .replace("Yaya_mask_bhv-", "Yaya ")
        .replace("Xixi_mask_8_mask-", "Xixi8 ")
        .replace("_width-0.050", " w0.05")
        for row in rows
    ]
    x = np.arange(len(rows))
    width = 0.22
    figure, axes = plt.subplots(2, 2, figsize=(17, 11), layout="constrained")
    figure.suptitle("Final path softmax from terminal belief features", fontsize=15)

    chosen_top1 = np.array([row["chosen"]["top1"] for row in rows])
    chosen_top2 = np.array([row["chosen"]["top2"] for row in rows])
    optimal_top1 = np.array([row["optimal"]["top1"] for row in rows])
    optimal_top2 = np.array([row["optimal"]["top2"] for row in rows])
    axes[0, 0].bar(x - 1.5 * width, chosen_top1, width, label="Chosen Top-1", color="#287b9b")
    axes[0, 0].bar(x - 0.5 * width, chosen_top2, width, label="Chosen Top-2", color="#74a9cf")
    axes[0, 0].bar(x + 0.5 * width, optimal_top1, width, label="Optimal Top-1", color="#c05843")
    axes[0, 0].bar(x + 1.5 * width, optimal_top2, width, label="Optimal Top-2", color="#f1a340")
    axes[0, 0].set(ylabel="Accuracy", ylim=(0, 1), title="Softmax accuracy")
    axes[0, 0].set_xticks(x, labels, rotation=45, ha="right")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(frameon=False, ncols=2)

    axes[0, 1].bar(x - width / 2, [row["chosen"]["mean_target_probability"] for row in rows],
                   width, label="Chosen target", color="#287b9b")
    axes[0, 1].bar(x + width / 2, [row["optimal"]["mean_target_probability"] for row in rows],
                   width, label="Optimal target", color="#c05843")
    axes[0, 1].set(ylabel="Mean probability", ylim=(0, 1), title="Probability assigned to target path")
    axes[0, 1].set_xticks(x, labels, rotation=45, ha="right")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 1].legend(frameon=False)

    for axis, target, title, color in (
        (axes[1, 0], "chosen", "Coefficients fitted to chosen path", "#287b9b"),
        (axes[1, 1], "optimal", "Coefficients fitted to optimal path", "#c05843"),
    ):
        beta = np.asarray([row[target]["beta"] for row in rows])
        offset = 0.18
        axis.bar(x - offset, beta[:, 0], 0.36, label="path mean", color=color, alpha=0.75)
        axis.bar(x + offset, beta[:, 1], 0.36, label="path entropy", color="#555555", alpha=0.75)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set(title=title, ylabel="Coefficient", xticks=x)
        axis.set_xticklabels(labels, rotation=45, ha="right")
        axis.legend(frameon=False)

    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    figure.supxlabel(
        "Features per path: sum expected value / 18 and mean normalized node entropy; "
        "each dataset uses the best total-objective seed."
    )
    figure.savefig(output / "final_path_feature_softmax.png", dpi=170, facecolor="white")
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
    write_table(rows, args.output_dir / "final_path_feature_softmax.tsv")
    for row in rows:
        print(
            f"{row['dataset']}: chosen top1={row['chosen']['top1']:.4%}, "
            f"top2={row['chosen']['top2']:.4%}; optimal top1={row['optimal']['top1']:.4%}, "
            f"top2={row['optimal']['top2']:.4%}; "
            f"chosen beta=({row['chosen']['beta'][0]:.3g}, {row['chosen']['beta'][1]:.3g})",
            flush=True,
        )
    print(f"saved {args.output_dir / 'final_path_feature_softmax.png'}", flush=True)
    print(f"saved {args.output_dir / 'final_path_feature_softmax.tsv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
