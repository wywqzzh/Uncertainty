#!/usr/bin/env python
"""Compare the selected exploration model with free versus fixed gamma_obs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import plot_exploration_multiseed_analysis as multiseed  # noqa: E402


DATASETS = multiseed.DEFAULT_DATASETS
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
FREE_COLOR = "#C58A1A"
FIXED_COLOR = "#315E7D"
INK = "#263238"
GRID = "#D9DEE2"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def _load_ranked(
    root: Path,
    datasets: tuple[str, ...],
    expected_count: int,
    workers: int,
) -> dict[str, list[multiseed.FitScore]]:
    paths = multiseed.discover_result_paths(root, datasets, expected_count)
    return multiseed.load_all_rank_scores(paths, workers)


def _select_paths(
    ranked: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
) -> tuple[dict[str, int], dict[str, list[Path]]]:
    counts = multiseed.resolve_top_count_mapping("auto", ranked, datasets)
    paths = {
        dataset: [
            score.path
            for score in multiseed.select_top_scores(ranked[dataset], counts[dataset])
        ]
        for dataset in datasets
    }
    return counts, paths


def _validate_pair(
    free: dict[str, list[multiseed.FitScore]],
    fixed: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    for dataset in datasets:
        free_by_seed = {score.fit_seed: score for score in free[dataset]}
        fixed_by_seed = {score.fit_seed: score for score in fixed[dataset]}
        if free_by_seed.keys() != fixed_by_seed.keys():
            raise ValueError(f"Free and fixed gamma fits use different seeds for {dataset}.")
        free_spec = dict(free[dataset][0].model_spec or {})
        fixed_spec = dict(fixed[dataset][0].model_spec or {})
        if free_spec.pop("fixed_gamma_obs", None) is not None:
            raise ValueError(f"Free-gamma results unexpectedly fix gamma for {dataset}.")
        fixed_gamma = fixed_spec.pop("fixed_gamma_obs", None)
        if fixed_gamma != 1.0 or free_spec != fixed_spec:
            raise ValueError(f"Compared model specifications differ beyond gamma for {dataset}.")
        free_keys = tuple(free[dataset][0].optimizer_param_keys or ())
        fixed_keys = tuple(fixed[dataset][0].optimizer_param_keys or ())
        if "gamma_obs" not in free_keys or "gamma_obs" in fixed_keys:
            raise ValueError(f"Invalid gamma optimizer keys for {dataset}.")
        if tuple(key for key in free_keys if key != "gamma_obs") != fixed_keys:
            raise ValueError(f"Optimizer keys differ beyond gamma for {dataset}.")


def _best(scores: list[multiseed.FitScore]) -> multiseed.FitScore:
    return multiseed.select_top_scores(scores, 1)[0]


def _overall_accuracy(scores: list[multiseed.FitScore]) -> tuple[float, float]:
    values = np.asarray([score.overall_accuracy for score in scores], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Selected scores must contain finite accuracy.")
    return float(np.mean(values)), float(np.std(values))


def plot_overview(
    free_ranked: dict[str, list[multiseed.FitScore]],
    fixed_ranked: dict[str, list[multiseed.FitScore]],
    free_selected: dict[str, list[multiseed.FitScore]],
    fixed_selected: dict[str, list[multiseed.FitScore]],
    free_counts: dict[str, int],
    fixed_counts: dict[str, int],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    x = np.arange(len(datasets), dtype=np.float64)
    width = 0.34
    labels = [DATASET_LABELS.get(dataset, dataset) for dataset in datasets]
    best_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_std = np.empty(len(datasets), dtype=np.float64)
    delta_bic = np.empty(len(datasets), dtype=np.float64)
    free_acc = np.empty(len(datasets), dtype=np.float64)
    fixed_acc = np.empty(len(datasets), dtype=np.float64)
    free_acc_std = np.empty(len(datasets), dtype=np.float64)
    fixed_acc_std = np.empty(len(datasets), dtype=np.float64)

    for index, dataset in enumerate(datasets):
        free_best = _best(free_ranked[dataset])
        fixed_best = _best(fixed_ranked[dataset])
        n_predictions = int(free_best.n_predictions or 0)
        if n_predictions < 1 or fixed_best.n_predictions != n_predictions:
            raise ValueError(f"Prediction counts differ for {dataset}.")
        delta_nll = -fixed_best.log_likelihood + free_best.log_likelihood
        best_delta_milli[index] = delta_nll / n_predictions * 1000.0
        free_by_seed = {score.fit_seed: score for score in free_ranked[dataset]}
        fixed_by_seed = {score.fit_seed: score for score in fixed_ranked[dataset]}
        paired = np.asarray(
            [
                -fixed_by_seed[seed].log_likelihood + free_by_seed[seed].log_likelihood
                for seed in free_by_seed
            ],
            dtype=np.float64,
        )
        paired_delta_milli[index] = np.mean(paired) / n_predictions * 1000.0
        paired_delta_std[index] = np.std(paired) / n_predictions * 1000.0
        free_k = len(free_best.optimizer_param_keys or ())
        fixed_k = len(fixed_best.optimizer_param_keys or ())
        delta_bic[index] = 2.0 * delta_nll + (fixed_k - free_k) * np.log(n_predictions)
        free_acc[index], free_acc_std[index] = _overall_accuracy(free_selected[dataset])
        fixed_acc[index], fixed_acc_std[index] = _overall_accuracy(fixed_selected[dataset])
        print(
            f"{dataset}: selected free={free_counts[dataset]} fixed={fixed_counts[dataset]} "
            f"best_delta_nll={delta_nll:.6f} delta_bic={delta_bic[index]:.6f} "
            f"accuracy_free={free_acc[index]:.6f}+/-{free_acc_std[index]:.6f} "
            f"accuracy_fixed={fixed_acc[index]:.6f}+/-{fixed_acc_std[index]:.6f}",
            flush=True,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    axes[0, 0].bar(x - width / 2, best_delta_milli, width, color=FIXED_COLOR, label="Best seed")
    axes[0, 0].bar(
        x + width / 2,
        paired_delta_milli,
        width,
        yerr=paired_delta_std,
        color="#7397B2",
        capsize=3,
        label="Paired seeds mean +/- SD",
    )
    axes[0, 0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 0].set_ylabel("Fixed - free NLL (millinats/prediction)")
    axes[0, 0].set_title("A. Predictive loss cost")
    axes[0, 0].legend(frameon=False, fontsize=8)

    colors = [FIXED_COLOR if value < 0.0 else "#B85C4A" for value in delta_bic]
    axes[0, 1].bar(x, delta_bic, color=colors)
    axes[0, 1].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 1].axhline(10.0, color=INK, linewidth=0.7, linestyle="--")
    axes[0, 1].set_ylabel("Delta BIC (fixed gamma - free gamma)")
    axes[0, 1].set_title("B. Fit-parsimony tradeoff")

    axes[1, 0].bar(x - width / 2, free_acc, width, yerr=free_acc_std, color=FREE_COLOR, capsize=3, label="Free gamma")
    axes[1, 0].bar(x + width / 2, fixed_acc, width, yerr=fixed_acc_std, color=FIXED_COLOR, capsize=3, label="gamma = 1")
    axes[1, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_title("C. Selected-basin prediction accuracy")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].bar(
        x - width / 2,
        [free_counts[item] / len(free_ranked[item]) for item in datasets],
        width,
        color=FREE_COLOR,
        label="Free gamma",
    )
    axes[1, 1].bar(
        x + width / 2,
        [fixed_counts[item] / len(fixed_ranked[item]) for item in datasets],
        width,
        color=FIXED_COLOR,
        label="gamma = 1",
    )
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].set_ylabel("Fraction of seeds in leading basin")
    axes[1, 1].set_title("D. Optimization stability")

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Selected exploration model: free gamma versus gamma = 1", fontsize=14)
    _save(fig, output)


def plot_parameter_stability(
    free_selected: dict[str, list[multiseed.FitScore]],
    fixed_selected: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    common_keys = tuple(fixed_selected[datasets[0]][0].optimizer_param_keys or ())
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(4.7 * len(datasets), max(5.2, 0.4 * len(common_keys))),
        sharey=True,
        constrained_layout=True,
    )
    y = np.arange(len(common_keys), dtype=np.float64)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        for scores, label, color, offset in (
            (free_selected[dataset], "Free gamma", FREE_COLOR, 0.11),
            (fixed_selected[dataset], "gamma = 1", FIXED_COLOR, -0.11),
        ):
            bounds = scores[0].optimizer_bounds
            if bounds is None or any(score.optimizer_bounds != bounds for score in scores):
                raise ValueError(f"Inconsistent optimizer bounds for {dataset}/{label}.")
            values = np.asarray(
                [
                    [
                        (float(score.params[key]) - bounds[key][0])
                        / (bounds[key][1] - bounds[key][0])
                        for key in common_keys
                    ]
                    for score in scores
                ],
                dtype=np.float64,
            )
            axis.errorbar(
                np.mean(values, axis=0),
                y + offset,
                xerr=np.std(values, axis=0),
                fmt="o",
                markersize=4,
                color=color,
                ecolor=color,
                capsize=2,
                label=label,
            )
        axis.axvline(0.0, color=INK, linewidth=0.7, linestyle="--")
        axis.axvline(1.0, color=INK, linewidth=0.7, linestyle="--")
        axis.set_xlim(-0.08, 1.08)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_xlabel("Position within optimizer bounds")
        axis.grid(axis="x", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_yticks(y, common_keys, fontsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Common-parameter stability after fixing gamma", fontsize=14)
    _save(fig, output)


def plot_trajectories(
    free_selected: dict[str, list[multiseed.FitScore]],
    fixed_selected: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(4.4 * len(datasets), 7.0),
        sharey="row",
        constrained_layout=True,
    )
    for col, dataset in enumerate(datasets):
        for scores, label, color in (
            (free_selected[dataset], "Free gamma", FREE_COLOR),
            (fixed_selected[dataset], "gamma = 1", FIXED_COLOR),
        ):
            accuracy_mean, accuracy_std, overall_mean, overall_std = multiseed.prediction_accuracy_mean_std(scores)
            fixation = np.arange(1, len(accuracy_mean) + 1)
            axes[0, col].plot(fixation, accuracy_mean, color=color, label=label)
            axes[0, col].fill_between(fixation, accuracy_mean - accuracy_std, accuracy_mean + accuracy_std, color=color, alpha=0.16)
            axes[0, col].text(
                0.98,
                0.96 if label == "Free gamma" else 0.84,
                f"{label}: {overall_mean:.3f} +/- {overall_std:.3f}",
                transform=axes[0, col].transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=color,
            )
            uncertainty_mean, uncertainty_std = multiseed.uncertainty_mean_std(scores)
            time = np.arange(len(uncertainty_mean))
            axes[1, col].plot(time, uncertainty_mean, color=color, label=label)
            axes[1, col].fill_between(time, uncertainty_mean - uncertainty_std, uncertainty_mean + uncertainty_std, color=color, alpha=0.16)
        axes[0, col].set_title(DATASET_LABELS.get(dataset, dataset))
        axes[0, col].set_xlabel("Actual fixation number predicted")
        axes[1, col].set_xlabel("Completed fixation updates (0 = fixed prior)")
        for row in (0, 1):
            axes[row, col].grid(color=GRID, linewidth=0.6)
            axes[row, col].spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_ylabel("Mean node uncertainty")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Prediction and uncertainty trajectories", fontsize=14)
    _save(fig, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--free-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main/data",
    )
    parser.add_argument(
        "--fixed-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main_gamma1/data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main_gamma1/figs",
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 1))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = multiseed.parse_datasets(args.datasets)
    free_ranked = _load_ranked(args.free_input_dir, datasets, args.expected_count, args.workers)
    fixed_ranked = _load_ranked(args.fixed_input_dir, datasets, args.expected_count, args.workers)
    _validate_pair(free_ranked, fixed_ranked, datasets)
    free_counts, free_paths = _select_paths(free_ranked, datasets)
    fixed_counts, fixed_paths = _select_paths(fixed_ranked, datasets)
    free_selected = multiseed.load_all_scores(free_paths, args.workers)
    fixed_selected = multiseed.load_all_scores(fixed_paths, args.workers)

    plot_overview(
        free_ranked,
        fixed_ranked,
        free_selected,
        fixed_selected,
        free_counts,
        fixed_counts,
        datasets,
        args.output_dir / "free_vs_gamma1_overview.png",
    )
    plot_parameter_stability(
        free_selected,
        fixed_selected,
        datasets,
        args.output_dir / "free_vs_gamma1_parameter_stability.png",
    )
    plot_trajectories(
        free_selected,
        fixed_selected,
        datasets,
        args.output_dir / "free_vs_gamma1_trajectories.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
