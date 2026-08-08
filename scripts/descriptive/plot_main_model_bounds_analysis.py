#!/usr/bin/env python
"""Diagnose the selected exploration model and compare old versus expanded bounds."""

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
OLD_COLOR = "#C58A1A"
NEW_COLOR = "#315E7D"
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


def _selected_paths(
    ranked: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
) -> tuple[dict[str, int], dict[str, list[Path]]]:
    counts = multiseed.resolve_top_count_mapping("auto", ranked, datasets)
    selected: dict[str, list[Path]] = {}
    for dataset in datasets:
        ordered = multiseed.select_top_scores(ranked[dataset], counts[dataset])
        selected[dataset] = [score.path for score in ordered]
    return counts, selected


def _validate_pair(
    old: dict[str, list[multiseed.FitScore]],
    new: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    for dataset in datasets:
        old_by_seed = {score.fit_seed: score for score in old[dataset]}
        new_by_seed = {score.fit_seed: score for score in new[dataset]}
        if old_by_seed.keys() != new_by_seed.keys():
            raise ValueError(f"Old and expanded fits use different seed sets for {dataset}.")
        if len(old_by_seed) != len(old[dataset]) or len(new_by_seed) != len(new[dataset]):
            raise ValueError(f"Repeated fit seeds in {dataset}.")
        old_specs = {str(score.model_spec) for score in old[dataset]}
        new_specs = {str(score.model_spec) for score in new[dataset]}
        if len(old_specs) != 1 or old_specs != new_specs:
            raise ValueError(f"Compared model specifications differ for {dataset}.")
        old_keys = {score.optimizer_param_keys for score in old[dataset]}
        new_keys = {score.optimizer_param_keys for score in new[dataset]}
        if len(old_keys) != 1 or old_keys != new_keys:
            raise ValueError(f"Compared optimizer parameter keys differ for {dataset}.")


def _overall_accuracy(scores: list[multiseed.FitScore]) -> np.ndarray:
    values = np.asarray([score.overall_accuracy for score in scores], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Selected scores must contain finite overall accuracy.")
    return values


def plot_comparison_overview(
    old_ranked: dict[str, list[multiseed.FitScore]],
    new_ranked: dict[str, list[multiseed.FitScore]],
    old_selected: dict[str, list[multiseed.FitScore]],
    new_selected: dict[str, list[multiseed.FitScore]],
    old_counts: dict[str, int],
    new_counts: dict[str, int],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    labels = [DATASET_LABELS.get(dataset, dataset) for dataset in datasets]
    x = np.arange(len(datasets), dtype=np.float64)
    width = 0.34
    best_delta_nll = np.empty(len(datasets), dtype=np.float64)
    paired_delta_mean = np.empty(len(datasets), dtype=np.float64)
    paired_delta_std = np.empty(len(datasets), dtype=np.float64)
    old_accuracy = np.empty(len(datasets), dtype=np.float64)
    new_accuracy = np.empty(len(datasets), dtype=np.float64)
    old_accuracy_std = np.empty(len(datasets), dtype=np.float64)
    new_accuracy_std = np.empty(len(datasets), dtype=np.float64)
    old_best_per_prediction = np.empty(len(datasets), dtype=np.float64)
    new_best_per_prediction = np.empty(len(datasets), dtype=np.float64)

    for index, dataset in enumerate(datasets):
        old_ordered = multiseed.select_top_scores(old_ranked[dataset], len(old_ranked[dataset]))
        new_ordered = multiseed.select_top_scores(new_ranked[dataset], len(new_ranked[dataset]))
        old_by_seed = {score.fit_seed: score for score in old_ordered}
        new_by_seed = {score.fit_seed: score for score in new_ordered}
        n_predictions = int(old_ordered[0].n_predictions or 0)
        if n_predictions < 1 or any(score.n_predictions != n_predictions for score in new_ordered):
            raise ValueError(f"Invalid or inconsistent prediction count for {dataset}.")
        best_delta_nll[index] = (
            -new_ordered[0].log_likelihood + old_ordered[0].log_likelihood
        )
        paired = np.asarray(
            [
                -new_by_seed[seed].log_likelihood + old_by_seed[seed].log_likelihood
                for seed in old_by_seed
            ],
            dtype=np.float64,
        )
        paired_delta_mean[index] = np.mean(paired) / n_predictions * 1000.0
        paired_delta_std[index] = np.std(paired) / n_predictions * 1000.0
        best_delta_nll[index] = best_delta_nll[index] / n_predictions * 1000.0
        old_values = _overall_accuracy(old_selected[dataset])
        new_values = _overall_accuracy(new_selected[dataset])
        old_accuracy[index], old_accuracy_std[index] = np.mean(old_values), np.std(old_values)
        new_accuracy[index], new_accuracy_std[index] = np.mean(new_values), np.std(new_values)
        old_best_per_prediction[index] = -old_ordered[0].log_likelihood / n_predictions
        new_best_per_prediction[index] = -new_ordered[0].log_likelihood / n_predictions
        print(
            f"{dataset}: old selected={old_counts[dataset]} new selected={new_counts[dataset]} "
            f"best delta NLL={best_delta_nll[index]:.5f} millinats/pred "
            f"delta BIC={2.0 * (best_delta_nll[index] * n_predictions / 1000.0):.3f} "
            f"accuracy old={old_accuracy[index]:.5f} new={new_accuracy[index]:.5f}",
            flush=True,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    axes[0, 0].bar(x - width / 2, best_delta_nll, width, color=NEW_COLOR, label="Best seed")
    axes[0, 0].bar(
        x + width / 2,
        paired_delta_mean,
        width,
        yerr=paired_delta_std,
        color="#7397B2",
        capsize=3,
        label="Paired 100 seeds mean +/- SD",
    )
    axes[0, 0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 0].set_ylabel("Expanded - old NLL (millinats/prediction)")
    axes[0, 0].set_title("A. Predictive loss change")
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].bar(
        x - width / 2,
        old_accuracy,
        width,
        yerr=old_accuracy_std,
        color=OLD_COLOR,
        capsize=3,
        label="Old bounds",
    )
    axes[0, 1].bar(
        x + width / 2,
        new_accuracy,
        width,
        yerr=new_accuracy_std,
        color=NEW_COLOR,
        capsize=3,
        label="Expanded bounds",
    )
    axes[0, 1].set_ylabel("Top-1 accuracy")
    axes[0, 1].set_title("B. Selected-basin prediction accuracy")
    axes[0, 1].legend(frameon=False, fontsize=8)

    axes[1, 0].bar(x - width / 2, old_best_per_prediction, width, color=OLD_COLOR)
    axes[1, 0].bar(x + width / 2, new_best_per_prediction, width, color=NEW_COLOR)
    axes[1, 0].set_ylabel("Best NLL per prediction")
    axes[1, 0].set_title("C. Absolute predictive loss")

    axes[1, 1].bar(
        x - width / 2,
        [old_counts[item] / len(old_ranked[item]) for item in datasets],
        width,
        color=OLD_COLOR,
    )
    axes[1, 1].bar(
        x + width / 2,
        [new_counts[item] / len(new_ranked[item]) for item in datasets],
        width,
        color=NEW_COLOR,
    )
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].set_ylabel("Fraction of seeds in leading basin")
    axes[1, 1].set_title("D. Optimization stability")

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Selected model: old versus expanded optimizer bounds", fontsize=14)
    _save(fig, output)


def plot_boundary_comparison(
    old_selected: dict[str, list[multiseed.FitScore]],
    new_selected: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(4.6 * len(datasets), 5.6),
        sharey=True,
        constrained_layout=True,
    )
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        old_keys, old_rates = multiseed.parameter_boundary_hit_rates(
            old_selected[dataset], relative_tolerance=0.01
        )
        new_keys, new_rates = multiseed.parameter_boundary_hit_rates(
            new_selected[dataset], relative_tolerance=0.01
        )
        if old_keys != new_keys:
            raise ValueError(f"Optimizer keys differ for {dataset}.")
        y = np.arange(len(old_keys), dtype=np.float64)
        axis.barh(y + 0.18, old_rates, 0.34, color=OLD_COLOR, label="Old bounds")
        axis.barh(y - 0.18, new_rates, 0.34, color=NEW_COLOR, label="Expanded bounds")
        axis.set_xlim(0.0, 1.0)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_xlabel("Boundary hit rate (within 1%)")
        axis.grid(axis="x", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_yticks(np.arange(len(old_keys)), old_keys, fontsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Parameter boundary hits use each result's actual optimizer bounds", fontsize=14)
    _save(fig, output)


def plot_parameter_stability_comparison(
    old_selected: dict[str, list[multiseed.FitScore]],
    new_selected: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    keys = old_selected[datasets[0]][0].optimizer_param_keys
    if keys is None:
        raise ValueError("Selected fits must contain optimizer parameter keys.")
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(4.7 * len(datasets), max(5.2, 0.4 * len(keys))),
        sharey=True,
        constrained_layout=True,
    )
    y = np.arange(len(keys), dtype=np.float64)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        for scores, label, color, offset in (
            (old_selected[dataset], "Old bounds", OLD_COLOR, 0.11),
            (new_selected[dataset], "Expanded bounds", NEW_COLOR, -0.11),
        ):
            bounds = scores[0].optimizer_bounds
            if bounds is None or any(score.optimizer_bounds != bounds for score in scores):
                raise ValueError(f"Inconsistent optimizer bounds for {dataset}/{label}.")
            values = np.asarray(
                [
                    [
                        (float(score.params[key]) - bounds[key][0])
                        / (bounds[key][1] - bounds[key][0])
                        for key in keys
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
        axis.set_xlabel("Position within each fit's bounds")
        axis.grid(axis="x", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_yticks(y, keys, fontsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Selected-basin parameter stability under old and expanded bounds", fontsize=14)
    _save(fig, output)


def print_selected_parameter_summary(
    scores_by_dataset: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    display_keys = (
        "sigma_min_obs_init",
        "sigma_max_obs_init",
        "sigma_min_obs_explore",
        "sigma_max_obs_explore",
        "gamma_obs",
        "beta_v",
        "beta_d",
        "retention",
        "beta_switch",
        "beta_class1",
        "beta_class2",
        "beta_class3",
        "beta_tree",
    )
    for dataset in datasets:
        scores = scores_by_dataset[dataset]
        available = tuple(
            key
            for key in display_keys
            if all(score.params is not None and key in score.params for score in scores)
        )
        values = np.asarray(
            [[float(score.params[key]) for key in available] for score in scores],
            dtype=np.float64,
        )
        boundary_keys, boundary_rates = multiseed.parameter_boundary_hit_rates(
            scores,
            relative_tolerance=0.01,
        )
        notable = [
            f"{key}={rate:.1%}"
            for key, rate in zip(boundary_keys, boundary_rates, strict=True)
            if rate > 0.0
        ]
        print(f"Selected parameter summary {dataset} (n={len(scores)}):", flush=True)
        for key, mean, std in zip(
            available,
            np.mean(values, axis=0),
            np.std(values, axis=0),
            strict=True,
        ):
            print(f"  {key}: {mean:.8g} +/- {std:.8g}", flush=True)
        print(
            "  boundary hits within 1%: " + (", ".join(notable) if notable else "none"),
            flush=True,
        )


def plot_trajectory_comparison(
    old_selected: dict[str, list[multiseed.FitScore]],
    new_selected: dict[str, list[multiseed.FitScore]],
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
            (old_selected[dataset], "Old bounds", OLD_COLOR),
            (new_selected[dataset], "Expanded bounds", NEW_COLOR),
        ):
            accuracy_mean, accuracy_std, overall_mean, overall_std = (
                multiseed.prediction_accuracy_mean_std(scores)
            )
            fixation = np.arange(1, len(accuracy_mean) + 1)
            axes[0, col].plot(fixation, accuracy_mean, color=color, label=label)
            axes[0, col].fill_between(
                fixation,
                accuracy_mean - accuracy_std,
                accuracy_mean + accuracy_std,
                color=color,
                alpha=0.16,
            )
            axes[0, col].text(
                0.98,
                0.96 if label == "Old bounds" else 0.84,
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
            axes[1, col].fill_between(
                time,
                uncertainty_mean - uncertainty_std,
                uncertainty_mean + uncertainty_std,
                color=color,
                alpha=0.16,
            )
        axes[0, col].set_title(DATASET_LABELS.get(dataset, dataset))
        axes[0, col].set_xlabel("Actual fixation number predicted")
        axes[1, col].set_xlabel("Completed fixation updates (0 = fixed prior)")
        for row in (0, 1):
            axes[row, col].grid(color=GRID, linewidth=0.6)
            axes[row, col].spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_ylabel("Mean node uncertainty")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Prediction and uncertainty trajectories across selected fits", fontsize=14)
    _save(fig, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-input-dir",
        type=Path,
        default=PROJECT_ROOT
        / "exploration/01_predict_sep/bias_selection/data/s0-w1-c1-t1-d1",
    )
    parser.add_argument(
        "--new-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main/data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main/figs",
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 1))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = multiseed.parse_datasets(args.datasets)
    old_ranked = _load_ranked(args.old_input_dir, datasets, args.expected_count, args.workers)
    new_ranked = _load_ranked(args.new_input_dir, datasets, args.expected_count, args.workers)
    _validate_pair(old_ranked, new_ranked, datasets)
    old_counts, old_paths = _selected_paths(old_ranked, datasets)
    new_counts, new_paths = _selected_paths(new_ranked, datasets)
    old_selected = multiseed.load_all_scores(old_paths, args.workers)
    new_selected = multiseed.load_all_scores(new_paths, args.workers)
    print_selected_parameter_summary(new_selected, datasets)

    plot_comparison_overview(
        old_ranked,
        new_ranked,
        old_selected,
        new_selected,
        old_counts,
        new_counts,
        datasets,
        args.output_dir / "old_vs_expanded_bounds_overview.png",
    )
    plot_boundary_comparison(
        old_selected,
        new_selected,
        datasets,
        args.output_dir / "old_vs_expanded_bounds_boundary_hits.png",
    )
    plot_parameter_stability_comparison(
        old_selected,
        new_selected,
        datasets,
        args.output_dir / "old_vs_expanded_bounds_parameter_stability.png",
    )
    plot_trajectory_comparison(
        old_selected,
        new_selected,
        datasets,
        args.output_dir / "old_vs_expanded_bounds_trajectories.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
