#!/usr/bin/env python
"""Compare first-fixation prediction and forgetting in a fixed-beta_u factorial."""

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
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive import plot_forgetting_comparison as forgetting_comparison  # noqa: E402
from uncertainty.model.descriptive.params import EXPLORE_BOUNDS_BASE  # noqa: E402
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402


GROUPS = ("C-fixed", "C-forgetting", "P-fixed", "P-forgetting")
COLORS = {
    "C-fixed": "#7FA6C2",
    "C-forgetting": "#2F6B9A",
    "P-fixed": "#D69B7C",
    "P-forgetting": "#B14E3A",
}
DEFAULT_GROUP_DIRS = {
    "C-fixed": exploration_data_dir("04_skip_first_sep", "fixed"),
    "C-forgetting": exploration_data_dir("04_skip_first_sep", "forget"),
    "P-fixed": exploration_data_dir("01_predict_sep", "fixed"),
    "P-forgetting": exploration_data_dir("01_predict_sep", "forget"),
}
DEFAULT_OUTPUT_DIR = exploration_comparison_dir("factorial")
SUMMARY_FILENAME = "first_fixation_forgetting_factorial_comparison.png"
PAIRED_FILENAME = "first_fixation_forgetting_paired_effects.png"
STABILITY_FILENAME = "first_fixation_parameter_stability_factorial.png"


def group_configuration(group: str) -> tuple[str, bool]:
    if group not in GROUPS:
        raise ValueError(f"Unsupported factorial group: {group!r}.")
    return (
        "condition" if group.startswith("C-") else "predict",
        group.endswith("forgetting"),
    )


def load_factorial_groups(
    group_dirs: dict[str, Path],
    datasets: tuple[str, ...],
    expected_count: int,
    workers: int,
) -> dict[str, dict[str, list[analysis.FitScore]]]:
    if tuple(group_dirs) != GROUPS:
        raise ValueError(f"group_dirs must follow {GROUPS}, got {tuple(group_dirs)}.")
    loaded: dict[str, dict[str, list[analysis.FitScore]]] = {}
    for group, root in group_dirs.items():
        paths = analysis.discover_result_paths(root, datasets, expected_count)
        print(f"Loading {group} from {root}...", flush=True)
        loaded[group] = analysis.load_all_scores(paths, workers)
        first_mode, forgetting = group_configuration(group)
        forgetting_comparison._validate_group(
            loaded[group],
            forgetting=forgetting,
            first_fixation_mode=first_mode,
        )
    for dataset in datasets:
        seed_sets = {
            frozenset(score.fit_seed for score in loaded[group][dataset])
            for group in GROUPS
        }
        if len(seed_sets) != 1:
            raise ValueError(f"All factorial groups must contain paired seeds for {dataset}.")
    return loaded


def select_factorial_basins(
    groups: dict[str, dict[str, list[analysis.FitScore]]],
    datasets: tuple[str, ...],
) -> dict[str, dict[str, list[analysis.FitScore]]]:
    selected = {group: {} for group in GROUPS}
    for group in GROUPS:
        for dataset in datasets:
            count, gap, threshold, significant = analysis.detect_high_quality_count(
                groups[group][dataset]
            )
            selected[group][dataset] = analysis.select_top_scores(
                groups[group][dataset], count
            )
            print(
                f"{dataset} {group}: leading_basin={count}/{len(groups[group][dataset])} "
                f"first_gap={gap:.9g} threshold={threshold:.9g} "
                f"significant={significant}",
                flush=True,
            )
    return selected


def common_selected_seeds(
    selected: dict[str, dict[str, list[analysis.FitScore]]],
    dataset: str,
) -> tuple[int, ...]:
    common = set.intersection(
        *(
            {score.fit_seed for score in selected[group][dataset]}
            for group in GROUPS
        )
    )
    if not common:
        raise ValueError(f"No seed belongs to all four leading basins for {dataset}.")
    return tuple(sorted(common))


def _segment_rows(
    scores: list[analysis.FitScore],
    *,
    min_actual_fixation: int,
    max_actual_fixation: int | None = None,
) -> np.ndarray:
    return np.asarray(
        [
            analysis.prediction_segment_metrics(
                score,
                min_actual_fixation=min_actual_fixation,
                max_actual_fixation=max_actual_fixation,
            )[:2]
            for score in scores
        ],
        dtype=np.float64,
    )


def paired_forgetting_effects(
    selected: dict[str, dict[str, list[analysis.FitScore]]],
    dataset: str,
) -> tuple[tuple[int, ...], dict[str, tuple[np.ndarray, np.ndarray]]]:
    seeds = common_selected_seeds(selected, dataset)
    by_group = {
        group: {score.fit_seed: score for score in selected[group][dataset]}
        for group in GROUPS
    }
    output: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mode in ("C", "P"):
        fixed = [by_group[f"{mode}-fixed"][seed] for seed in seeds]
        forgetting = [by_group[f"{mode}-forgetting"][seed] for seed in seeds]
        fixed_rows = _segment_rows(fixed, min_actual_fixation=2)
        forgetting_rows = _segment_rows(forgetting, min_actual_fixation=2)
        output[mode] = (
            forgetting_rows[:, 0] - fixed_rows[:, 0],
            forgetting_rows[:, 1] - fixed_rows[:, 1],
        )
    return seeds, output


def _normalized_stability(
    scores: list[analysis.FitScore],
) -> tuple[float, float, float]:
    keys = scores[0].optimizer_param_keys
    if keys is None or any(score.optimizer_param_keys != keys for score in scores):
        raise ValueError("Selected fits must share optimizer parameter keys.")
    matrix = np.empty((len(scores), len(keys)), dtype=np.float64)
    for column, key in enumerate(keys):
        lower, upper = EXPLORE_BOUNDS_BASE[key]
        matrix[:, column] = [
            (float(score.params[key]) - lower) / (upper - lower)
            for score in scores
            if score.params is not None
        ]
    q05, q95 = np.quantile(matrix, [0.05, 0.95], axis=0)
    widths = q95 - q05
    init_indices = [
        keys.index(key)
        for key in ("log_sigma_min_obs_init", "sigma_max_frac_obs_init")
    ]
    boundary = np.mean((matrix <= 0.02) | (matrix >= 0.98))
    return float(np.max(widths)), float(np.max(widths[init_indices])), float(boundary)


def plot_factorial_summary(
    groups: dict[str, dict[str, list[analysis.FitScore]]],
    selected: dict[str, dict[str, list[analysis.FitScore]]],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    fig, axes = plt.subplots(4, len(datasets), figsize=(5.8 * len(datasets), 17.5))
    x = np.arange(len(GROUPS), dtype=np.float64)
    for column, dataset in enumerate(datasets):
        axes[0, column].set_title(dataset)
        success = [len(selected[group][dataset]) / len(groups[group][dataset]) for group in GROUPS]
        axes[0, column].bar(x, success, color=[COLORS[group] for group in GROUPS])
        axes[0, column].set_ylabel("Leading-basin seed rate")
        axes[0, column].set_ylim(0.0, 1.0)
        axes[0, column].yaxis.set_major_formatter(PercentFormatter(1.0))

        summaries = {
            group: analysis.prediction_segment_mean_std(
                selected[group][dataset], min_actual_fixation=2
            )
            for group in GROUPS
        }
        accuracy_mean = [summaries[group][0] for group in GROUPS]
        accuracy_std = [summaries[group][1] for group in GROUPS]
        axes[1, column].bar(
            x,
            accuracy_mean,
            yerr=accuracy_std,
            color=[COLORS[group] for group in GROUPS],
            capsize=2.5,
        )
        axes[1, column].set_ylabel("Post-F1 top-1 accuracy")
        axes[1, column].set_ylim(0.0, 1.0)
        axes[1, column].yaxis.set_major_formatter(PercentFormatter(1.0))

        nll_mean = [summaries[group][2] for group in GROUPS]
        nll_std = [summaries[group][3] for group in GROUPS]
        axes[2, column].bar(
            x,
            nll_mean,
            yerr=nll_std,
            color=[COLORS[group] for group in GROUPS],
            capsize=2.5,
        )
        axes[2, column].set_ylabel("Post-F1 mean NLL")
        axes[2, column].set_ylim(bottom=0.0)

        for group in GROUPS:
            mean_curve, std_curve = analysis.uncertainty_mean_std(selected[group][dataset])
            time = np.arange(mean_curve.size)
            axes[3, column].fill_between(
                time,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=COLORS[group],
                alpha=0.10,
                linewidth=0.0,
            )
            axes[3, column].plot(
                time, mean_curve, color=COLORS[group], linewidth=1.5, label=group
            )
            print(
                f"{dataset} {group}: post_F1_accuracy={summaries[group][0]:.8f} "
                f"post_F1_mean_nll={summaries[group][2]:.8f} "
                f"post_F1_n={summaries[group][4]}",
                flush=True,
            )
        axes[3, column].set_xlabel("Completed fixation updates (0 = fixed prior)")
        axes[3, column].set_ylabel("Mean uncertainty (sigma)")
        axes[3, column].legend(frameon=False, fontsize=7)

        for row in range(3):
            axes[row, column].set_xticks(x, GROUPS, rotation=30, ha="right")
        for row in range(4):
            axes[row, column].grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
            axes[row, column].spines["top"].set_visible(False)
            axes[row, column].spines["right"].set_visible(False)
    fig.suptitle("First-fixation prediction x forgetting factorial (fixed beta_u=70)")
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.985), h_pad=2.0, w_pad=1.2)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_paired_effects(
    selected: dict[str, dict[str, list[analysis.FitScore]]],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    fig, axes = plt.subplots(2, len(datasets), figsize=(5.8 * len(datasets), 9.0))
    for column, dataset in enumerate(datasets):
        seeds, effects = paired_forgetting_effects(selected, dataset)
        for row, metric_index in enumerate((0, 1)):
            values = [effects[mode][metric_index] for mode in ("C", "P")]
            box = axes[row, column].boxplot(
                values,
                positions=(0, 1),
                widths=0.5,
                patch_artist=True,
                showfliers=False,
            )
            for patch, color in zip(box["boxes"], (COLORS["C-forgetting"], COLORS["P-forgetting"]), strict=True):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)
            for position, values_for_mode, color in zip(
                (0, 1), values, (COLORS["C-forgetting"], COLORS["P-forgetting"]), strict=True
            ):
                axes[row, column].scatter(
                    np.full(values_for_mode.size, position),
                    values_for_mode,
                    color=color,
                    s=8,
                    alpha=0.22,
                )
            axes[row, column].axhline(0.0, color="#59636D", linewidth=0.9)
            axes[row, column].set_xticks((0, 1), ("Condition F1", "Predict F1"))
            axes[row, column].grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
            axes[row, column].spines["top"].set_visible(False)
            axes[row, column].spines["right"].set_visible(False)
        axes[0, column].set_title(f"{dataset}\npaired n={len(seeds)}")
        axes[0, column].set_ylabel("Forgetting effect on post-F1 accuracy")
        axes[0, column].yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[1, column].set_ylabel("Forgetting effect on post-F1 mean NLL")
        for mode in ("C", "P"):
            print(
                f"{dataset} {mode}: paired_n={len(seeds)} "
                f"delta_accuracy={np.mean(effects[mode][0]):.8f} +/- "
                f"{np.std(effects[mode][0]):.8f} delta_mean_nll="
                f"{np.mean(effects[mode][1]):.8f} +/- {np.std(effects[mode][1]):.8f}",
                flush=True,
            )
    fig.suptitle("Paired forgetting effects within all four leading likelihood basins")
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.97), h_pad=2.0, w_pad=1.2)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_factorial_stability(
    selected: dict[str, dict[str, list[analysis.FitScore]]],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    fig, axes = plt.subplots(3, len(datasets), figsize=(5.8 * len(datasets), 12.5))
    x = np.arange(len(GROUPS), dtype=np.float64)
    for column, dataset in enumerate(datasets):
        metrics = {
            group: _normalized_stability(selected[group][dataset]) for group in GROUPS
        }
        values = np.asarray([metrics[group] for group in GROUPS], dtype=np.float64)
        axes[0, column].set_title(dataset)
        axes[0, column].bar(x, values[:, 0], color=[COLORS[group] for group in GROUPS])
        axes[0, column].set_ylabel("Maximum normalized W90")
        axes[1, column].bar(x, values[:, 1], color=[COLORS[group] for group in GROUPS])
        axes[1, column].set_ylabel("Initial-noise maximum W90")
        axes[2, column].bar(x, values[:, 2], color=[COLORS[group] for group in GROUPS])
        axes[2, column].set_ylabel("Mean parameter boundary rate")
        axes[2, column].set_ylim(0.0, 1.0)
        axes[2, column].yaxis.set_major_formatter(PercentFormatter(1.0))
        for row in range(3):
            axes[row, column].set_xticks(x, GROUPS, rotation=30, ha="right")
            axes[row, column].grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
            axes[row, column].spines["top"].set_visible(False)
            axes[row, column].spines["right"].set_visible(False)
        for group in GROUPS:
            print(
                f"{dataset} {group}: max_W90={metrics[group][0]:.8g} "
                f"init_max_W90={metrics[group][1]:.8g} "
                f"mean_boundary_rate={metrics[group][2]:.8g}",
                flush=True,
            )
    fig.suptitle("Parameter stability across the first-fixation x forgetting factorial")
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.975), h_pad=2.0, w_pad=1.2)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition-fixed-dir", type=Path, default=DEFAULT_GROUP_DIRS["C-fixed"])
    parser.add_argument(
        "--condition-forgetting-dir", type=Path, default=DEFAULT_GROUP_DIRS["C-forgetting"]
    )
    parser.add_argument("--predict-fixed-dir", type=Path, default=DEFAULT_GROUP_DIRS["P-fixed"])
    parser.add_argument(
        "--predict-forgetting-dir", type=Path, default=DEFAULT_GROUP_DIRS["P-forgetting"]
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", default=",".join(analysis.DEFAULT_DATASETS))
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=min(64, max(1, os.cpu_count() or 1)))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.expected_count < 1 or args.workers < 1:
        raise ValueError("--expected-count and --workers must be >= 1.")
    datasets = analysis.parse_datasets(args.datasets)
    groups = load_factorial_groups(
        {
            "C-fixed": args.condition_fixed_dir,
            "C-forgetting": args.condition_forgetting_dir,
            "P-fixed": args.predict_fixed_dir,
            "P-forgetting": args.predict_forgetting_dir,
        },
        datasets,
        args.expected_count,
        args.workers,
    )
    selected = select_factorial_basins(groups, datasets)
    outputs = (
        plot_factorial_summary(groups, selected, datasets, args.output_dir / SUMMARY_FILENAME),
        plot_paired_effects(selected, datasets, args.output_dir / PAIRED_FILENAME),
        plot_factorial_stability(selected, datasets, args.output_dir / STABILITY_FILENAME),
    )
    for output in outputs:
        print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
