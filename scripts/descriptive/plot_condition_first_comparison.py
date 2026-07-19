#!/usr/bin/env python
"""Compare the three conditioned-first-fixation exploration experiments."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.plot_exploration_multiseed_analysis import (  # noqa: E402
    DEFAULT_DATASETS,
    FitScore,
    detect_high_quality_count,
    discover_result_paths,
    load_all_scores,
    parse_datasets,
    ranked_log_likelihoods,
    select_top_scores,
)
from uncertainty.outputs import load_fit_result  # noqa: E402
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402


DEFAULT_OUTPUT_DIR = exploration_comparison_dir("base")
OUTPUT_FILENAME = "condition_first_three_group_comparison.png"


@dataclass(frozen=True)
class Group:
    key: str
    label: str
    input_dir: Path
    color: str
    update_mode: str
    initialization_mode: str
    parameter_count: int


def validate_group_scores(group: Group, scores: dict[str, list[FitScore]]) -> None:
    for dataset_scores in scores.values():
        for score in dataset_scores:
            spec = score.model_spec
            if spec is None:
                raise ValueError(f"Missing model_spec in {score.path}.")
            expected = (
                group.update_mode,
                group.initialization_mode,
                "condition",
            )
            actual = (
                str(spec["update_mode"]),
                str(spec["initialization_mode"]),
                str(spec["first_fixation_mode"]),
            )
            if actual != expected:
                raise ValueError(f"Unexpected model spec in {score.path}: {actual} vs {expected}.")
            if score.optimizer_param_keys is None or len(score.optimizer_param_keys) != group.parameter_count:
                raise ValueError(
                    f"Expected {group.parameter_count} optimizer parameters in {score.path}."
                )


def bic_values(
    group: Group,
    dataset: str,
    scores: list[FitScore],
    selected_count: int,
) -> tuple[float, float, float, float, int]:
    selected = select_top_scores(scores, selected_count)
    nll = np.asarray([-score.log_likelihood for score in selected], dtype=np.float64)
    result = load_fit_result(selected[0].path, require_complete=False)
    n_predictions = int(result["dataset"]["n_exploration_predictions"])
    if n_predictions <= 0:
        raise ValueError(f"Invalid n_exploration_predictions for {dataset}: {n_predictions}.")
    penalty = float(group.parameter_count) * np.log(float(n_predictions))
    best_nll = float(np.min(nll))
    mean_nll = float(np.mean(nll))
    return (
        best_nll,
        mean_nll,
        2.0 * best_nll + penalty,
        2.0 * mean_nll + penalty,
        n_predictions,
    )


def plot_comparison(
    groups: tuple[Group, ...],
    scores_by_group: dict[str, dict[str, list[FitScore]]],
    selected_counts: dict[str, dict[str, int]],
    output_path: str | Path,
) -> Path:
    datasets = tuple(next(iter(scores_by_group.values())))
    fig, axes = plt.subplots(3, len(datasets), figsize=(6.0 * len(datasets), 12.5), squeeze=False)

    for col, dataset in enumerate(datasets):
        standard_bics: list[float] = []
        robust_bics: list[float] = []
        accuracy_means: list[float] = []
        accuracy_stds: list[float] = []

        ax_rank = axes[0, col]
        for group in groups:
            scores = scores_by_group[group.key][dataset]
            ranked = ranked_log_likelihoods(scores)
            ranks = np.arange(1, ranked.size + 1, dtype=np.int64)
            count = selected_counts[group.key][dataset]
            ax_rank.plot(ranks, ranked, color=group.color, linewidth=1.35, label=group.label)
            ax_rank.scatter(ranks, ranked, color=group.color, s=7, alpha=0.35, linewidths=0.0)
            ax_rank.scatter(
                ranks[:count], ranked[:count], color=group.color, s=11, alpha=0.85, linewidths=0.0
            )

            _, _, bic_best, bic_mean, n_predictions = bic_values(
                group, dataset, scores, count
            )
            standard_bics.append(bic_best)
            robust_bics.append(bic_mean)
            selected = select_top_scores(scores, count)
            accuracies = np.asarray(
                [float(score.overall_accuracy) for score in selected], dtype=np.float64
            )
            accuracy_means.append(float(np.mean(accuracies)))
            accuracy_stds.append(float(np.std(accuracies, ddof=0)))
            print(
                f"{dataset} {group.key}: selected={count} n={n_predictions} "
                f"best_nll={-ranked[0]:.9f} mean_selected_nll={-np.mean(ranked[:count]):.9f} "
                f"bic_best={bic_best:.9f} bic_mean_nonstandard={bic_mean:.9f} "
                f"accuracy_mean={accuracy_means[-1]:.9f} accuracy_std={accuracy_stds[-1]:.9f}",
                flush=True,
            )

        ax_rank.set_title(dataset, fontsize=11)
        ax_rank.set_xlabel("Fit rank")
        ax_rank.set_ylabel("Conditional exploration log likelihood")
        ax_rank.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax_rank.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax_rank.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_rank.spines["top"].set_visible(False)
        ax_rank.spines["right"].set_visible(False)
        if col == 0:
            ax_rank.legend(frameon=False, fontsize=8.5, loc="best")

        positions = np.arange(len(groups), dtype=np.float64)
        width = 0.34
        standard_delta = np.asarray(standard_bics) - np.min(standard_bics)
        robust_delta = np.asarray(robust_bics) - np.min(robust_bics)
        ax_bic = axes[1, col]
        ax_bic.bar(
            positions - width / 2,
            standard_delta,
            width,
            color=[group.color for group in groups],
            label="Best-seed BIC",
        )
        ax_bic.bar(
            positions + width / 2,
            robust_delta,
            width,
            color=[group.color for group in groups],
            alpha=0.42,
            hatch="//",
            label="Mean-selected BIC (nonstandard)",
        )
        ax_bic.axhline(10.0, color="#B14E3A", linestyle="--", linewidth=1.0)
        ax_bic.set_xticks(positions)
        ax_bic.set_xticklabels([group.label for group in groups], rotation=20, ha="right", fontsize=8)
        ax_bic.set_ylabel("Delta BIC from best")
        ax_bic.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_bic.spines["top"].set_visible(False)
        ax_bic.spines["right"].set_visible(False)
        if col == 0:
            ax_bic.legend(frameon=False, fontsize=8, loc="best")

        ax_accuracy = axes[2, col]
        ax_accuracy.bar(
            positions,
            accuracy_means,
            yerr=accuracy_stds,
            color=[group.color for group in groups],
            width=0.64,
            capsize=3,
        )
        ax_accuracy.set_xticks(positions)
        ax_accuracy.set_xticklabels(
            [group.label for group in groups], rotation=20, ha="right", fontsize=8
        )
        ax_accuracy.set_ylim(0.0, 1.0)
        ax_accuracy.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax_accuracy.set_ylabel("Top-1 accuracy from fixation 2 onward")
        ax_accuracy.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_accuracy.spines["top"].set_visible(False)
        ax_accuracy.spines["right"].set_visible(False)

    fig.suptitle("Conditioned-first-fixation exploration model comparison", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975), h_pad=2.1, w_pad=1.3)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--center-single-dir",
        type=Path,
        default=exploration_data_dir("03_skip_first_single", "free"),
    )
    parser.add_argument(
        "--center-separate-dir",
        type=Path,
        default=exploration_data_dir("04_skip_first_sep", "free"),
    )
    parser.add_argument(
        "--prior-single-dir",
        type=Path,
        default=exploration_data_dir("05_skip_first_prior", "free"),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=min(64, max(1, os.cpu_count() or 1)))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.expected_count < 1 or args.workers < 1:
        raise ValueError("--expected-count and --workers must be >= 1.")
    datasets = parse_datasets(args.datasets)
    groups = (
        Group("center_single", "Center + single", args.center_single_dir, "#2F6B9A", "single", "center_observation", 11),
        Group("center_separate", "Center + separate", args.center_separate_dir, "#B14E3A", "separate", "center_observation", 13),
        Group("prior_single", "Prior-only + single", args.prior_single_dir, "#3E8B68", "single", "prior_only", 11),
    )
    scores_by_group: dict[str, dict[str, list[FitScore]]] = {}
    selected_counts: dict[str, dict[str, int]] = {}
    for group in groups:
        print(f"Loading {group.label}...", flush=True)
        paths = discover_result_paths(group.input_dir, datasets, args.expected_count)
        scores = load_all_scores(paths, args.workers)
        validate_group_scores(group, scores)
        scores_by_group[group.key] = scores
        selected_counts[group.key] = {}
        for dataset in datasets:
            count, max_gap, threshold, significant = detect_high_quality_count(scores[dataset])
            selected_counts[group.key][dataset] = count
            print(
                f"Auto basin {group.key} {dataset}: selected={count}/{len(scores[dataset])} "
                f"max_gap={max_gap:.9g} threshold={threshold:.9g} significant={significant}",
                flush=True,
            )
    output = plot_comparison(
        groups,
        scores_by_group,
        selected_counts,
        args.output_dir / OUTPUT_FILENAME,
    )
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
