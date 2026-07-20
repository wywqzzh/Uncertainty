#!/usr/bin/env python
"""Compare the direct-forgetting and focal-lookahead exploration policies."""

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
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from uncertainty.model.descriptive.params import EXPLORE_BOUNDS_BASE  # noqa: E402
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402


GROUPS = ("direct-forget", "lookahead")
COLORS = {"direct-forget": "#2F6B9A", "lookahead": "#B14E3A"}
DEFAULT_DIRECT_DIR = exploration_data_dir("01_predict_sep", "forget")
DEFAULT_LOOKAHEAD_DIR = exploration_data_dir("01_predict_sep", "lookahead")
DEFAULT_OUTPUT_DIR = exploration_comparison_dir("predict_sep")
OUTPUT_FILENAME = "forget_vs_lookahead_comparison.png"


def _validate_group(
    scores_by_dataset: dict[str, list[analysis.FitScore]],
    expected_policy: str,
) -> None:
    analysis.validate_score_update_mode(scores_by_dataset, "separate")
    forgetting, fixed_beta_u = analysis.validate_score_optional_config(scores_by_dataset)
    policy = analysis.validate_score_policy(scores_by_dataset)
    expected_fixed = 70.0 if expected_policy == "direct" else None
    if not forgetting or fixed_beta_u != expected_fixed or policy != expected_policy:
        raise ValueError(
            "Unexpected comparison model: "
            f"forgetting={forgetting}, fixed_beta_u={fixed_beta_u}, policy={policy}."
        )
    for scores in scores_by_dataset.values():
        for score in scores:
            spec = score.model_spec or {}
            if (
                spec.get("initialization_mode") != "center_observation"
                or spec.get("first_fixation_mode") != "predict"
                or spec.get("normalization") != "raw"
                or spec.get("sigma_prior_mode") != "fixed"
                or float(spec.get("sigma_prior_value", np.nan)) != 5.0
            ):
                raise ValueError(f"Unexpected predict-separate specification in {score.path}.")


def _selected(scores: list[analysis.FitScore]) -> tuple[list[analysis.FitScore], int]:
    count, _, _, _ = analysis.detect_high_quality_count(scores)
    return analysis.select_top_scores(scores, count), count


def _bic(scores: list[analysis.FitScore], selected: list[analysis.FitScore]) -> tuple[float, float]:
    prediction_counts = {score.n_predictions for score in scores}
    parameter_keys = {score.optimizer_param_keys for score in scores}
    if None in prediction_counts or len(prediction_counts) != 1:
        raise ValueError(f"Expected one prediction count, got {prediction_counts}.")
    if None in parameter_keys or len(parameter_keys) != 1:
        raise ValueError(f"Expected one optimizer parameter set, got {parameter_keys}.")
    n_predictions = int(next(iter(prediction_counts)))
    parameter_count = len(next(iter(parameter_keys)))
    penalty = parameter_count * np.log(float(n_predictions))
    return (
        float(penalty - 2.0 * max(score.log_likelihood for score in scores)),
        float(penalty - 2.0 * np.mean([score.log_likelihood for score in selected])),
    )


def _stability_metrics(scores: list[analysis.FitScore]) -> np.ndarray:
    keys = scores[0].optimizer_param_keys
    if keys is None or any(score.optimizer_param_keys != keys for score in scores):
        raise ValueError("Selected fits must share optimizer parameter keys.")
    values = np.asarray(
        [[float(score.params[key]) for key in keys] for score in scores],
        dtype=np.float64,
    )
    widths = np.asarray(
        [EXPLORE_BOUNDS_BASE[key][1] - EXPLORE_BOUNDS_BASE[key][0] for key in keys],
        dtype=np.float64,
    )
    normalized_spread = np.std(values, axis=0, ddof=0) / widths
    boundary_rates = analysis.parameter_boundary_hit_rates(scores)[1]
    contrasts, weights, _, effective = analysis.compensation_arrays(scores)
    contrast_cv = float(np.std(contrasts) / np.mean(contrasts))
    weight_mean = float(np.mean(weights))
    effective_mean = float(np.mean(effective))
    weight_cv = float(np.std(weights) / weight_mean) if weight_mean > 0.0 else 0.0
    effective_cv = (
        float(np.std(effective) / effective_mean) if effective_mean > 0.0 else 0.0
    )
    return np.asarray(
        [
            np.median(normalized_spread),
            np.mean(boundary_rates),
            contrast_cv,
            weight_cv,
            effective_cv,
        ],
        dtype=np.float64,
    )


def plot_comparison(
    group_scores: dict[str, dict[str, list[analysis.FitScore]]],
    output_path: str | Path,
) -> Path:
    datasets = tuple(next(iter(group_scores.values())))
    selected: dict[str, dict[str, list[analysis.FitScore]]] = {group: {} for group in GROUPS}
    counts: dict[str, dict[str, int]] = {group: {} for group in GROUPS}
    for group in GROUPS:
        for dataset in datasets:
            selected[group][dataset], counts[group][dataset] = _selected(
                group_scores[group][dataset]
            )

    fig, axes = plt.subplots(6, len(datasets), figsize=(5.7 * len(datasets), 24.0), squeeze=False)
    for col, dataset in enumerate(datasets):
        seed_sets = {
            frozenset(score.fit_seed for score in group_scores[group][dataset])
            for group in GROUPS
        }
        if len(seed_sets) != 1:
            raise ValueError(f"Comparison groups must use paired seeds for {dataset}.")

        ax = axes[0, col]
        for group in GROUPS:
            ranked = analysis.ranked_log_likelihoods(group_scores[group][dataset])
            ax.plot(np.arange(1, ranked.size + 1), ranked, color=COLORS[group], label=group)
            ax.axvline(counts[group][dataset] + 0.5, color=COLORS[group], linestyle="--", linewidth=0.9)
        ax.set_title(dataset)
        ax.set_xlabel("Fit rank")
        ax.set_ylabel("Exploration log likelihood")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1, col]
        x = np.arange(2)
        for group in GROUPS:
            values = _bic(group_scores[group][dataset], selected[group][dataset])
            ax.plot(x, values, color=COLORS[group], marker="o", label=group)
            print(
                f"{dataset} {group}: selected={counts[group][dataset]} "
                f"best_BIC={values[0]:.8f} selected_mean_BIC={values[1]:.8f}",
                flush=True,
            )
        ax.set_xticks(x, ("Best seed", "Selected mean"))
        ax.set_ylabel("BIC (lower is better)")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(frameon=False, fontsize=8)

        ax = axes[2, col]
        for group in GROUPS:
            mean, std, overall, overall_std = analysis.prediction_accuracy_mean_std(
                selected[group][dataset]
            )
            start = analysis.first_predicted_fixation(selected[group][dataset])
            steps = np.arange(start, start + mean.size)
            ax.fill_between(steps, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), color=COLORS[group], alpha=0.14)
            ax.plot(steps, mean, color=COLORS[group], label=f"{group}: {overall:.1%} +/- {overall_std:.1%}")
        ax.axhline(1.0 / analysis.NODE_COUNT, color="#777777", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Actual fixation number")
        ax.set_ylabel("Top-1 accuracy")
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.legend(frameon=False, fontsize=8)

        ax = axes[3, col]
        segment_specs = (("F1", 1, 1), ("Post-F1", 2, None), ("Overall", 1, None))
        positions = np.arange(len(segment_specs), dtype=np.float64)
        for offset, group in zip((-0.18, 0.18), GROUPS, strict=True):
            summaries = [
                analysis.prediction_segment_mean_std(
                    selected[group][dataset],
                    min_actual_fixation=minimum,
                    max_actual_fixation=maximum,
                )
                for _, minimum, maximum in segment_specs
            ]
            ax.bar(
                positions + offset,
                [item[2] for item in summaries],
                yerr=[item[3] for item in summaries],
                width=0.34,
                color=COLORS[group],
                alpha=0.84,
                capsize=2.5,
                label=group,
            )
        ax.set_xticks(positions, [item[0] for item in segment_specs])
        ax.set_ylabel("Mean NLL per prediction")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[4, col]
        for group in GROUPS:
            mean, std = analysis.uncertainty_mean_std(selected[group][dataset])
            time = np.arange(mean.size)
            ax.fill_between(time, mean - std, mean + std, color=COLORS[group], alpha=0.14)
            ax.plot(time, mean, color=COLORS[group], label=group)
        ax.set_xlabel("Completed fixation updates (0 = fixed prior)")
        ax.set_ylabel("Mean uncertainty (sigma)")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[5, col]
        labels = ("Param spread", "Boundary rate", "Signal CV", "Weight CV", "Effective CV")
        positions = np.arange(len(labels), dtype=np.float64)
        for offset, group in zip((-0.18, 0.18), GROUPS, strict=True):
            metrics = _stability_metrics(selected[group][dataset])
            ax.bar(positions + offset, metrics, width=0.34, color=COLORS[group], alpha=0.84, label=group)
            print(
                f"{dataset} {group}: stability="
                + ",".join(f"{label}={value:.8g}" for label, value in zip(labels, metrics, strict=True)),
                flush=True,
            )
        ax.set_xticks(positions, labels, rotation=28, ha="right")
        ax.set_ylabel("Rate or coefficient of variation")
        ax.legend(frameon=False, fontsize=8)

    for ax in axes.ravel():
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Predict-first separate model: direct forgetting vs focal lookahead", fontsize=15, y=0.997)
    fig.tight_layout(rect=(0.02, 0.0, 1.0, 0.988), h_pad=2.2, w_pad=1.4)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-dir", type=Path, default=DEFAULT_DIRECT_DIR)
    parser.add_argument("--lookahead-dir", type=Path, default=DEFAULT_LOOKAHEAD_DIR)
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
    directories = {"direct-forget": args.direct_dir, "lookahead": args.lookahead_dir}
    scores: dict[str, dict[str, list[analysis.FitScore]]] = {}
    for group, directory in directories.items():
        paths = analysis.discover_result_paths(directory, datasets, args.expected_count)
        print(f"Loading {group} from {directory}...", flush=True)
        scores[group] = analysis.load_all_scores(paths, args.workers)
    _validate_group(scores["direct-forget"], "direct")
    _validate_group(scores["lookahead"], "lookahead_focal")
    output = plot_comparison(scores, args.output_dir / OUTPUT_FILENAME)
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
