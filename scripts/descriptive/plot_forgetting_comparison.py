#!/usr/bin/env python
"""Compare fixed-beta_u B fits with and without fitted forgetting."""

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
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402


DEFAULT_DATASETS = analysis.DEFAULT_DATASETS
DEFAULT_NO_FORGETTING_DIR = exploration_data_dir("04_skip_first_sep", "fixed")
DEFAULT_FORGETTING_DIR = exploration_data_dir("04_skip_first_sep", "forget")
DEFAULT_OUTPUT_DIR = exploration_comparison_dir("skip_first_sep")
OUTPUT_FILENAME = "fixed_beta_u_forgetting_comparison.png"
GROUPS = ("B-fixed", "B-forgetting")
COLORS = {"B-fixed": "#2F6B9A", "B-forgetting": "#B14E3A"}


def _display_group(group: str, first_fixation_mode: str) -> str:
    prefix = "P" if first_fixation_mode == "predict" else "C"
    return f"{prefix}-{group.removeprefix('B-')}"


def _validate_group(
    scores_by_dataset: dict[str, list[analysis.FitScore]],
    *,
    forgetting: bool,
    first_fixation_mode: str,
) -> None:
    mode = analysis.validate_score_update_mode(scores_by_dataset, "separate")
    actual_forgetting, fixed_beta_u = analysis.validate_score_optional_config(scores_by_dataset)
    if mode != "separate" or actual_forgetting != forgetting or fixed_beta_u != 70.0:
        raise ValueError(
            "Unexpected model configuration: "
            f"update_mode={mode}, forgetting={actual_forgetting}, fixed_beta_u={fixed_beta_u}."
        )
    for scores in scores_by_dataset.values():
        for score in scores:
            spec = score.model_spec or {}
            if (
                spec.get("initialization_mode") != "center_observation"
                or spec.get("first_fixation_mode") != first_fixation_mode
                or spec.get("normalization") != "raw"
                or spec.get("sigma_prior_mode") != "fixed"
                or float(spec.get("sigma_prior_value", np.nan)) != 5.0
            ):
                raise ValueError(f"Unexpected B-model specification in {score.path}.")


def _selected(
    scores: list[analysis.FitScore],
) -> tuple[list[analysis.FitScore], int]:
    count, _, _, _ = analysis.detect_high_quality_count(scores)
    return analysis.select_top_scores(scores, count), count


def _optimizer_parameter_count(scores: list[analysis.FitScore]) -> int:
    keys = {score.optimizer_param_keys for score in scores}
    if None in keys or len(keys) != 1:
        raise ValueError(f"Expected one optimizer parameter set, got {keys}.")
    return len(next(iter(keys)))


def _bic_values(
    all_scores: list[analysis.FitScore],
    selected_scores: list[analysis.FitScore],
) -> tuple[float, float, int, int]:
    counts = {score.n_predictions for score in all_scores}
    if None in counts or len(counts) != 1:
        raise ValueError(f"Expected one prediction count, got {counts}.")
    n_predictions = int(next(iter(counts)))
    parameter_count = _optimizer_parameter_count(all_scores)
    penalty = parameter_count * np.log(float(n_predictions))
    best_bic = float(penalty - 2.0 * max(score.log_likelihood for score in all_scores))
    mean_bic = float(
        penalty - 2.0 * np.mean([score.log_likelihood for score in selected_scores])
    )
    return best_bic, mean_bic, parameter_count, n_predictions


def plot_comparison(
    group_scores: dict[str, dict[str, list[analysis.FitScore]]],
    output_path: str | Path,
    *,
    first_fixation_mode: str,
) -> Path:
    datasets = tuple(next(iter(group_scores.values())))
    selected: dict[str, dict[str, list[analysis.FitScore]]] = {group: {} for group in GROUPS}
    selected_counts: dict[str, dict[str, int]] = {group: {} for group in GROUPS}
    for group in GROUPS:
        for dataset in datasets:
            chosen, count = _selected(group_scores[group][dataset])
            selected[group][dataset] = chosen
            selected_counts[group][dataset] = count

    fig, axes = plt.subplots(
        6,
        len(datasets),
        figsize=(5.7 * len(datasets), 24.5),
        squeeze=False,
    )
    for col, dataset in enumerate(datasets):
        paired_seed_sets = {
            frozenset(score.fit_seed for score in group_scores[group][dataset])
            for group in GROUPS
        }
        if len(paired_seed_sets) != 1:
            raise ValueError(f"The two groups must contain paired fit seeds for {dataset}.")

        ax = axes[0, col]
        for group in GROUPS:
            ranked = analysis.ranked_log_likelihoods(group_scores[group][dataset])
            ranks = np.arange(1, ranked.size + 1)
            ax.plot(
                ranks,
                ranked,
                color=COLORS[group],
                linewidth=1.4,
                label=_display_group(group, first_fixation_mode),
            )
            count = selected_counts[group][dataset]
            ax.axvline(count + 0.5, color=COLORS[group], linestyle="--", linewidth=0.9)
        ax.set_title(dataset, fontsize=12)
        ax.set_xlabel("Fit rank")
        ax.set_ylabel("Exploration log likelihood")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(frameon=False, fontsize=8)

        ax = axes[1, col]
        bic_by_group = {
            group: _bic_values(
                group_scores[group][dataset], selected[group][dataset]
            )
            for group in GROUPS
        }
        x = np.arange(2)
        for group in GROUPS:
            best_bic, mean_bic, parameter_count, n_predictions = bic_by_group[group]
            ax.plot(
                x,
                [best_bic, mean_bic],
                color=COLORS[group],
                marker="o",
                linewidth=1.7,
                label=(
                    f"{_display_group(group, first_fixation_mode)} "
                    f"(k={parameter_count})"
                ),
            )
            print(
                f"{dataset} {group}: selected={selected_counts[group][dataset]} "
                f"n={n_predictions} k={parameter_count} best_BIC={best_bic:.6f} "
                f"selected_mean_BIC={mean_bic:.6f}",
                flush=True,
            )
        ax.set_xticks(x, ("Best-seed BIC", "Selected-mean BIC"))
        ax.set_ylabel("BIC (lower is better)")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(frameon=False, fontsize=8)

        ax = axes[2, col]
        accuracy_annotations: list[str] = []
        for group in GROUPS:
            step_mean, step_std, overall_mean, overall_std = (
                analysis.prediction_accuracy_mean_std(selected[group][dataset])
            )
            start = analysis.first_predicted_fixation(selected[group][dataset])
            steps = np.arange(start, start + step_mean.size)
            color = COLORS[group]
            ax.fill_between(
                steps,
                np.clip(step_mean - step_std, 0.0, 1.0),
                np.clip(step_mean + step_std, 0.0, 1.0),
                color=color,
                alpha=0.14,
                linewidth=0.0,
            )
            display_group = _display_group(group, first_fixation_mode)
            ax.plot(steps, step_mean, color=color, linewidth=1.6, label=display_group)
            post_accuracy = analysis.prediction_segment_mean_std(
                selected[group][dataset], min_actual_fixation=2
            )
            annotation = (
                f"{display_group}: all {overall_mean:.1%}, post {post_accuracy[0]:.1%}"
            )
            first_accuracy = None
            if first_fixation_mode == "predict":
                first_accuracy = analysis.prediction_segment_mean_std(
                    selected[group][dataset],
                    min_actual_fixation=1,
                    max_actual_fixation=1,
                )
                annotation += f", F1 {first_accuracy[0]:.1%}"
            accuracy_annotations.append(annotation)
            print(
                f"{dataset} {group}: overall_accuracy={overall_mean:.8f} "
                f"accuracy_std={overall_std:.8f} "
                f"post_F1_accuracy={post_accuracy[0]:.8f} "
                + (
                    f"F1_accuracy={first_accuracy[0]:.8f}"
                    if first_accuracy is not None
                    else ""
                ),
                flush=True,
            )
        ax.axhline(1.0 / analysis.NODE_COUNT, color="#777777", linestyle=":", linewidth=1.0)
        ax.text(
            0.98,
            0.96,
            "\n".join(accuracy_annotations),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "none"},
        )
        ax.set_xlabel("Actual fixation number")
        ax.set_ylabel("Top-1 accuracy")
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.legend(frameon=False, fontsize=8, loc="lower left")

        ax = axes[3, col]
        segment_specs = (
            (("F1", 1, 1), ("Post-F1", 2, None), ("Overall", 1, None))
            if first_fixation_mode == "predict"
            else (("Post-F1", 2, None),)
        )
        x = np.arange(len(segment_specs), dtype=np.float64)
        offsets = {"B-fixed": -0.18, "B-forgetting": 0.18}
        for group in GROUPS:
            summaries = [
                analysis.prediction_segment_mean_std(
                    selected[group][dataset],
                    min_actual_fixation=minimum,
                    max_actual_fixation=maximum,
                )
                for _, minimum, maximum in segment_specs
            ]
            means = np.asarray([summary[2] for summary in summaries], dtype=np.float64)
            stds = np.asarray([summary[3] for summary in summaries], dtype=np.float64)
            ax.bar(
                x + offsets[group],
                means,
                yerr=stds,
                width=0.34,
                color=COLORS[group],
                alpha=0.84,
                capsize=2.5,
                label=_display_group(group, first_fixation_mode),
            )
            print(
                f"{dataset} {group}: "
                + " ".join(
                    f"{label}_mean_nll={summary[2]:.8f} n={summary[4]}"
                    for (label, _, _), summary in zip(segment_specs, summaries, strict=True)
                ),
                flush=True,
            )
        ax.set_xticks(x, [label for label, _, _ in segment_specs])
        ax.set_ylabel("Mean NLL per prediction")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[4, col]
        for group in GROUPS:
            mean_curve, std_curve = analysis.uncertainty_mean_std(selected[group][dataset])
            time = np.arange(mean_curve.size)
            color = COLORS[group]
            ax.fill_between(
                time,
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=color,
                alpha=0.14,
                linewidth=0.0,
            )
            ax.plot(
                time,
                mean_curve,
                color=color,
                linewidth=1.7,
                label=_display_group(group, first_fixation_mode),
            )
            temporal_std = std_curve[1:] if std_curve.size > 1 else std_curve
            print(
                f"{dataset} {group}: uncertainty_across_seed_std_mean="
                f"{np.mean(temporal_std):.8g} uncertainty_across_seed_std_max="
                f"{np.max(temporal_std):.8g}",
                flush=True,
            )
        ax.set_xlabel("Completed fixation updates (0 = fixed prior)")
        ax.set_ylabel("Mean uncertainty (sigma)")
        ax.legend(frameon=False, fontsize=8)

        ax = axes[5, col]
        retention = np.asarray(
            [
                float(score.params["retention"])
                for score in selected["B-forgetting"][dataset]
                if score.params is not None
            ],
            dtype=np.float64,
        )
        ax.hist(
            retention,
            bins=np.linspace(0.0, 1.0, 21),
            color=COLORS["B-forgetting"],
            alpha=0.78,
            edgecolor="white",
        )
        boundary_rate = float(np.mean((retention <= 0.001) | (retention >= 0.999)))
        print(
            f"{dataset} B-forgetting: retention_mean={np.mean(retention):.8f} "
            f"retention_std={np.std(retention):.8f} "
            f"retention_boundary_rate={boundary_rate:.8f}",
            flush=True,
        )
        ax.axvline(float(np.mean(retention)), color="#263746", linewidth=1.5, linestyle="--")
        ax.text(
            0.03,
            0.95,
            f"mean={np.mean(retention):.3f} +/- {np.std(retention):.3f}\n"
            f"boundary hit={boundary_rate:.1%}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "none"},
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("Fitted retention")
        ax.set_ylabel("Selected fits")

    for ax in axes.ravel():
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(
        f"Fixed beta_u=70 with {first_fixation_mode} first fixation: "
        "effect of fitted forgetting",
        fontsize=15,
        y=0.997,
    )
    fig.tight_layout(rect=(0.02, 0.0, 1.0, 0.988), h_pad=2.3, w_pad=1.4)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-forgetting-dir", type=Path, default=DEFAULT_NO_FORGETTING_DIR)
    parser.add_argument("--forgetting-dir", type=Path, default=DEFAULT_FORGETTING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument(
        "--first-fixation-mode",
        choices=("predict", "condition"),
        default="condition",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, os.cpu_count() or 1)),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.expected_count < 1 or args.workers < 1:
        raise ValueError("--expected-count and --workers must be >= 1.")
    datasets = analysis.parse_datasets(args.datasets)
    group_dirs = {
        "B-fixed": args.no_forgetting_dir,
        "B-forgetting": args.forgetting_dir,
    }
    group_scores: dict[str, dict[str, list[analysis.FitScore]]] = {}
    for group, input_dir in group_dirs.items():
        paths = analysis.discover_result_paths(input_dir, datasets, args.expected_count)
        print(f"Loading {group} from {input_dir}...", flush=True)
        group_scores[group] = analysis.load_all_scores(paths, args.workers)
    _validate_group(
        group_scores["B-fixed"],
        forgetting=False,
        first_fixation_mode=args.first_fixation_mode,
    )
    _validate_group(
        group_scores["B-forgetting"],
        forgetting=True,
        first_fixation_mode=args.first_fixation_mode,
    )
    output = plot_comparison(
        group_scores,
        args.output_dir / OUTPUT_FILENAME,
        first_fixation_mode=args.first_fixation_mode,
    )
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
