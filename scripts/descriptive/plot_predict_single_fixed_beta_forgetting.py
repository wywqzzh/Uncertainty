#!/usr/bin/env python
"""Plot diagnostics for catalog-anchored fixed-beta_u forgetting fits."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import combine_exploration_family_figures as combine  # noqa: E402
from scripts.descriptive import fit_predict_single_fixed_beta_forgetting as fits  # noqa: E402
from scripts.descriptive import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive import plot_predict_single_bias_ablation as shared  # noqa: E402


DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
MODEL_LABELS = {
    "all5": "All five",
    "no_side": "Without side",
    "no_switch": "Without switch",
    "no_side_switch": "Without side & switch",
}
DIAGNOSTIC_FILENAMES = shared.DIAGNOSTIC_FILENAMES
RETENTION_NOISE_FILENAME = "exploration_retention_noise_compensation.png"
FREE_COMPARISON_FILENAME = "fixed_vs_free_beta_u_forgetting_comparison.png"
INK = "#263238"
GRID = "#D9DEE2"
SIGMA_MIN_COLOR = "#315E7D"
SIGMA_MAX_COLOR = "#C58A1A"


def _load_variant(
    variant: fits.BiasVariant,
    datasets: tuple[str, ...],
    workers: int,
) -> tuple[
    dict[str, list[analysis.FitScore]],
    dict[str, list[analysis.FitScore]],
    dict[str, int],
]:
    result_dir = fits.result_dir(variant)
    ranked = analysis.load_catalog_rank_scores(result_dir, datasets)
    if ranked is None:
        paths = analysis.discover_result_paths(result_dir, datasets, None)
        for dataset, dataset_paths in paths.items():
            if len(dataset_paths) not in (fits.INITIAL_SEEDS, fits.EXPANDED_SEEDS):
                raise ValueError(
                    f"Expected 100 or 200 results for {variant.model_id}/{dataset}, "
                    f"found {len(dataset_paths)}."
                )
        ranked = analysis.load_all_rank_scores(paths, workers)
    else:
        for dataset, dataset_scores in ranked.items():
            if len(dataset_scores) not in (
                fits.INITIAL_SEEDS,
                fits.EXPANDED_SEEDS,
            ):
                raise ValueError(
                    f"Expected 100 or 200 catalog ranks for "
                    f"{variant.model_id}/{dataset}, found {len(dataset_scores)}."
                )
    top_counts = analysis.resolve_top_count_mapping("auto", ranked, datasets)
    selected_paths = {
        dataset: [
            score.path
            for score in analysis.select_top_scores(
                ranked[dataset], top_counts[dataset]
            )
        ]
        for dataset in datasets
    }
    selected = analysis.load_all_scores(selected_paths, workers)
    analysis.validate_score_update_mode(selected, "single")
    for dataset, scores in selected.items():
        expected_beta = fits.EXPECTED_BETA_U[(variant.model_id, dataset)]
        actual = {
            float((score.model_spec or {}).get("fixed_beta_u", np.nan))
            for score in scores
        }
        if len(actual) != 1 or not np.isclose(
            next(iter(actual)), expected_beta, rtol=0.0, atol=5e-11
        ):
            raise ValueError(
                f"Unexpected fixed_beta_u for {variant.model_id}/{dataset}: {actual}"
            )
        if any(
            score.optimizer_param_keys is None
            or "beta_u" in score.optimizer_param_keys
            for score in scores
        ):
            raise ValueError(
                f"beta_u was optimized in fixed model {variant.model_id}/{dataset}."
            )
    return ranked, selected, top_counts


def plot_retention_noise_compensation(
    selected_by_variant: dict[
        str, dict[str, list[analysis.FitScore]]
    ],
    variants: tuple[fits.BiasVariant, ...],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    fig, axes = plt.subplots(
        len(variants),
        len(datasets),
        figsize=(5.2 * len(datasets), 3.7 * len(variants)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, variant in enumerate(variants):
        for column, dataset in enumerate(datasets):
            ax = axes[row, column]
            scores = selected_by_variant[variant.model_id][dataset]
            retention = np.asarray(
                [score.params["retention"] for score in scores],
                dtype=np.float64,
            )
            sigma_min = np.asarray(
                [score.params["sigma_min_obs"] for score in scores],
                dtype=np.float64,
            )
            sigma_max = np.asarray(
                [score.params["sigma_max_obs"] for score in scores],
                dtype=np.float64,
            )
            if (
                not np.all(np.isfinite(retention))
                or not np.all(np.isfinite(sigma_min))
                or not np.all(np.isfinite(sigma_max))
                or np.any(sigma_min <= 0.0)
                or np.any(sigma_max <= 0.0)
            ):
                raise ValueError(
                    f"Invalid retention/noise values for {variant.model_id}/{dataset}."
                )
            log_min = np.log10(sigma_min)
            log_max = np.log10(sigma_max)
            ax.scatter(
                retention,
                log_min,
                s=18,
                alpha=0.72,
                color=SIGMA_MIN_COLOR,
                label="log10 sigma_min",
            )
            ax.scatter(
                retention,
                log_max,
                s=20,
                alpha=0.72,
                marker="^",
                color=SIGMA_MAX_COLOR,
                label="log10 sigma_max",
            )
            rho_min = float(spearmanr(retention, log_min).statistic)
            rho_max = float(spearmanr(retention, log_max).statistic)
            ax.text(
                0.03,
                0.97,
                f"rho_min={rho_min:.2f}\nrho_max={rho_max:.2f}\nn={len(scores)}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "none"},
            )
            if row == 0:
                ax.set_title(DATASET_LABELS.get(dataset, dataset))
            if column == 0:
                ax.set_ylabel(
                    f"{MODEL_LABELS[variant.model_id]}\nlog10 observation noise"
                )
            if row == len(variants) - 1:
                ax.set_xlabel("retention")
            ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(
        "Retention and observation-noise parameters across selected fits",
        fontsize=14,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _load_free_selected(
    variant: fits.BiasVariant,
    datasets: tuple[str, ...],
    workers: int,
) -> tuple[
    dict[str, list[analysis.FitScore]],
    dict[str, int],
]:
    result_dir = (
        fits.EXPERIMENT_ROOT / "direct_forget" / "data" / variant.model_id
    )
    ranked = analysis.load_catalog_rank_scores(result_dir, datasets)
    if ranked is None:
        raise FileNotFoundError(f"Missing free-model fit catalog for {variant.model_id}.")
    top_counts = analysis.resolve_top_count_mapping("auto", ranked, datasets)
    selected_paths = {
        dataset: [
            score.path
            for score in analysis.select_top_scores(
                ranked[dataset], top_counts[dataset]
            )
        ]
        for dataset in datasets
    }
    selected = analysis.load_all_scores(selected_paths, workers)
    return selected, top_counts


def plot_fixed_vs_free(
    fixed_ranked: dict[str, dict[str, list[analysis.FitScore]]],
    fixed_selected: dict[str, dict[str, list[analysis.FitScore]]],
    fixed_counts: dict[str, dict[str, int]],
    variants: tuple[fits.BiasVariant, ...],
    datasets: tuple[str, ...],
    workers: int,
    output_path: str | Path,
) -> Path:
    comparable = tuple(
        variant for variant in variants if variant.model_id != "all5"
    )
    fig, axes = plt.subplots(
        len(comparable),
        len(datasets),
        figsize=(5.1 * len(datasets), 3.5 * len(comparable)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, variant in enumerate(comparable):
        free_selected, free_counts = _load_free_selected(
            variant, datasets, workers
        )
        for column, dataset in enumerate(datasets):
            ax = axes[row, column]
            fixed_best = analysis.select_top_scores(
                fixed_ranked[variant.model_id][dataset], 1
            )[0]
            free_scores = free_selected[dataset]
            free_best = analysis.select_top_scores(free_scores, 1)[0]
            n_predictions = int(free_best.n_predictions or 0)
            if n_predictions < 1:
                raise ValueError(f"Missing prediction count for {dataset}.")
            delta_nll_per_prediction = (
                -fixed_best.log_likelihood + free_best.log_likelihood
            ) / n_predictions
            _, _, fixed_accuracy, fixed_accuracy_std = (
                analysis.prediction_accuracy_mean_std(
                    fixed_selected[variant.model_id][dataset]
                )
            )
            _, _, free_accuracy, free_accuracy_std = (
                analysis.prediction_accuracy_mean_std(free_scores)
            )
            delta_accuracy_pp = 100.0 * (fixed_accuracy - free_accuracy)
            values = np.array(
                [1000.0 * delta_nll_per_prediction, delta_accuracy_pp],
                dtype=np.float64,
            )
            colors = ["#A35D5D", "#315E7D"]
            ax.bar(np.arange(2), values, color=colors, width=0.62)
            ax.axhline(0.0, color=INK, linewidth=0.8)
            ax.set_xticks(
                np.arange(2),
                ("Delta NLL\nmillinats/pred", "Delta accuracy\npercentage points"),
            )
            ax.text(
                0.03,
                0.97,
                f"fixed n={fixed_counts[variant.model_id][dataset]}\n"
                f"free n={free_counts[dataset]}\n"
                f"acc SD: {fixed_accuracy_std:.3f}/{free_accuracy_std:.3f}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
            )
            if row == 0:
                ax.set_title(DATASET_LABELS.get(dataset, dataset))
            if column == 0:
                ax.set_ylabel(MODEL_LABELS[variant.model_id])
            ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.8)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Fixed versus free beta_u in direct-forgetting models",
        fontsize=14,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="all")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument("--output-dir", type=Path, default=fits.OUTPUT_ROOT / "figs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    variants = fits.parse_variants(args.variants)
    datasets = analysis.parse_datasets(args.datasets)
    summaries: list[shared.ModelDatasetSummary] = []
    ranked_by_variant: dict[str, dict[str, list[analysis.FitScore]]] = {}
    selected_by_variant: dict[str, dict[str, list[analysis.FitScore]]] = {}
    counts_by_variant: dict[str, dict[str, int]] = {}

    with tempfile.TemporaryDirectory(prefix="fixed_beta_forget_figs_") as tmpdir:
        staging = Path(tmpdir)
        for index, variant in enumerate(variants, start=1):
            print(f"[{index}/{len(variants)}] {variant.model_id}", flush=True)
            ranked, selected, top_counts = _load_variant(
                variant, datasets, args.workers
            )
            ranked_by_variant[variant.model_id] = ranked
            selected_by_variant[variant.model_id] = selected
            counts_by_variant[variant.model_id] = top_counts
            for dataset in datasets:
                summaries.append(
                    shared.summarize_model_dataset(
                        variant.model_id,
                        dataset,
                        ranked[dataset],
                        selected[dataset],
                    )
                )
            shared._plot_model_diagnostics(
                ranked,
                selected,
                top_counts,
                staging / variant.model_id,
                args.workers,
            )

        labels = tuple(MODEL_LABELS[variant.model_id] for variant in variants)
        for filename in DIAGNOSTIC_FILENAMES:
            combine.combine_labeled_rows(
                tuple(staging / variant.model_id / filename for variant in variants),
                labels,
                args.output_dir / filename,
            )

    summaries = shared.add_delta_bic(summaries, datasets)
    shared.plot_accuracy_bic_comparison(
        summaries,
        variants,
        datasets,
        args.output_dir / shared.SUMMARY_OUTPUT_FILENAME,
    )
    plot_retention_noise_compensation(
        selected_by_variant,
        variants,
        datasets,
        args.output_dir / RETENTION_NOISE_FILENAME,
    )
    plot_fixed_vs_free(
        ranked_by_variant,
        selected_by_variant,
        counts_by_variant,
        variants,
        datasets,
        args.workers,
        args.output_dir / FREE_COMPARISON_FILENAME,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
