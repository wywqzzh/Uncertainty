#!/usr/bin/env python
"""Compare the predict-single bias-ablation models."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.predict_single import fit_predict_single_bias_ablation as fits  # noqa: E402
from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402


DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
MODEL_LABELS = {
    "none": "No bias",
    "all5": "All five",
    "no_side": "Without side",
    "no_switch": "Without switch",
    "no_side_switch": "Without side & switch",
    "no_class": "Without class",
    "no_tree": "Without tree",
    "no_distance": "Without distance",
}
DIAGNOSTIC_FILENAMES = (
    analysis.LOG_LIKELIHOOD_OUTPUT_FILENAME,
    analysis.PARAMETER_OUTPUT_FILENAME,
    analysis.BOUNDARY_OUTPUT_FILENAME,
    analysis.UNCERTAINTY_OUTPUT_FILENAME,
    analysis.ACCURACY_OUTPUT_FILENAME,
    analysis.COMPENSATION_OUTPUT_FILENAME,
    analysis.SHAPE_VALIDATION_OUTPUT_FILENAME,
)
SUMMARY_OUTPUT_FILENAME = "exploration_accuracy_bic_comparison.png"
INK = "#263238"
GRID = "#D9DEE2"
MODEL_COLORS = (
    "#607D8B",
    "#315E7D",
    "#C58A1A",
    "#4E8A71",
    "#3F8C95",
    "#A35D5D",
    "#7D68A6",
    "#B06F3C",
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default()


def combine_labeled_rows(
    source_paths: tuple[Path, ...],
    labels: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    """Stack per-model diagnostic PNGs and add one model label per row."""
    if not source_paths or len(source_paths) != len(labels):
        raise ValueError("source_paths and labels must be non-empty and equally sized.")
    images: list[Image.Image] = []
    try:
        for path in source_paths:
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        max_width = max(image.width for image in images)
        total_height = sum(image.height for image in images)
        label_width = max(180, int(round(max_width * 0.065)))
        canvas = Image.new("RGB", (label_width + max_width, total_height), "white")
        draw = ImageDraw.Draw(canvas)
        font = _font(max(28, min(48, min(image.height for image in images) // 22)))
        y_offset = 0
        for index, (image, label) in enumerate(zip(images, labels, strict=True)):
            image_x = label_width + (max_width - image.width) // 2
            canvas.paste(image, (image_x, y_offset))
            box = draw.textbbox((0, 0), label, font=font)
            text_width = box[2] - box[0]
            text_height = box[3] - box[1]
            draw.text(
                (
                    (label_width - text_width) / 2,
                    y_offset + (image.height - text_height) / 2,
                ),
                label,
                fill=INK,
                font=font,
            )
            if index > 0:
                draw.line(
                    (0, y_offset, label_width + max_width, y_offset),
                    fill="#B7C0C8",
                    width=2,
                )
            y_offset += image.height

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            canvas.save(temporary, format="PNG", optimize=True)
            temporary.replace(output)
        finally:
            if temporary.exists():
                temporary.unlink()
        return output
    finally:
        for image in images:
            image.close()


@dataclass(frozen=True)
class ModelDatasetSummary:
    model_id: str
    dataset: str
    selected_count: int
    best_log_likelihood: float
    n_predictions: int
    n_parameters: int
    bic: float
    accuracy_mean: float
    accuracy_std: float
    delta_bic: float = 0.0


def bic_from_log_likelihood(
    log_likelihood: float,
    n_parameters: int,
    n_predictions: int,
) -> float:
    """Return the standard best-fit BIC for exploration predictions."""
    if not np.isfinite(log_likelihood):
        raise ValueError("log_likelihood must be finite.")
    if int(n_parameters) < 1:
        raise ValueError("n_parameters must be >= 1.")
    if int(n_predictions) < 1:
        raise ValueError("n_predictions must be >= 1.")
    return float(
        -2.0 * float(log_likelihood)
        + int(n_parameters) * np.log(int(n_predictions))
    )


def summarize_model_dataset(
    model_id: str,
    dataset: str,
    ranked_scores: list[analysis.FitScore],
    selected_scores: list[analysis.FitScore],
) -> ModelDatasetSummary:
    if not ranked_scores or not selected_scores:
        raise ValueError("Both ranked and selected scores must be non-empty.")
    best = analysis.select_top_scores(ranked_scores, 1)[0]
    n_predictions = int(
        best.n_predictions
        or next(
            (
                score.n_predictions
                for score in selected_scores
                if score.n_predictions is not None
            ),
            0,
        )
    )
    n_parameters = len(best.optimizer_param_keys or ())
    _, _, accuracy_mean, accuracy_std = analysis.prediction_accuracy_mean_std(
        selected_scores
    )
    return ModelDatasetSummary(
        model_id=model_id,
        dataset=dataset,
        selected_count=len(selected_scores),
        best_log_likelihood=float(best.log_likelihood),
        n_predictions=n_predictions,
        n_parameters=n_parameters,
        bic=bic_from_log_likelihood(
            best.log_likelihood,
            n_parameters,
            n_predictions,
        ),
        accuracy_mean=accuracy_mean,
        accuracy_std=accuracy_std,
    )


def add_delta_bic(
    summaries: list[ModelDatasetSummary],
    datasets: tuple[str, ...],
) -> list[ModelDatasetSummary]:
    minima = {
        dataset: min(item.bic for item in summaries if item.dataset == dataset)
        for dataset in datasets
    }
    return [
        replace(item, delta_bic=float(item.bic - minima[item.dataset]))
        for item in summaries
    ]


def _plot_model_diagnostics(
    ranked: dict[str, list[analysis.FitScore]],
    selected: dict[str, list[analysis.FitScore]],
    top_counts: dict[str, int],
    output_dir: Path,
    workers: int,
) -> None:
    selected_counts = {dataset: len(selected[dataset]) for dataset in selected}
    analysis.plot_ranked_log_likelihoods(
        ranked,
        output_dir / analysis.LOG_LIKELIHOOD_OUTPUT_FILENAME,
        top_counts,
    )
    analysis.plot_parameter_mean_std(
        selected,
        selected_counts,
        output_dir / analysis.PARAMETER_OUTPUT_FILENAME,
    )
    analysis.plot_parameter_boundary_hit_rates(
        selected,
        selected_counts,
        output_dir / analysis.BOUNDARY_OUTPUT_FILENAME,
    )
    analysis.plot_uncertainty_over_time(
        selected,
        selected_counts,
        output_dir / analysis.UNCERTAINTY_OUTPUT_FILENAME,
    )
    analysis.plot_prediction_accuracy_over_time(
        selected,
        selected_counts,
        output_dir / analysis.ACCURACY_OUTPUT_FILENAME,
    )
    analysis.plot_beta_u_sigma_contrast_compensation(
        selected,
        selected_counts,
        output_dir / analysis.COMPENSATION_OUTPUT_FILENAME,
    )
    similarities = analysis.analyze_uncertainty_shape_similarity(
        selected,
        selected_counts,
        workers,
    )
    analysis.plot_uncertainty_shape_similarity_validation(
        similarities,
        selected_counts,
        output_dir / analysis.SHAPE_VALIDATION_OUTPUT_FILENAME,
    )


def _load_model(
    structure: fits.BiasAblationStructure,
    datasets: tuple[str, ...],
    expected_count: int,
    workers: int,
) -> tuple[
    dict[str, list[analysis.FitScore]],
    dict[str, list[analysis.FitScore]],
    dict[str, int],
]:
    result_dir = fits.result_dir(structure)
    ranked = analysis.load_catalog_rank_scores(result_dir, datasets)
    if ranked is None:
        paths = analysis.discover_result_paths(
            result_dir,
            datasets,
            expected_count,
        )
        ranked = analysis.load_all_rank_scores(paths, workers)
    elif any(len(ranked[dataset]) != expected_count for dataset in datasets):
        raise ValueError(
            f"Fit catalog does not contain {expected_count} ranks per dataset "
            f"for {structure.model_id}."
        )
    analysis.validate_score_update_mode(ranked, "single")
    top_counts = analysis.resolve_top_count_mapping("auto", ranked, datasets)
    selected_paths = {
        dataset: [
            score.path
            for score in analysis.select_top_scores(ranked[dataset], top_counts[dataset])
        ]
        for dataset in datasets
    }
    selected = analysis.load_all_scores(selected_paths, workers)
    analysis.validate_score_update_mode(selected, "single")
    return ranked, selected, top_counts


def plot_accuracy_bic_comparison(
    summaries: list[ModelDatasetSummary],
    models: tuple[fits.BiasAblationStructure, ...],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    by_key = {(item.model_id, item.dataset): item for item in summaries}
    y = np.arange(len(models), dtype=np.float64)
    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(5.4 * len(datasets), 7.7),
        sharey="row",
        squeeze=False,
        constrained_layout=True,
    )
    for column, dataset in enumerate(datasets):
        rows = [by_key[(model.model_id, dataset)] for model in models]
        colors = [MODEL_COLORS[index] for index in range(len(models))]
        accuracy = np.asarray([item.accuracy_mean for item in rows])
        accuracy_std = np.asarray([item.accuracy_std for item in rows])
        delta_bic = np.asarray([item.delta_bic for item in rows])

        axes[0, column].barh(
            y,
            accuracy,
            xerr=accuracy_std,
            color=colors,
            error_kw={"ecolor": INK, "capsize": 2.5, "elinewidth": 0.9},
        )
        axes[0, column].set_xlim(0.0, 1.0)
        axes[0, column].set_xlabel("Top-1 accuracy (mean +/- SD)")
        axes[0, column].set_title(DATASET_LABELS.get(dataset, dataset))

        axes[1, column].barh(y, delta_bic, color=colors)
        axes[1, column].axvline(0.0, color=INK, linewidth=0.8)
        axes[1, column].set_xlabel("Delta BIC from dataset best")

        for row_index, item in enumerate(rows):
            axes[0, column].text(
                min(item.accuracy_mean + item.accuracy_std + 0.012, 0.96),
                row_index,
                f"{item.accuracy_mean:.3f}",
                va="center",
                fontsize=7.5,
            )
            axes[1, column].text(
                item.delta_bic,
                row_index,
                f" {item.delta_bic:,.0f}",
                va="center",
                fontsize=7.5,
            )

    labels = [MODEL_LABELS[model.model_id] for model in models]
    for row in range(2):
        axes[row, 0].set_yticks(y, labels)
        axes[row, 0].invert_yaxis()
        for axis in axes[row]:
            axis.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.8)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Model")
    axes[1, 0].set_ylabel("Model")
    fig.suptitle(
        "Predict-single bias ablation: selected-basin accuracy and best-seed BIC",
        fontsize=14,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def print_markdown_tables(
    summaries: list[ModelDatasetSummary],
    models: tuple[fits.BiasAblationStructure, ...],
    datasets: tuple[str, ...],
) -> None:
    by_key = {(item.model_id, item.dataset): item for item in summaries}
    print("\nBIAS_ABLATION_MARKDOWN_TABLES", flush=True)
    for dataset in datasets:
        print(f"\n### {DATASET_LABELS.get(dataset, dataset)}", flush=True)
        print(
            "| Model | Selected | Accuracy | Best NLL | k | BIC | Delta BIC |",
            flush=True,
        )
        print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
        for model in models:
            item = by_key[(model.model_id, dataset)]
            print(
                f"| {MODEL_LABELS[model.model_id]} | {item.selected_count}/200 | "
                f"{item.accuracy_mean:.4f} +/- {item.accuracy_std:.4f} | "
                f"{-item.best_log_likelihood:.2f} | {item.n_parameters} | "
                f"{item.bic:.2f} | {item.delta_bic:.2f} |",
                flush=True,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=fits.EXPERIMENT_DIR / "figs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    if args.expected_count < 1:
        raise ValueError("--expected-count must be >= 1.")
    models = fits.parse_models(args.models)
    datasets = analysis.parse_datasets(args.datasets)
    summaries: list[ModelDatasetSummary] = []

    with tempfile.TemporaryDirectory(prefix="bias_ablation_figs_") as temp_dir:
        staging_root = Path(temp_dir)
        for index, structure in enumerate(models, start=1):
            print(
                f"[{index}/{len(models)}] Loading and plotting {structure.model_id}...",
                flush=True,
            )
            ranked, selected, top_counts = _load_model(
                structure,
                datasets,
                args.expected_count,
                args.workers,
            )
            for dataset in datasets:
                print(
                    f"  {dataset}: selected={top_counts[dataset]}/"
                    f"{len(ranked[dataset])}",
                    flush=True,
                )
                summaries.append(
                    summarize_model_dataset(
                        structure.model_id,
                        dataset,
                        ranked[dataset],
                        selected[dataset],
                    )
                )
            _plot_model_diagnostics(
                ranked,
                selected,
                top_counts,
                staging_root / structure.model_id,
                args.workers,
            )

        labels = tuple(MODEL_LABELS[model.model_id] for model in models)
        for filename in DIAGNOSTIC_FILENAMES:
            combine_labeled_rows(
                tuple(staging_root / model.model_id / filename for model in models),
                labels,
                args.output_dir / filename,
            )

    summaries = add_delta_bic(summaries, datasets)
    plot_accuracy_bic_comparison(
        summaries,
        models,
        datasets,
        args.output_dir / SUMMARY_OUTPUT_FILENAME,
    )
    print_markdown_tables(summaries, models, datasets)
    print(f"Wrote {len(DIAGNOSTIC_FILENAMES) + 1} comparison figures to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
