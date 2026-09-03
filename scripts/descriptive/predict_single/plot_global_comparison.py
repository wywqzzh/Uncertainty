#!/usr/bin/env python
"""Plot global comparisons across registered predict-single models."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive.predict_single import model_registry  # noqa: E402
from scripts.descriptive.predict_single import plot_group_comparison as shared  # noqa: E402
from scripts.descriptive.predict_single import result_structure  # noqa: E402


EXPERIMENT_ROOT = result_structure.EXPERIMENT_ROOT
OUTPUT_PATH = (
    EXPERIMENT_ROOT
    / "figs"
    / "comparison"
    / "accuracy_bic_all_models.png"
)
DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = model_registry.DATASET_LABELS
GROUP_LABELS = model_registry.GROUP_LABELS
MODEL_LABELS = model_registry.BIAS_LABELS
GROUP_COLORS = model_registry.GROUP_COLORS
INK = "#263238"
GRID = "#D9DEE2"


def model_entries() -> tuple[model_registry.ModelConfig, ...]:
    return model_registry.model_entries()


def load_entry_summaries(
    entry: model_registry.ModelConfig,
    datasets: tuple[str, ...],
    workers: int,
) -> list[shared.ModelDatasetSummary]:
    paths = analysis.discover_result_paths(entry.data_dir, datasets, None)
    ranked = analysis.load_all_rank_scores(paths, workers)
    analysis.validate_fixed_main_flow(ranked)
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
    analysis.validate_fixed_main_flow(selected)
    return [
        shared.summarize_model_dataset(
            entry.key,
            dataset,
            ranked[dataset],
            selected[dataset],
        )
        for dataset in datasets
    ]


def plot_all_models(
    summaries: list[shared.ModelDatasetSummary],
    entries: tuple[model_registry.ModelConfig, ...],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    by_key = {(item.model_id, item.dataset): item for item in summaries}
    y = np.arange(len(entries), dtype=np.float64)
    colors = [GROUP_COLORS[entry.group_id] for entry in entries]
    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(5.5 * len(datasets), 15.5),
        sharey="row",
        squeeze=False,
        constrained_layout=True,
    )
    group_boundaries = np.flatnonzero(
        np.asarray([entry.group_id for entry in entries[:-1]])
        != np.asarray([entry.group_id for entry in entries[1:]])
    ) + 0.5

    for column, dataset in enumerate(datasets):
        rows = [by_key[(entry.key, dataset)] for entry in entries]
        accuracy = np.asarray([item.accuracy_mean for item in rows])
        accuracy_std = np.asarray([item.accuracy_std for item in rows])
        delta_bic = np.asarray([item.delta_bic for item in rows])

        axes[0, column].barh(
            y,
            accuracy,
            xerr=accuracy_std,
            color=colors,
            error_kw={"ecolor": INK, "capsize": 2.0, "elinewidth": 0.8},
        )
        axes[0, column].set_xlim(0.0, 1.0)
        axes[0, column].set_xlabel("Top-1 accuracy (mean +/- SD)")
        axes[0, column].set_title(DATASET_LABELS.get(dataset, dataset))

        axes[1, column].barh(y, delta_bic, color=colors)
        axes[1, column].axvline(0.0, color=INK, linewidth=0.8)
        axes[1, column].set_xlabel("Delta BIC from all-model dataset best")

        for row_index, item in enumerate(rows):
            axes[0, column].text(
                min(item.accuracy_mean + item.accuracy_std + 0.012, 0.965),
                row_index,
                f"{item.accuracy_mean:.3f}",
                va="center",
                fontsize=6.8,
            )
            axes[1, column].text(
                item.delta_bic,
                row_index,
                f" {item.delta_bic:,.0f}",
                va="center",
                fontsize=6.8,
            )
        for boundary in group_boundaries:
            axes[0, column].axhline(boundary, color=INK, linewidth=0.7, alpha=0.55)
            axes[1, column].axhline(boundary, color=INK, linewidth=0.7, alpha=0.55)

    labels = [entry.label for entry in entries]
    for row in range(2):
        axes[row, 0].set_yticks(y, labels)
        axes[row, 0].invert_yaxis()
        for axis in axes[row]:
            axis.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.8)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Model")
    axes[1, 0].set_ylabel("Model")
    fig.suptitle(
        "Predict-single models: selected-basin accuracy and best-seed BIC",
        fontsize=14,
        y=1.01,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument(
        "--workers", type=int, default=min(64, max(1, os.cpu_count() or 1))
    )
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    datasets = analysis.parse_datasets(args.datasets)
    entries = model_entries()
    summaries: list[shared.ModelDatasetSummary] = []
    for index, entry in enumerate(entries, start=1):
        print(f"[{index}/{len(entries)}] {entry.key}", flush=True)
        entry_summaries = load_entry_summaries(entry, datasets, args.workers)
        summaries.extend(entry_summaries)
        for item in entry_summaries:
            print(
                f"  {item.dataset}: selected={item.selected_count} "
                f"accuracy={item.accuracy_mean:.6f} BIC={item.bic:.3f}",
                flush=True,
            )
    summaries = shared.add_delta_bic(summaries, datasets)
    output = plot_all_models(summaries, entries, datasets, args.output_path)
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
