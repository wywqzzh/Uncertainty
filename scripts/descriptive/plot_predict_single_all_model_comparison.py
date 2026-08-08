#!/usr/bin/env python
"""Compare accuracy and BIC across all predict-single model experiments."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_predict_single_bias_ablation as ablation_fits  # noqa: E402
from scripts.descriptive import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive import plot_predict_single_bias_ablation as shared  # noqa: E402


EXPERIMENT_ROOT = PROJECT_ROOT / "exploration" / "02_predict_single"
OUTPUT_PATH = (
    EXPERIMENT_ROOT
    / "figs"
    / "exploration_accuracy_bic_comparison_all_models.png"
)
DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
GROUP_LABELS = {
    "direct": "Direct",
    "direct_forget": "Direct + forgetting",
    "direct_forget_fixed_beta_u": "Direct + forgetting, fixed beta_u",
    "lookahead": "Reward Lookahead",
    "lookahead_forget": "Reward Lookahead + forgetting",
    "lookahead_confidence": "Confidence Lookahead",
    "lookahead_confidence_forget": "Confidence Lookahead + forgetting",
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
GROUP_COLORS = {
    "direct": "#315E7D",
    "direct_forget": "#C58A1A",
    "direct_forget_fixed_beta_u": "#8A6818",
    "lookahead": "#3F8C95",
    "lookahead_forget": "#A35D5D",
    "lookahead_confidence": "#6E5A9C",
    "lookahead_confidence_forget": "#9B4E78",
}
INK = "#263238"
GRID = "#D9DEE2"


@dataclass(frozen=True)
class ModelEntry:
    group_id: str
    model_id: str
    data_dir: Path
    allowed_counts: tuple[int, ...]

    @property
    def key(self) -> str:
        return f"{self.group_id}:{self.model_id}"

    @property
    def label(self) -> str:
        return f"{GROUP_LABELS[self.group_id]} | {MODEL_LABELS[self.model_id]}"


def model_entries() -> tuple[ModelEntry, ...]:
    entries = tuple(
        ModelEntry(
            "direct",
            structure.model_id,
            ablation_fits.result_dir(structure),
            (200,),
        )
        for structure in ablation_fits.STRUCTURES
    )
    entries += tuple(
        ModelEntry(
            "direct_forget",
            model_id,
            EXPERIMENT_ROOT / "direct_forget" / "data" / model_id,
            (100, 200),
        )
        for model_id in ("no_side", "no_switch", "no_side_switch")
    )
    entries += tuple(
        ModelEntry(
            "direct_forget_fixed_beta_u",
            model_id,
            EXPERIMENT_ROOT
            / "direct_forget_fixed_beta_u"
            / "data"
            / model_id,
            (100, 200),
        )
        for model_id in ("all5", "no_side", "no_switch", "no_side_switch")
    )
    for group_id in (
        "lookahead",
        "lookahead_forget",
        "lookahead_confidence",
        "lookahead_confidence_forget",
    ):
        entries += tuple(
            ModelEntry(
                group_id,
                model_id,
                EXPERIMENT_ROOT / group_id / "data" / model_id,
                (100, 200),
            )
            for model_id in ("no_side", "no_switch", "no_side_switch")
        )
    return entries


def load_entry_summaries(
    entry: ModelEntry,
    datasets: tuple[str, ...],
    workers: int,
) -> list[shared.ModelDatasetSummary]:
    ranked = analysis.load_catalog_rank_scores(entry.data_dir, datasets)
    if ranked is None:
        paths = analysis.discover_result_paths(entry.data_dir, datasets, None)
        counts = {dataset: len(dataset_paths) for dataset, dataset_paths in paths.items()}
        ranked = analysis.load_all_rank_scores(paths, workers)
    else:
        counts = {dataset: len(ranked[dataset]) for dataset in datasets}
    for dataset, count in counts.items():
        if count not in entry.allowed_counts:
            raise ValueError(
                f"Expected {entry.allowed_counts} results for {entry.key}/{dataset}, "
                f"found {count}."
            )
    analysis.validate_score_update_mode(ranked, "single")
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
    entries: tuple[ModelEntry, ...],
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
