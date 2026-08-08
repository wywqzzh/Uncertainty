#!/usr/bin/env python
"""Plot three-model diagnostics for each predict-single policy experiment."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import combine_exploration_family_figures as combine  # noqa: E402
from scripts.descriptive import fit_predict_single_policy_bias_experiments as fits  # noqa: E402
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
    "no_side": "Without side",
    "no_switch": "Without switch",
    "no_side_switch": "Without side & switch",
}
GROUP_LABELS = {
    "direct_forget": "Direct policy with forgetting",
    "lookahead": "Reward Lookahead without forgetting",
    "lookahead_forget": "Reward Lookahead with forgetting",
    "lookahead_confidence": "Confidence Lookahead without forgetting",
    "lookahead_confidence_forget": "Confidence Lookahead with forgetting",
}
COLORS = ("#C58A1A", "#4E8A71", "#3F8C95")
INK = "#263238"
GRID = "#D9DEE2"


def _load_variant(
    group: fits.PolicyGroup,
    variant: fits.BiasVariant,
    datasets: tuple[str, ...],
    workers: int,
) -> tuple[
    dict[str, list[analysis.FitScore]],
    dict[str, list[analysis.FitScore]],
    dict[str, int],
]:
    result_dir = fits.result_dir(group, variant)
    ranked = analysis.load_catalog_rank_scores(result_dir, datasets)
    if ranked is None:
        paths = analysis.discover_result_paths(
            result_dir,
            datasets,
            None,
        )
        counts = {dataset: len(dataset_paths) for dataset, dataset_paths in paths.items()}
        ranked = analysis.load_all_rank_scores(paths, workers)
    else:
        counts = {dataset: len(ranked[dataset]) for dataset in datasets}
    for dataset, count in counts.items():
        if count not in (fits.INITIAL_SEEDS, fits.EXPANDED_SEEDS):
            raise ValueError(
                f"Expected 100 or 200 results for {group.group_id}/"
                f"{variant.model_id}/{dataset}, found {count}."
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


def plot_group_overview(
    summaries: list[shared.ModelDatasetSummary],
    totals: dict[tuple[str, str], int],
    group: fits.PolicyGroup,
    variants: tuple[fits.BiasVariant, ...],
    datasets: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    by_key = {(item.model_id, item.dataset): item for item in summaries}
    y = np.arange(len(variants), dtype=np.float64)
    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(5.2 * len(datasets), 5.8),
        sharey="row",
        squeeze=False,
        constrained_layout=True,
    )
    for column, dataset in enumerate(datasets):
        rows = [by_key[(variant.model_id, dataset)] for variant in variants]
        accuracy = np.asarray([item.accuracy_mean for item in rows])
        accuracy_std = np.asarray([item.accuracy_std for item in rows])
        delta_bic = np.asarray([item.delta_bic for item in rows])
        axes[0, column].barh(
            y,
            accuracy,
            xerr=accuracy_std,
            color=COLORS,
            error_kw={"ecolor": INK, "capsize": 2.5, "elinewidth": 0.9},
        )
        axes[0, column].set_xlim(0.0, 1.0)
        axes[0, column].set_xlabel("Top-1 accuracy (mean +/- SD)")
        axes[0, column].set_title(DATASET_LABELS.get(dataset, dataset))
        axes[1, column].barh(y, delta_bic, color=COLORS)
        axes[1, column].axvline(0.0, color=INK, linewidth=0.8)
        axes[1, column].set_xlabel("Delta BIC within group")
        for row_index, item in enumerate(rows):
            total = totals[(item.model_id, dataset)]
            axes[0, column].text(
                min(item.accuracy_mean + item.accuracy_std + 0.012, 0.96),
                row_index,
                f"{item.accuracy_mean:.3f} (n={item.selected_count}/{total})",
                va="center",
                fontsize=7.3,
            )
            axes[1, column].text(
                item.delta_bic,
                row_index,
                f" {item.delta_bic:,.0f}",
                va="center",
                fontsize=7.5,
            )
    labels = [MODEL_LABELS[variant.model_id] for variant in variants]
    for row in range(2):
        axes[row, 0].set_yticks(y, labels)
        axes[row, 0].invert_yaxis()
        for axis in axes[row]:
            axis.grid(axis="x", color=GRID, linewidth=0.6, alpha=0.8)
            axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Bias model")
    axes[1, 0].set_ylabel("Bias model")
    fig.suptitle(GROUP_LABELS[group.group_id], fontsize=14)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_group(
    group: fits.PolicyGroup,
    variants: tuple[fits.BiasVariant, ...],
    datasets: tuple[str, ...],
    workers: int,
) -> tuple[Path, ...]:
    output_dir = fits.EXPERIMENT_ROOT / group.group_id / "figs"
    summaries: list[shared.ModelDatasetSummary] = []
    totals: dict[tuple[str, str], int] = {}
    with tempfile.TemporaryDirectory(
        prefix=f"{group.group_id}_figs_"
    ) as temp_dir:
        staging_root = Path(temp_dir)
        for index, variant in enumerate(variants, start=1):
            print(
                f"[{group.group_id} {index}/{len(variants)}] {variant.model_id}",
                flush=True,
            )
            ranked, selected, top_counts = _load_variant(
                group, variant, datasets, workers
            )
            for dataset in datasets:
                totals[(variant.model_id, dataset)] = len(ranked[dataset])
                print(
                    f"  {dataset}: selected={top_counts[dataset]}/"
                    f"{len(ranked[dataset])}",
                    flush=True,
                )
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
                staging_root / variant.model_id,
                workers,
            )
        labels = tuple(MODEL_LABELS[variant.model_id] for variant in variants)
        outputs = tuple(
            combine.combine_labeled_rows(
                tuple(staging_root / variant.model_id / filename for variant in variants),
                labels,
                output_dir / filename,
            )
            for filename in shared.DIAGNOSTIC_FILENAMES
        )

    summaries = shared.add_delta_bic(summaries, datasets)
    overview = plot_group_overview(
        summaries,
        totals,
        group,
        variants,
        datasets,
        output_dir / shared.SUMMARY_OUTPUT_FILENAME,
    )
    print(f"\n{GROUP_LABELS[group.group_id]}")
    by_key = {(item.model_id, item.dataset): item for item in summaries}
    for dataset in datasets:
        print(f"  {dataset}")
        for variant in variants:
            item = by_key[(variant.model_id, dataset)]
            print(
                f"    {variant.model_id}: selected={item.selected_count}/"
                f"{totals[(variant.model_id, dataset)]} "
                f"accuracy={item.accuracy_mean:.6f}+/-{item.accuracy_std:.6f} "
                f"BIC={item.bic:.3f} delta_BIC={item.delta_bic:.3f}",
                flush=True,
            )
    return (*outputs, overview)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default="all")
    parser.add_argument("--variants", default="all")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument(
        "--workers", type=int, default=min(64, max(1, os.cpu_count() or 1))
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    groups = fits.parse_groups(args.groups)
    variants = fits.parse_variants(args.variants)
    datasets = analysis.parse_datasets(args.datasets)
    for group in groups:
        outputs = plot_group(group, variants, datasets, args.workers)
        print(f"Wrote {len(outputs)} figures to {outputs[0].parent}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
