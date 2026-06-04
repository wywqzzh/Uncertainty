# -*- coding: utf-8 -*-
"""Plotting helpers for fixation sequence similarity diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SOURCE_ORDER = (
    "fitted_agent",
    "random_length_matched",
    "optimal_expected_value",
    "optimal_prob_best",
    "optimal_risk_adjusted",
    "optimal_soft_risk_adjusted",
)

SOURCE_LABELS = {
    "fitted_agent": "Fitted agent",
    "random_length_matched": "Random length matched",
    "optimal_expected_value": "Optimal expected value",
    "optimal_prob_best": "Optimal prob best",
    "optimal_risk_adjusted": "Optimal risk adjusted",
    "optimal_soft_risk_adjusted": "Optimal soft risk adjusted",
}

SOURCE_COLORS = {
    "fitted_agent": "#ff6269",
    "random_length_matched": "#8a8f98",
    "optimal_expected_value": "#4f7bd1",
    "optimal_prob_best": "#7b61ff",
    "optimal_risk_adjusted": "#2f9e44",
    "optimal_soft_risk_adjusted": "#f59f00",
}

METRIC_LABELS = {
    "unique_jaccard": "Unique Node Jaccard",
    "multiset_overlap": "Multiset Overlap",
    "lcs_similarity": "LCS Similarity",
}


def _ordered_sources(records: pd.DataFrame) -> list[str]:
    present = [str(source) for source in dict.fromkeys(records["source"])]
    ordered = [source for source in SOURCE_ORDER if source in present]
    ordered.extend(source for source in present if source not in ordered)
    return ordered


def _source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, source.replace("_", " ").title())


def _plot_metric_axis(
    ax: plt.Axes,
    dataset_records: pd.DataFrame,
    *,
    metric: str,
    sources: list[str],
    show_xlabel: bool,
) -> None:
    data = [
        np.asarray(dataset_records.loc[dataset_records["source"] == source, metric], dtype=np.float64)
        for source in sources
    ]
    data = [values[np.isfinite(values)] for values in data]
    if not any(values.size for values in data):
        raise ValueError(f"No finite values for metric {metric!r}.")

    positions = np.arange(1, len(sources) + 1, dtype=np.float64)
    violin = ax.violinplot(
        data,
        positions=positions,
        widths=0.72,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, source in zip(violin["bodies"], sources):
        body.set_facecolor(SOURCE_COLORS.get(source, "#8a8f98"))
        body.set_edgecolor("#333333")
        body.set_alpha(0.42)
        body.set_linewidth(0.8)

    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.24,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#111111", "linewidth": 1.8},
        whiskerprops={"color": "#444444", "linewidth": 1.0},
        capprops={"color": "#444444", "linewidth": 1.0},
    )
    for patch, source in zip(box["boxes"], sources):
        patch.set_facecolor(SOURCE_COLORS.get(source, "#8a8f98"))
        patch.set_edgecolor("#222222")
        patch.set_alpha(0.72)

    means = [float(np.mean(values)) if values.size else np.nan for values in data]
    ax.scatter(
        positions,
        means,
        marker="D",
        s=42,
        color="#111111",
        zorder=4,
        label="Mean",
    )
    for x_pos, mean, values in zip(positions, means, data):
        if not np.isfinite(mean):
            continue
        ax.text(
            x_pos,
            min(1.03, mean + 0.045),
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="#111111",
            fontweight="bold",
        )
        ax.text(
            x_pos,
            -0.115,
            f"n={values.size}",
            ha="center",
            va="top",
            fontsize=8.0,
            color="#555555",
        )

    metric_label = METRIC_LABELS.get(metric, metric.replace("_", " ").title())
    ax.set_title(metric_label, fontsize=12, fontweight="bold")
    ax.set_ylabel("Similarity")
    ax.set_ylim(-0.16, 1.08)
    ax.set_xticks(positions)
    if show_xlabel:
        ax.set_xticklabels([_source_label(source) for source in sources], rotation=20, ha="right")
    else:
        ax.set_xticklabels([])
    ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axhline(0.0, color="#8a8f98", linewidth=0.8, alpha=0.6)
    ax.axhline(1.0, color="#8a8f98", linewidth=0.8, linestyle="--", alpha=0.6)


def _dataset_records_for_metrics(
    records: pd.DataFrame,
    *,
    dataset: str,
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    required = {"dataset", "source", "trial_uid", *metrics}
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(f"records is missing required columns: {missing}")
    dataset_records = records.loc[records["dataset"] == dataset].copy()
    if dataset_records.empty:
        raise ValueError(f"No sequence similarity records for dataset {dataset!r}.")
    return dataset_records


def plot_sequence_similarity_metric(
    records: pd.DataFrame,
    *,
    dataset: str,
    metric: str,
    output_path: str | Path,
    title_suffix: str = "sampled_mean_n50",
    show: bool = False,
) -> Path:
    """Plot one trial-level sequence similarity metric for one dataset."""
    dataset_records = _dataset_records_for_metrics(records, dataset=dataset, metrics=(metric,))
    sources = _ordered_sources(dataset_records)

    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    _plot_metric_axis(ax, dataset_records, metric=metric, sources=sources, show_xlabel=True)
    metric_label = METRIC_LABELS.get(metric, metric.replace("_", " ").title())
    suffix = f" - {title_suffix}" if title_suffix else ""
    ax.set_title(f"{dataset}: {metric_label}{suffix}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Similarity to real monkey sequence")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    saved_path = Path(output_path)
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saved_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    return saved_path


def plot_sequence_similarity_panel(
    records: pd.DataFrame,
    *,
    dataset: str,
    metrics: tuple[str, ...],
    output_path: str | Path,
    title_suffix: str = "sampled_mean_n50",
    show: bool = False,
) -> Path:
    """Plot several sequence similarity metrics in one vertical panel."""
    dataset_records = _dataset_records_for_metrics(records, dataset=dataset, metrics=metrics)
    sources = _ordered_sources(dataset_records)
    fig_height = max(4.2 * len(metrics), 6.0)
    fig, axes = plt.subplots(nrows=len(metrics), ncols=1, figsize=(11.2, fig_height), sharex=True)
    if len(metrics) == 1:
        axes = np.asarray([axes])
    for index, metric in enumerate(metrics):
        _plot_metric_axis(
            axes[index],
            dataset_records,
            metric=metric,
            sources=sources,
            show_xlabel=index == len(metrics) - 1,
        )
    suffix = f" - {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"{dataset}: Fixation Sequence Similarity{suffix}",
        fontsize=15,
        fontweight="bold",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, frameon=False, loc="upper right")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))

    saved_path = Path(output_path)
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saved_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    return saved_path


__all__ = [
    "METRIC_LABELS",
    "SOURCE_COLORS",
    "SOURCE_LABELS",
    "SOURCE_ORDER",
    "plot_sequence_similarity_metric",
    "plot_sequence_similarity_panel",
]
