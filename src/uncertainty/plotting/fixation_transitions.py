# -*- coding: utf-8 -*-
"""Plotting helpers for fixation transition metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uncertainty.analysis.fixation_transitions import TRANSITION_TYPE_ORDER


def plot_transition_type_comparison(
    comparison: pd.DataFrame,
    *,
    output_path: str | Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot real-vs-simulated transition-type percentages for each dataset.

    The input is the wide comparison table returned by
    ``compare_transition_type_summaries``. One subplot is drawn per dataset, and
    each subplot shows paired bars for real and simulated percentages.
    """
    required = {
        "dataset",
        "transition_type",
        "percentage_real",
        "percentage_simulated",
    }
    missing = sorted(required.difference(comparison.columns))
    if missing:
        raise ValueError(f"comparison is missing required columns: {missing}")
    if comparison.empty:
        raise ValueError("comparison must not be empty.")

    datasets = list(dict.fromkeys(str(item) for item in comparison["dataset"]))
    n_datasets = len(datasets)
    fig_height = max(3.2, 2.75 * n_datasets)
    fig, axes = plt.subplots(
        nrows=n_datasets,
        ncols=1,
        figsize=(10.0, fig_height),
        squeeze=False,
        sharey=True,
    )
    max_percentage = float(
        max(
            comparison["percentage_real"].max(),
            comparison["percentage_simulated"].max(),
            1.0,
        )
    )
    y_max = min(100.0, max(40.0, max_percentage * 1.18))
    x = np.arange(len(TRANSITION_TYPE_ORDER), dtype=np.float64)
    width = 0.36
    colors = {"real": "#45c6bd", "simulated": "#ff6269"}

    for ax, dataset in zip(axes[:, 0], datasets, strict=True):
        subset = comparison.loc[comparison["dataset"] == dataset].set_index("transition_type")
        real_values = np.asarray(
            [subset.loc[name, "percentage_real"] if name in subset.index else 0.0 for name in TRANSITION_TYPE_ORDER],
            dtype=np.float64,
        )
        simulated_values = np.asarray(
            [
                subset.loc[name, "percentage_simulated"] if name in subset.index else 0.0
                for name in TRANSITION_TYPE_ORDER
            ],
            dtype=np.float64,
        )
        ax.bar(x - width / 2.0, real_values, width=width, color=colors["real"], label="Real")
        ax.bar(
            x + width / 2.0,
            simulated_values,
            width=width,
            color=colors["simulated"],
            label="Simulated",
        )
        for x_pos, value in zip(x - width / 2.0, real_values, strict=True):
            ax.text(x_pos, value + 0.8, f"{value:.1f}", ha="center", va="bottom", fontsize=8, color="black")
        for x_pos, value in zip(x + width / 2.0, simulated_values, strict=True):
            ax.text(x_pos, value + 0.8, f"{value:.1f}", ha="center", va="bottom", fontsize=8, color="black")

        ax.set_title(dataset, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0.0, y_max)
        ax.set_xticks(x, labels=TRANSITION_TYPE_ORDER, rotation=25, ha="right")
        ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle("Fixation Transition Types: Real vs Simulated", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    saved_path = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return saved_path


def plot_transition_type_source_comparison(
    long_summary: pd.DataFrame,
    *,
    source_order: tuple[str, ...] = ("real", "fitted_agent", "optimal_agent"),
    source_labels: dict[str, str] | None = None,
    output_path: str | Path | None = None,
    show: bool = False,
    title: str = "Fixation Transition Types",
) -> Path | None:
    """Plot transition-type percentages for multiple behavioral sources.

    ``long_summary`` should contain one row per dataset/source/transition_type,
    with ``percentage`` already computed by ``summarize_transition_types``.
    """
    required = {"dataset", "source", "transition_type", "percentage"}
    missing = sorted(required.difference(long_summary.columns))
    if missing:
        raise ValueError(f"long_summary is missing required columns: {missing}")
    if long_summary.empty:
        raise ValueError("long_summary must not be empty.")

    labels = {
        "real": "Real",
        "fitted_agent": "Fitted agent",
        "optimal_agent": "Optimal agent",
        "optimal_expected_value": "Optimal expected value",
        "optimal_prob_best": "Optimal prob best",
        "optimal_risk_adjusted": "Optimal risk adjusted",
        "optimal_soft_risk_adjusted": "Optimal soft risk adjusted",
    }
    if source_labels:
        labels.update(source_labels)
    colors = {
        "real": "#45c6bd",
        "fitted_agent": "#ff6269",
        "optimal_agent": "#4f7bd1",
        "optimal_expected_value": "#4f7bd1",
        "optimal_prob_best": "#7b61ff",
        "optimal_risk_adjusted": "#2f9e44",
        "optimal_soft_risk_adjusted": "#f59f00",
    }

    datasets = list(dict.fromkeys(str(item) for item in long_summary["dataset"]))
    n_datasets = len(datasets)
    n_sources = len(source_order)
    fig_height = max(3.2, 2.85 * n_datasets)
    fig_width = max(11.0, 1.55 * len(TRANSITION_TYPE_ORDER) + 0.72 * n_sources)
    fig, axes = plt.subplots(
        nrows=n_datasets,
        ncols=1,
        figsize=(fig_width, fig_height),
        squeeze=False,
        sharey=True,
    )
    max_percentage = float(max(long_summary["percentage"].max(), 1.0))
    y_max = min(100.0, max(40.0, max_percentage * 1.22))
    x = np.arange(len(TRANSITION_TYPE_ORDER), dtype=np.float64)
    total_width = 0.78
    bar_width = total_width / max(n_sources, 1)
    offsets = (np.arange(n_sources, dtype=np.float64) - (n_sources - 1) / 2.0) * bar_width

    for ax, dataset in zip(axes[:, 0], datasets, strict=True):
        dataset_summary = long_summary.loc[long_summary["dataset"] == dataset]
        for source_idx, source in enumerate(source_order):
            subset = dataset_summary.loc[dataset_summary["source"] == source].set_index("transition_type")
            values = np.asarray(
                [
                    subset.loc[name, "percentage"] if name in subset.index else 0.0
                    for name in TRANSITION_TYPE_ORDER
                ],
                dtype=np.float64,
            )
            x_pos = x + offsets[source_idx]
            ax.bar(
                x_pos,
                values,
                width=bar_width * 0.92,
                color=colors.get(source, "#8a8f98"),
                label=labels.get(source, source),
                alpha=0.84,
            )
            for xpos, value in zip(x_pos, values, strict=True):
                ax.text(
                    xpos,
                    value + 0.7,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="black",
                    rotation=0,
                )

        ax.set_title(dataset, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0.0, y_max)
        ax.set_xticks(x, labels=TRANSITION_TYPE_ORDER, rotation=25, ha="right")
        ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        ncols=1,
        fontsize=8,
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 0.86, 0.96))

    saved_path = None
    if output_path is not None:
        saved_path = Path(output_path)
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return saved_path


__all__ = [
    "plot_transition_type_comparison",
    "plot_transition_type_source_comparison",
]
