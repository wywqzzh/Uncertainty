# -*- coding: utf-8 -*-
"""Plotting helpers for fixation strategy diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SOURCE_ORDER = (
    "real",
    "fitted_agent",
    "optimal_expected_value",
    "optimal_prob_best",
    "optimal_risk_adjusted",
    "optimal_soft_risk_adjusted",
)

SOURCE_LABELS = {
    "real": "Real",
    "fitted_agent": "Fitted agent",
    "optimal_expected_value": "Optimal expected value",
    "optimal_prob_best": "Optimal prob best",
    "optimal_risk_adjusted": "Optimal risk adjusted",
    "optimal_soft_risk_adjusted": "Optimal soft risk adjusted",
}

SOURCE_COLORS = {
    "real": "#45c6bd",
    "fitted_agent": "#ff6269",
    "optimal_expected_value": "#4f7bd1",
    "optimal_prob_best": "#7b61ff",
    "optimal_risk_adjusted": "#2f9e44",
    "optimal_soft_risk_adjusted": "#f59f00",
}

SOURCE_MARKERS = {
    "real": "o",
    "fitted_agent": "o",
    "optimal_expected_value": "s",
    "optimal_prob_best": "^",
    "optimal_risk_adjusted": "D",
    "optimal_soft_risk_adjusted": "v",
}

SERIES_ALPHA = 0.76
FIXED_GAP_LABELS = ("0-1", "1-2", "2-3", "3-4", "4+")


def _ordered_sources(df: pd.DataFrame) -> list[str]:
    present = [str(item) for item in dict.fromkeys(df["source"])]
    ordered = [source for source in SOURCE_ORDER if source in present]
    ordered.extend(source for source in present if source not in ordered)
    return ordered


def _source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, source.replace("_", " ").title())


def _plot_step_metric(
    ax: plt.Axes,
    summary: pd.DataFrame,
    *,
    sources: list[str],
    title: str,
    ylabel: str,
    y_min: float | None = None,
    y_max: float | None = None,
    baseline: float | None = None,
) -> None:
    for source in sources:
        source_summary = (
            summary.loc[summary["source"] == source]
            .sort_values("step")
            .reset_index(drop=True)
        )
        if source_summary.empty:
            continue
        x = np.asarray(source_summary["step"], dtype=np.float64)
        y = np.asarray(source_summary["mean"], dtype=np.float64)
        se = np.asarray(source_summary["se"], dtype=np.float64)
        mask = np.isfinite(y)
        if not np.any(mask):
            continue
        ax.errorbar(
            x[mask],
            y[mask],
            yerr=se[mask],
            marker=SOURCE_MARKERS.get(source, "o"),
            markersize=4.5,
            linewidth=1.8,
            capsize=2.5,
            color=SOURCE_COLORS.get(source, "#8a8f98"),
            label=_source_label(source),
            alpha=SERIES_ALPHA,
        )
    if baseline is not None:
        ax.axhline(baseline, color="#8a8f98", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Fixation step")
    ax.set_ylabel(ylabel)
    if y_min is not None or y_max is not None:
        ax.set_ylim(y_min, y_max)
    ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_disambiguation(
    ax: plt.Axes,
    summary: pd.DataFrame,
    *,
    sources: list[str],
    title: str,
    xlabel: str,
) -> None:
    bins = [name for name in FIXED_GAP_LABELS if name in set(summary["path_gap_bin"])]
    if not bins:
        bins = list(dict.fromkeys(str(item) for item in summary["path_gap_bin"]))
    x = np.arange(len(bins), dtype=np.float64)
    n_sources = max(len(sources), 1)
    total_width = 0.82
    width = total_width / n_sources
    offsets = (np.arange(n_sources, dtype=np.float64) - (n_sources - 1) / 2.0) * width

    for source_idx, source in enumerate(sources):
        source_summary = summary.loc[summary["source"] == source].set_index("path_gap_bin")
        value_column = "p_fixation" if "p_fixation" in source_summary.columns else "p_discriminative"
        values = np.asarray(
            [source_summary.loc[name, value_column] if name in source_summary.index else np.nan for name in bins],
            dtype=np.float64,
        )
        se = np.asarray(
            [source_summary.loc[name, "se"] if name in source_summary.index else np.nan for name in bins],
            dtype=np.float64,
        )
        xpos = x + offsets[source_idx]
        valid = np.isfinite(values)
        if not np.any(valid):
            continue
        ax.bar(
            xpos[valid],
            values[valid],
            yerr=np.nan_to_num(se[valid], nan=0.0),
            width=width * 0.9,
            color=SOURCE_COLORS.get(source, "#8a8f98"),
            alpha=0.82,
            label=_source_label(source),
            capsize=2.0,
        )
    ax.axhline(0.5, color="#8a8f98", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("P(fixate node on either path)")
    ax.set_xticks(x, labels=bins)
    ax.set_ylim(-0.04, 1.04)
    ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_fixation_strategy_diagnostics(
    *,
    value_summary: pd.DataFrame,
    uncertainty_summary: pd.DataFrame,
    disambiguation_summary: pd.DataFrame,
    reward_disambiguation_summary: pd.DataFrame,
    dataset: str,
    output_path: str | Path | None = None,
    title_suffix: str = "",
    show: bool = False,
) -> Path | None:
    """Draw the core fixation-strategy diagnostics for one dataset."""
    dataset_value = value_summary.loc[value_summary["dataset"] == dataset]
    dataset_uncertainty = uncertainty_summary.loc[uncertainty_summary["dataset"] == dataset]
    dataset_disambiguation = disambiguation_summary.loc[disambiguation_summary["dataset"] == dataset]
    dataset_reward_disambiguation = reward_disambiguation_summary.loc[
        reward_disambiguation_summary["dataset"] == dataset
    ]
    if (
        dataset_value.empty
        or dataset_uncertainty.empty
        or dataset_disambiguation.empty
        or dataset_reward_disambiguation.empty
    ):
        raise ValueError(f"No complete strategy summaries for dataset {dataset!r}.")

    sources = _ordered_sources(dataset_value)
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(13.6, 9.2))
    _plot_step_metric(
        axes[0, 0],
        dataset_value,
        sources=sources,
        title="Chosen Node Value",
        ylabel="Chosen node reward value",
        y_min=0.7,
        y_max=6.3,
    )
    finite_sigma = np.asarray(dataset_uncertainty["mean"], dtype=np.float64)
    finite_sigma = finite_sigma[np.isfinite(finite_sigma)]
    sigma_upper = float(np.max(finite_sigma) * 1.12) if finite_sigma.size else 1.0
    _plot_step_metric(
        axes[0, 1],
        dataset_uncertainty,
        sources=sources,
        title="Chosen Node Uncertainty",
        ylabel="Chosen node belief sigma",
        y_min=0.0,
        y_max=max(1.0, sigma_upper),
    )
    _plot_disambiguation(
        axes[1, 0],
        dataset_disambiguation,
        sources=sources,
        title="Belief Top-2 Path Fixation",
        xlabel="Belief top-1/top-2 path gap",
    )
    _plot_disambiguation(
        axes[1, 1],
        dataset_reward_disambiguation,
        sources=sources,
        title="Reward Top-2 Path Fixation",
        xlabel="True best/second-best reward gap",
    )

    handles, labels = axes[0, 1].get_legend_handles_labels()
    if handles:
        axes[0, 1].legend(
            handles,
            labels,
            frameon=False,
            loc="center left",
            bbox_to_anchor=(1.03, 0.5),
            fontsize=8,
        )
    suffix = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{dataset}{suffix}", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 0.86, 0.94))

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


__all__ = ["plot_fixation_strategy_diagnostics"]
