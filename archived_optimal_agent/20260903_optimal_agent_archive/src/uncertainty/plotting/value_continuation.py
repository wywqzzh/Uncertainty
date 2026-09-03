# -*- coding: utf-8 -*-
"""Plotting helpers for value-conditioned next-layer transition diagnostics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from uncertainty.analysis.value_continuation import SOURCE_ORDER


SOURCE_LABELS = {
    "real": "Real",
    "fitted_agent": "Fitted agent",
    "optimal_agent": "Optimal agent",
    "optimal_expected_value": "Optimal expected value",
    "optimal_prob_best": "Optimal prob best",
    "optimal_risk_adjusted": "Optimal risk adjusted",
    "optimal_soft_risk_adjusted": "Optimal soft risk adjusted",
}

SOURCE_COLORS = {
    "real": "#45c6bd",
    "fitted_agent": "#ff6269",
    "optimal_agent": "#4f7bd1",
    "optimal_expected_value": "#4f7bd1",
    "optimal_prob_best": "#7b61ff",
    "optimal_risk_adjusted": "#2f9e44",
    "optimal_soft_risk_adjusted": "#f59f00",
}

SOURCE_MARKERS = {
    "real": "o",
    "fitted_agent": "o",
    "optimal_agent": "o",
    "optimal_expected_value": "s",
    "optimal_prob_best": "^",
    "optimal_risk_adjusted": "D",
    "optimal_soft_risk_adjusted": "v",
}

SERIES_ALPHA = 0.72
FIT_ALPHA = 0.78


def _fit_grouped_logistic(source_summary: pd.DataFrame) -> dict[str, float] | None:
    """Fit grouped binomial logistic regression next-layer transition ~ value.

    ``source_summary`` is the aggregated table produced by
    ``summarize_value_continuation`` for one source and one layer.
    """
    valid = source_summary.loc[
        (source_summary["n"] > 0)
        & np.isfinite(source_summary["p_continue"])
        & np.isfinite(source_summary["value"])
    ].copy()
    if len(valid) < 2:
        return None

    x = np.asarray(valid["value"], dtype=np.float64)
    n = np.asarray(valid["n"], dtype=np.float64)
    k = np.rint(np.asarray(valid["p_continue"], dtype=np.float64) * n)
    if np.sum(n) <= 0.0:
        return None

    overall_p = float(np.clip(np.sum(k) / np.sum(n), 1e-6, 1.0 - 1e-6))
    initial = np.array([np.log(overall_p / (1.0 - overall_p)), 0.0], dtype=np.float64)
    design = np.column_stack([np.ones_like(x), x])

    def objective(beta: np.ndarray) -> float:
        eta = design @ beta
        p = np.clip(expit(eta), 1e-12, 1.0 - 1e-12)
        return float(-np.sum(k * np.log(p) + (n - k) * np.log(1.0 - p)))

    result = minimize(objective, initial, method="BFGS")
    if not result.success or not np.all(np.isfinite(result.x)):
        result = minimize(objective, initial, method="L-BFGS-B")
    if not result.success or not np.all(np.isfinite(result.x)):
        return None

    beta = np.asarray(result.x, dtype=np.float64)
    p_hat = np.clip(expit(design @ beta), 1e-12, 1.0 - 1e-12)
    weights = n * p_hat * (1.0 - p_hat)
    hessian = design.T @ (weights[:, None] * design)
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        covariance = np.linalg.pinv(hessian)
    slope_se = float(np.sqrt(max(covariance[1, 1], 0.0)))
    if slope_se <= 0.0 or not np.isfinite(slope_se):
        p_value = np.nan
    else:
        z_score = float(beta[1] / slope_se)
        p_value = float(2.0 * (1.0 - norm.cdf(abs(z_score))))
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "p_value": p_value,
    }


def _format_p_value(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "n/a"
    if p_value < 1e-4:
        return "<1e-4"
    return f"{p_value:.4f}"


def _source_label(source: str) -> str:
    if source in SOURCE_LABELS:
        return SOURCE_LABELS[source]
    return source.replace("_", " ").title()


def _ordered_sources(summary: pd.DataFrame) -> list[str]:
    present = [str(source) for source in dict.fromkeys(summary["source"])]
    ordered = [source for source in SOURCE_ORDER if source in present]
    preferred_optimal = [
        "optimal_expected_value",
        "optimal_prob_best",
        "optimal_risk_adjusted",
        "optimal_soft_risk_adjusted",
    ]
    ordered.extend(source for source in preferred_optimal if source in present and source not in ordered)
    ordered.extend(source for source in present if source not in ordered)
    return ordered


def plot_dataset_value_continuation(
    summary: pd.DataFrame,
    *,
    dataset: str,
    output_path: str | Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot P(next fixation advances one tree layer) vs node value."""
    required = {"dataset", "source", "layer", "value", "p_continue", "se", "n"}
    missing = sorted(required.difference(summary.columns))
    if missing:
        raise ValueError(f"summary is missing required columns: {missing}")

    dataset_summary = summary.loc[summary["dataset"] == dataset]
    if dataset_summary.empty:
        raise ValueError(f"No rows for dataset {dataset!r}.")

    sources = _ordered_sources(dataset_summary)
    value_levels = sorted(float(value) for value in dataset_summary["value"].dropna().unique())
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18.5, 4.6), sharey=True)

    for ax, layer in zip(axes[:2], (1, 2), strict=True):
        layer_summary = dataset_summary.loc[dataset_summary["layer"] == layer]
        missing_sources: list[str] = []
        for source in sources:
            source_summary = (
                layer_summary.loc[layer_summary["source"] == source]
                .sort_values("value")
                .reset_index(drop=True)
            )
            y = np.asarray(source_summary["p_continue"], dtype=np.float64)
            se = np.asarray(source_summary["se"], dtype=np.float64)
            x = np.asarray(source_summary["value"], dtype=np.float64)
            mask = np.isfinite(y)
            if not np.any(mask):
                missing_sources.append(_source_label(source))
                continue
            ax.errorbar(
                x[mask],
                y[mask],
                yerr=se[mask],
                marker=SOURCE_MARKERS.get(source, "o"),
                markersize=5,
                linewidth=2.0,
                capsize=3,
                color=SOURCE_COLORS.get(source, "#8a8f98"),
                label=_source_label(source),
                alpha=SERIES_ALPHA,
            )
        if missing_sources:
            ax.text(
                0.02,
                0.04,
                "No events: " + ", ".join(missing_sources),
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8,
                color="#4b5563",
            )
        ax.axhline(0.5, color="#8a8f98", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(f"Layer {layer}: P(next layer) vs Value", fontsize=12, fontweight="bold")
        ax.set_xlabel("Node value")
        ax.set_xticks(value_levels)
        ax.set_ylim(-0.04, 1.04)
        ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    reg_ax = axes[2]
    x_grid = np.linspace(min(value_levels), max(value_levels), 160, dtype=np.float64)
    line_styles = {1: "-", 2: "--"}
    for source in sources:
        for layer in (1, 2):
            source_summary = dataset_summary.loc[
                (dataset_summary["source"] == source)
                & (dataset_summary["layer"] == layer)
            ]
            fit = _fit_grouped_logistic(source_summary)
            if fit is None:
                continue
            y_grid = expit(fit["intercept"] + fit["slope"] * x_grid)
            label = (
                f"{_source_label(source)} L{layer} "
                f"(beta={fit['slope']:.3f}, p={_format_p_value(fit['p_value'])})"
            )
            reg_ax.plot(
                x_grid,
                y_grid,
                linestyle=line_styles[layer],
                linewidth=2.0,
                color=SOURCE_COLORS.get(source, "#8a8f98"),
                label=label,
                alpha=FIT_ALPHA,
            )
    reg_ax.axhline(0.5, color="#8a8f98", linestyle="--", linewidth=1.0, alpha=0.7)
    reg_ax.set_title("Logistic Regression Fit", fontsize=12, fontweight="bold")
    reg_ax.set_xlabel("Node value")
    reg_ax.set_xticks(value_levels)
    reg_ax.set_ylim(-0.04, 1.04)
    reg_ax.grid(axis="y", color="#d9dce0", linewidth=0.8, alpha=0.8)
    reg_ax.set_axisbelow(True)
    reg_ax.spines["top"].set_visible(False)
    reg_ax.spines["right"].set_visible(False)
    handles, labels = reg_ax.get_legend_handles_labels()
    if handles:
        reg_ax.legend(
            handles,
            labels,
            frameon=False,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=6.2,
        )

    axes[0].set_ylabel("P(next fixation enters next layer)")
    axes[1].legend(frameon=False, loc="best", fontsize=7.5)
    fig.suptitle(dataset, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 0.84, 0.94))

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


__all__ = ["plot_dataset_value_continuation"]
