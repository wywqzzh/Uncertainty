# -*- coding: utf-8 -*-
"""Optimal agent 参数搜索结果可视化。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from uncertainty.analysis.optimal_agent_search import best_rows_by_model, search_sort_key


_MODEL_COLORS = {
    "expected_value": "#1f77b4",
    "prob_best": "#2a9d8f",
    "risk_adjusted": "#f4a261",
    "soft_risk_adjusted": "#e76f51",
}


def load_search_rows(path: str | Path) -> list[dict[str, Any]]:
    """读取 search CSV，并保持原字段字符串；绘图时再做数值转换。"""
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_optimal_agent_search_summary(
    rows: list[dict[str, Any]],
    output_path: str | Path,
    title: str = "Optimal Agent Search Summary",
) -> Path:
    """绘制搜索结果总览图。"""
    if not rows:
        raise ValueError("rows must not be empty.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    best_rows = best_rows_by_model(rows, top_n=1)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), constrained_layout=True)
    _plot_best_accuracy(axes[0, 0], best_rows)
    _plot_accuracy_vs_compute(axes[0, 1], rows)
    _plot_accuracy_vs_cost(axes[0, 2], rows)
    _plot_best_reward_metrics(axes[1, 0], best_rows)
    _plot_best_fixations(axes[1, 1], best_rows)
    _plot_top_table(axes[1, 2], best_rows)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _plot_best_accuracy(ax: plt.Axes, best_rows: list[dict[str, Any]]) -> None:
    rows = sorted(best_rows, key=lambda row: str(row["utility_mode"]))
    labels = [str(row["utility_mode"]) for row in rows]
    values = [_f(row, "accuracy") for row in rows]
    colors = [_MODEL_COLORS.get(label, "#8a8f98") for label in labels]
    x = np.arange(len(rows))
    ax.bar(x, values, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.0, min(1.05, max(values) + 0.1))
    ax.set_ylabel("accuracy")
    ax.set_title("Best Accuracy by Utility")
    for idx, value in enumerate(values):
        ax.text(idx, value + 0.01, f"{value:.3f}", ha="center", va="bottom", fontsize=8)


def _plot_accuracy_vs_compute(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    for mode, group in _group_by_mode(rows).items():
        x = []
        y = []
        for row in group:
            compute = _i(row, "mc_samples")
            if str(row["utility_mode"]) == "prob_best":
                compute *= _i(row, "pcs_samples")
            x.append(compute)
            y.append(_f(row, "accuracy"))
        ax.scatter(x, y, s=18, alpha=0.55, color=_MODEL_COLORS.get(mode, "#8a8f98"), label=mode)
    ax.set_xscale("log")
    ax.set_xlabel("compute proxy: mc_samples (* pcs_samples for prob_best)")
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy vs Compute")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, frameon=False)


def _plot_accuracy_vs_cost(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    for mode, group in _group_by_mode(rows).items():
        by_cost: dict[float, list[float]] = {}
        for row in group:
            by_cost.setdefault(_f(row, "fixation_cost"), []).append(_f(row, "accuracy"))
        costs = sorted(by_cost)
        best_acc = [max(by_cost[cost]) for cost in costs]
        ax.plot(costs, best_acc, marker="o", linewidth=1.8, color=_MODEL_COLORS.get(mode, "#8a8f98"), label=mode)
    ax.set_xlabel("fixation_cost")
    ax.set_ylabel("best accuracy at cost")
    ax.set_title("Cost Sensitivity")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, frameon=False)


def _plot_best_reward_metrics(ax: plt.Axes, best_rows: list[dict[str, Any]]) -> None:
    rows = sorted(best_rows, key=lambda row: str(row["utility_mode"]))
    labels = [str(row["utility_mode"]) for row in rows]
    reward = np.array([_f(row, "mean_reward") for row in rows], dtype=np.float64)
    utility = np.array([_f(row, "mean_utility") for row in rows], dtype=np.float64)
    regret = np.array([_f(row, "mean_regret") for row in rows], dtype=np.float64)
    x = np.arange(len(rows))
    width = 0.25
    ax.bar(x - width, reward, width, label="reward", color="#457b9d")
    ax.bar(x, utility, width, label="utility", color="#f4a261")
    ax.bar(x + width, regret, width, label="regret", color="#e76f51")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title("Best Reward Metrics")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)


def _plot_best_fixations(ax: plt.Axes, best_rows: list[dict[str, Any]]) -> None:
    rows = sorted(best_rows, key=lambda row: str(row["utility_mode"]))
    labels = [str(row["utility_mode"]) for row in rows]
    values = [_f(row, "mean_n_fixations") for row in rows]
    colors = [_MODEL_COLORS.get(label, "#8a8f98") for label in labels]
    x = np.arange(len(rows))
    ax.bar(x, values, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0.0, max(8.5, max(values) + 0.5))
    ax.set_ylabel("mean n_fixations")
    ax.set_title("Exploration Length of Best Configs")
    ax.grid(axis="y", alpha=0.25)


def _plot_top_table(ax: plt.Axes, best_rows: list[dict[str, Any]]) -> None:
    rows = sorted(best_rows, key=search_sort_key)
    ax.set_axis_off()
    cols = ["model", "acc", "fix", "sac", "mc", "pcs", "beta_u", "tau"]
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                str(row["utility_mode"]).replace("_", "\n"),
                f"{_f(row, 'accuracy'):.3f}",
                f"{_f(row, 'fixation_cost'):g}",
                f"{_f(row, 'saccade_cost'):g}",
                str(_i(row, "mc_samples")),
                str(_i(row, "pcs_samples")),
                f"{_f(row, 'beta_utility_u'):g}",
                f"{_f(row, 'soft_utility_tau'):g}",
            ]
        )
    table = ax.table(cellText=table_rows, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.5)
    ax.set_title("Best Configs")


def _group_by_mode(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["utility_mode"]), []).append(row)
    return grouped


def _f(row: dict[str, Any], key: str) -> float:
    return float(row[key])


def _i(row: dict[str, Any], key: str) -> int:
    return int(float(row[key]))


__all__ = [
    "load_search_rows",
    "plot_optimal_agent_search_summary",
]
