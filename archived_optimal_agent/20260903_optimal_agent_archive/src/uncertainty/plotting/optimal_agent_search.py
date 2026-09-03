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


def write_cost_grid_matrix(
    rows: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write one best row per utility/fixation_cost/saccade_cost cell.

    If multiple rows share a cell, the same ordering as the search summary is
    used: accuracy first, then cheaper sampling settings and shorter behavior.
    """
    if not rows:
        raise ValueError("rows must not be empty.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    cells: dict[tuple[str, float, float], dict[str, Any]] = {}
    for row in rows:
        key = (
            str(row["utility_mode"]),
            _f(row, "fixation_cost"),
            _f(row, "saccade_cost"),
        )
        old = cells.get(key)
        if old is None or search_sort_key(row) < search_sort_key(old):
            cells[key] = row

    fieldnames = [
        "utility_mode",
        "fixation_cost",
        "saccade_cost",
        "accuracy",
        "mean_n_fixations",
        "forced_stop_rate",
        "mean_reward",
        "mean_regret",
        "mc_samples",
        "pcs_samples",
        "prob_best_terminal_scale",
        "beta_utility_v",
        "beta_utility_u",
        "soft_utility_tau",
        "execution_observation_mode",
        "execution_observation_samples",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(cells.values(), key=lambda item: (str(item["utility_mode"]), _f(item, "saccade_cost"), _f(item, "fixation_cost"))):
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    return output


def plot_cost_grid_heatmaps(
    rows: list[dict[str, Any]],
    output_dir: str | Path,
    title_prefix: str = "Optimal Agent Cost Grid",
    cmap: str = "viridis",
) -> list[Path]:
    """Plot per-model accuracy and mean fixation-count heatmaps.

    Each saved figure contains two panels:

    - left: oracle-path accuracy by fixation/saccade cost;
    - right: mean number of fixations by the same grid.
    """
    if not rows:
        raise ValueError("rows must not be empty.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = _best_rows_by_cost_cell(rows)
    fixation_costs = sorted({_f(row, "fixation_cost") for row in selected})
    saccade_costs = sorted({_f(row, "saccade_cost") for row in selected})
    modes = sorted({str(row["utility_mode"]) for row in selected})
    saved: list[Path] = []
    for mode in modes:
        mode_rows = [row for row in selected if str(row["utility_mode"]) == mode]
        acc = _grid_from_rows(mode_rows, fixation_costs, saccade_costs, "accuracy")
        fix = _grid_from_rows(mode_rows, fixation_costs, saccade_costs, "mean_n_fixations")
        output = out_dir / f"{mode}_accuracy_fixations_heatmaps.png"
        _plot_one_model_heatmap(
            mode,
            acc,
            fix,
            fixation_costs,
            saccade_costs,
            output,
            title_prefix=title_prefix,
            parameter_summary=_parameter_summary(mode_rows),
            cmap=cmap,
        )
        saved.append(output)
    return saved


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


def _best_rows_by_cost_cell(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells: dict[tuple[str, float, float], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["utility_mode"]), _f(row, "fixation_cost"), _f(row, "saccade_cost"))
        old = cells.get(key)
        if old is None or search_sort_key(row) < search_sort_key(old):
            cells[key] = row
    return list(cells.values())


def _grid_from_rows(
    rows: list[dict[str, Any]],
    fixation_costs: list[float],
    saccade_costs: list[float],
    metric: str,
) -> np.ndarray:
    grid = np.full((len(saccade_costs), len(fixation_costs)), np.nan, dtype=np.float64)
    x_index = {value: idx for idx, value in enumerate(fixation_costs)}
    y_index = {value: idx for idx, value in enumerate(saccade_costs)}
    for row in rows:
        grid[y_index[_f(row, "saccade_cost")], x_index[_f(row, "fixation_cost")]] = _f(row, metric)
    return grid


def _plot_one_model_heatmap(
    mode: str,
    accuracy_grid: np.ndarray,
    fixation_grid: np.ndarray,
    fixation_costs: list[float],
    saccade_costs: list[float],
    output_path: Path,
    *,
    title_prefix: str,
    parameter_summary: str,
    cmap: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), constrained_layout=True)
    panel_specs = [
        (axes[0], accuracy_grid, "Accuracy", 0.0, 1.0, "{:.3f}"),
        (axes[1], fixation_grid, "Mean n fixations", 0.0, float(np.nanmax(fixation_grid)), "{:.2f}"),
    ]
    for ax, grid, title, vmin, vmax, fmt in panel_specs:
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(fixation_costs)))
        ax.set_xticklabels([_tick_label(value) for value in fixation_costs], fontsize=11)
        ax.set_yticks(np.arange(len(saccade_costs)))
        ax.set_yticklabels([_tick_label(value) for value in saccade_costs], fontsize=11)
        ax.set_xlabel("fixation_cost", fontsize=12)
        ax.set_ylabel("saccade_cost", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        _annotate_heatmap(ax, grid, fmt)
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
        colorbar.ax.tick_params(labelsize=10)
    fig.suptitle(f"{title_prefix}: {mode}\n{parameter_summary}", fontsize=14, fontweight="bold")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _annotate_heatmap(ax: plt.Axes, grid: np.ndarray, fmt: str) -> None:
    for row_idx in range(grid.shape[0]):
        for col_idx in range(grid.shape[1]):
            value = grid[row_idx, col_idx]
            if not np.isfinite(value):
                continue
            ax.text(
                col_idx,
                row_idx,
                fmt.format(float(value)),
                ha="center",
                va="center",
                color="black",
                fontsize=11,
                fontweight="bold",
            )


def _tick_label(value: float) -> str:
    return f"{value:g}"


def _parameter_summary(rows: list[dict[str, Any]]) -> str:
    row = rows[0]
    parts = [
        f"exec={row.get('execution_observation_mode', '')}",
        f"exec_samples={row.get('execution_observation_samples', '')}",
        f"max_steps={_i(row, 'max_steps')}",
        f"depth={_i(row, 'planning_depth')}",
        f"mc={_i(row, 'mc_samples')}",
    ]
    mode = str(row["utility_mode"])
    if mode == "prob_best":
        parts.extend(
            [
                f"pcs={_i(row, 'pcs_samples')}",
                f"prob_best_scale={_f_default(row, 'prob_best_terminal_scale', 10.0):g}",
            ]
        )
    if mode in {"risk_adjusted", "soft_risk_adjusted"}:
        parts.extend(
            [
                f"beta_v={_f(row, 'beta_utility_v'):g}",
                f"beta_u={_f(row, 'beta_utility_u'):g}",
            ]
        )
    if mode == "soft_risk_adjusted":
        parts.append(f"tau={_f(row, 'soft_utility_tau'):g}")
    return " | ".join(parts)


def _f(row: dict[str, Any], key: str) -> float:
    return float(row[key])


def _f_default(row: dict[str, Any], key: str, default: float) -> float:
    value = row.get(key)
    if value in (None, ""):
        return float(default)
    return float(value)


def _i(row: dict[str, Any], key: str) -> int:
    return int(float(row[key]))


__all__ = [
    "load_search_rows",
    "plot_cost_grid_heatmaps",
    "plot_optimal_agent_search_summary",
    "write_cost_grid_matrix",
]
