"""Reusable diagnostic plot panels.

Panel functions draw onto caller-provided axes and do not perform I/O. Scripts
remain responsible for loading inputs, arranging composite layouts, and saving
figures.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from uncertainty.plotting import descriptive_summary as summary_script
from uncertainty.plotting.common import BASELINE_COLOR, CHOICE_COLOR, EXPLORE_COLOR


def plot_fixation_accuracy_panel(ax: plt.Axes, exploration_metrics: dict[str, Any]) -> None:
    """Draw stepwise exploration top-1 accuracy and per-step trial counts."""

    step_index = np.asarray(exploration_metrics["step_index"], dtype=np.int64)
    accuracy = np.asarray(exploration_metrics["accuracy"], dtype=np.float64)
    counts = np.asarray(exploration_metrics.get("total_counts", []), dtype=np.int64)
    ax.plot(step_index, accuracy, color=EXPLORE_COLOR, marker="o", linewidth=2.0, label="Model")
    ax.axhline(
        float(exploration_metrics["random_accuracy"]),
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1.2,
        label="Random",
    )
    if counts.shape == step_index.shape:
        ax_counts = ax.twinx()
        ax_counts.bar(step_index, counts, color=BASELINE_COLOR, alpha=0.18, width=0.55)
        ax_counts.set_ylabel("Trials", color=BASELINE_COLOR)
        ax_counts.tick_params(axis="y", colors=BASELINE_COLOR)
        ax_counts.spines["top"].set_visible(False)
    ax.set_title("Exploration Top-1 Accuracy")
    ax.set_xlabel("Actual fixation number")
    ax.set_ylabel("Accuracy")
    ax.text(
        0.03,
        0.88,
        f"Overall = {float(exploration_metrics['overall_accuracy']) * 100:.2f}%",
        transform=ax.transAxes,
        fontsize=9.5,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)


def plot_choice_accuracy_panel(ax: plt.Axes, choice_metrics: dict[str, Any]) -> None:
    """Draw random-baseline versus model choice accuracy."""

    random_choice = float(choice_metrics["random_accuracy"])
    choice_accuracy = float(choice_metrics["overall_accuracy"])
    bars = ax.bar(["Random", "Model"], [random_choice, choice_accuracy], color=[BASELINE_COLOR, CHOICE_COLOR], width=0.62)
    ax.set_title("Choice Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, max(0.2, choice_accuracy * 1.25))
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, [random_choice, choice_accuracy], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_parameter_panel(
    ax: plt.Axes,
    behavioral_params: dict[str, list[tuple[str, float]]],
    true_behavioral_params: dict[str, list[tuple[str, float]]] | None = None,
) -> None:
    """Draw behavioral policy parameters as a horizontal lollipop plot."""

    ordered_params = summary_script._ordered_behavioral_params(behavioral_params)
    names = [summary_script._format_param_label(name) for name, _, _ in ordered_params]
    values = np.asarray([value for _, value, _ in ordered_params], dtype=np.float64)
    stages = [stage for _, _, stage in ordered_params]
    colors = [EXPLORE_COLOR if stage == "exploration" else CHOICE_COLOR for stage in stages]
    y_pos = np.arange(len(names), dtype=np.int64)
    true_lookup: dict[str, float] = {}
    if true_behavioral_params is not None:
        true_lookup = {
            name: value
            for name, value, _ in summary_script._ordered_behavioral_params(true_behavioral_params)
        }
    ax.axvline(0.0, color=BASELINE_COLOR, linestyle="--", linewidth=1.1)
    true_values: list[float] = []
    for y_value, (param_name, x_value, _stage), color in zip(y_pos, ordered_params, colors, strict=True):
        ax.hlines(y_value, 0.0, x_value, color=color, linewidth=2.0)
        ax.scatter(x_value, y_value, color=color, s=42, zorder=3)
        if param_name in true_lookup:
            true_value = float(true_lookup[param_name])
            true_values.append(true_value)
            ax.scatter(
                true_value,
                y_value,
                marker="*",
                s=135,
                color="#111111",
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
    x_min = float(np.min(values)) if values.size else 0.0
    x_max = float(np.max(values)) if values.size else 0.0
    if true_values:
        true_array = np.asarray(true_values, dtype=np.float64)
        x_min = min(x_min, float(np.min(true_array)))
        x_max = max(x_max, float(np.max(true_array)))
    x_span = max(x_max - x_min, 1.0)
    ax.set_xlim(x_min - 0.25 * x_span - 0.2, x_max + 0.18 * x_span + 0.2)
    ax.set_yticks(y_pos, labels=names)
    ax.invert_yaxis()
    ax.set_title("Policy Parameters")
    ax.set_xlabel("Value")
    ax.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if "exploration" in stages:
        ax.scatter([], [], color=EXPLORE_COLOR, label="Exploration")
    if "choice" in stages:
        ax.scatter([], [], color=CHOICE_COLOR, label="Choice")
    if true_values:
        ax.scatter([], [], marker="*", s=100, color="#111111", label="True")
    if stages or true_values:
        ax.legend(frameon=False, loc="lower right", fontsize=8.5)


__all__ = [
    "BASELINE_COLOR",
    "CHOICE_COLOR",
    "EXPLORE_COLOR",
    "plot_choice_accuracy_panel",
    "plot_fixation_accuracy_panel",
    "plot_parameter_panel",
]
