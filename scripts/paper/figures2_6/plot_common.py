"""Vector-first, double-column scientific figure layout and export."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scripts.paper.figure1.plot import (
    set_style,
    COLORS,
    MARKERS,
    LABELS,
    axes_in,
    heading,
    CONDITION_NAMES,
)
from scripts.paper.figures2_6.common import DATA, FIGURES, CONDITIONS, GROUPS

MODEL_COLORS = {
    "real": "#222222",
    "no_forgetting": "#0072B2",
    "forgetting": "#D55E00",
    "non_ddm_per_condition": "#888888",
    "train_transition": "#888888",
    "train_frequency": "#888888",
}
MODEL_NAMES = {
    "real": "Observed",
    "no_forgetting": "DDM",
    "forgetting": "DDM + forgetting",
    "non_ddm_per_condition": "Non-DDM (separate fits)",
    "train_transition": "TRAIN transition",
    "train_frequency": "TRAIN path frequency",
}


def table(number, name):
    return pd.read_csv(DATA / f"figure{number}" / f"{name}.csv")


def clean(ax, percent=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=0.5)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    return ax


def grid(fig, rect, rows, cols, bottom=0.20, top=0.12, left=0.08, right=0.015, gap_x=0.12, gap_y=0.25):
    width = (1 - left - right - gap_x * (cols - 1)) / cols
    height = (1 - bottom - top - gap_y * (rows - 1)) / rows
    return np.array(
        [
            [
                clean(
                    axes_in(
                        fig,
                        rect,
                        [
                            left + c * (width + gap_x),
                            1 - top - height - r * (height + gap_y),
                            width,
                            height,
                        ],
                    )
                )
                for c in range(cols)
            ]
            for r in range(rows)
        ]
    )


def band(ax, part, color, style="-", marker=None, label=None, min_n=0):
    part = part.sort_values("x")
    if "n" in part:
        part = part.loc[part.n >= min_n]
    x = part.x.to_numpy(float)
    y = part["mean"].to_numpy(float)
    ax.plot(x, y, color=color, ls=style, marker=marker, ms=2.3, lw=0.8, label=label)
    if {"lower", "upper"}.issubset(part):
        ax.fill_between(x, part.lower, part.upper, color=color, alpha=0.12, lw=0)


def error(ax, x, row, color, marker="o", horizontal=False):
    mean = float(row["mean"])
    if not np.isfinite(mean):
        return
    low, high = float(row["lower"]), float(row["upper"])
    middle = (low + high) / 2
    spread = (high - low) / 2
    # Plot the percentile interval itself, even if it excludes the point estimate.
    if horizontal:
        ax.errorbar(middle, x, xerr=spread, fmt="none", ecolor=color, lw=0.6, capsize=1.5)
        ax.plot(mean, x, marker, color=color, ms=2.8)
    else:
        ax.errorbar(x, middle, yerr=spread, fmt="none", ecolor=color, lw=0.6, capsize=1.5)
        ax.plot(x, mean, marker, color=color, ms=2.8)


def condition_legend(fig, y=0.035):
    conditions = CONDITIONS
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[c],
            marker=MARKERS[c],
            ms=3,
            lw=0.8,
            label=CONDITION_NAMES[c],
        )
        for c in conditions
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, y),
        ncol=len(conditions),
        frameon=False,
        handlelength=1.6,
        columnspacing=1.5,
        fontsize=6,
    )


def model_legend(fig, y=0.013, include_real=True):
    models = ["real", "no_forgetting", "forgetting"] if include_real else ["no_forgetting", "forgetting"]
    handles = [
        Line2D(
            [],
            [],
            color=MODEL_COLORS[m],
            ls="--" if m == "forgetting" else "-",
            lw=1,
            label=MODEL_NAMES[m],
        )
        for m in models
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, y),
        ncol=len(models),
        frameon=False,
        fontsize=6,
    )


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + suffix), dpi=450, facecolor="white")
    plt.close(fig)
    print("saved", path, flush=True)


def render(number, name, panels, layout, height=200, legend="condition"):
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
    for (letter, title, function), rect in zip(panels, layout):
        heading(fig, rect, letter, title)
        function(fig, rect)
    if legend in ("condition", "both"):
        condition_legend(fig, 0.03 if legend == "both" else 0.013)
    if legend in ("model", "both"):
        model_legend(fig, 0.006, include_real=number != 4)
    if number == 4:
        fig.text(
            0.5,
            0.048,
            "Grey triangles in c: non-DDM, fitted separately per condition",
            ha="center",
            fontsize=5.5,
        )
    save(fig, FIGURES / f"figure{number}" / name)
    for letter, title, function in panels:
        fig = plt.figure(figsize=(183 / 25.4, 82 / 25.4))
        rect = (0.075, 0.18, 0.87, 0.69)
        heading(fig, rect, letter, title)
        function(fig, rect)
        if legend in ("condition", "both"):
            condition_legend(fig, 0.025 if legend == "both" else 0.015)
        if legend in ("model", "both"):
            model_legend(fig, 0.0, include_real=number != 4)
        save(fig, FIGURES / f"figure{number}" / "panels" / f"{letter}_{function.__name__}")
