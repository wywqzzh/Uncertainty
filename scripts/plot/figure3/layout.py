"""Figure 3 · layout."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scripts.plot.figure3 import OUTPUT
from scripts.plot.shared.prediction_bars import AB_HEIGHT
from scripts.plot.shared.style import GRID, INK

NAMES = {
    "d": "d_fixation_distribution",
    "e": "e_objective_choice",
    "f": "f_descend",
    "g": "g_gaze_share",
}
D_HEIGHT, E_HEIGHT, FG_HEIGHT = 78, 56, 98
C_TOP = AB_HEIGHT + 2
PREDICTION_HEIGHT = C_TOP + 108 + 2
HALF_WIDTH = 183 / 2


def canvas(width, height):
    return plt.figure(figsize=(width / 25.4, height / 25.4))


def decorate(ax, monkey, offset):
    ax.grid(axis="y", color=GRID, lw=0.45)
    ax.set_axisbelow(True)
    if monkey:
        ax.text(
            offset,
            0.5,
            monkey,
            transform=ax.transAxes,
            ha="center",
            va="center",
            rotation=90,
            fontsize=7.4,
            weight="bold",
        )


def legend(ax, letter, sources):
    handles = []
    for source, (label, color, marker) in sources.items():
        model = source == "belief_search"
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                ms=3,
                mew=0.6,
                lw=0.95,
                label=label,
                ls="none" if letter == "e" else ("--" if model else "-"),
                mfc="white" if model and letter == "d" else color,
            )
        )
    if letter == "e":
        handles.extend(
            [
                Line2D([], [], color=INK, lw=0.95, ls=style, label=name)
                for name, style in (("Optimal", "-"), ("Top 2 by reward", "--"))
            ]
        )
    loc = "lower center" if letter == "e" else "upper right"
    ax.legend(
        handles=handles,
        loc=loc,
        ncol=2 if letter == "e" else 1,
        fontsize=5.1 if letter == "d" else 5.3,
        handlelength=1.5,
        handletextpad=0.45,
        borderpad=0.32,
        columnspacing=0.9,
        labelspacing=0.32,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )


def save(fig, name):
    for fmt in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT / f"{name}.{fmt}", dpi=600)
    plt.close(fig)
