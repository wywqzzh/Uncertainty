"""Figure 5a–b. Regression-standardized stopping by viewed and expected reward."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import PLOT_STYLE
from paper.style import GRID
from uncertainty.paths import FIGURES

from .panel_a import SOURCES
from .plot_mechanisms import trace
from .regression import write_tables
from .stop_events import DATA as TABLES, SUBJECTS

OUTPUT = FIGURES / "paper/figure5"
STEMS = ("a_stop_by_reward", "b_stop_by_expected_reward")


def analyze():
    write_tables("ab", STEMS)


def reward_panel(ax, tab, term, row):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.5)
    labels = tab.reward.unique()
    x = np.arange(len(labels))
    for j, source in enumerate(SOURCES):
        line = tab[tab.source.eq(source)].set_index("reward").loc[labels]
        trace(ax, x, line, bool(j))
    ax.set_xlim(-0.48, len(x) - 0.52)
    ax.tick_params(labelsize=6.35)
    ax.set_xticks(x, labels)
    ax.set_yticks(np.arange(7) * 0.1)
    ax.set_ylim(0, 0.64)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if row == 0:
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel(
            "Highest reward of fully viewed paths"
            if term == "seen"
            else "Highest expected path reward"
        )
        ax.xaxis.set_label_coords(0.5, -0.24)


def draw(table, panel):
    left, axis_width = 0.65, 2.88
    width, height = 3.68, 3.68
    fig = plt.figure(figsize=(width, height))
    fig.text(0.045 / width, 0.982, "ab"[panel], fontsize=8.5, weight="bold", va="top")
    for row, monkey in enumerate(SUBJECTS):
        bottom = (2.035, 0.54)[row]
        ax = fig.add_axes([left / width, bottom / height, axis_width / width, 1.32 / height])
        tab = table[table.monkey.eq(monkey)]
        fig.text(
            0.091 / width,
            (bottom + 0.66) / height,
            monkey,
            fontsize=7.5,
            weight="bold",
            ha="center",
            va="center",
            rotation=90,
        )
        reward_panel(ax, tab, ("seen", "best")[panel], row)
        if not row:
            ax.legend(loc="upper left", borderaxespad=0.35, handlelength=1.9)
    fig.text(
        0.26 / width,
        0.53,
        "Probability of stopping",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7,
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{STEMS[panel]}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)


def plot():
    register_fonts()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with plt.rc_context(PLOT_STYLE):
        for panel, stem in enumerate(STEMS):
            draw(pd.read_csv(TABLES / f"{stem}.csv"), panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use saved statistics")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.plot_only:
        analyze()
    plot()
