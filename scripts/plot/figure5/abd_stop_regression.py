"""Figure 5a–b. Regression-standardized stopping by viewed and expected reward."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.paper import SUBJECTS
from scripts.plot.shared.style import GRID, MONKEY, PLOT_STYLE
from scripts.plot.shared.style import SOURCES as SOURCE_STYLES
from scripts.plot.shared.style import register_fonts

from . import OUTPUT, TABLES

SOURCES = ("Monkey", "Belief-guided")


STEMS = ("a_stop_by_reward", "b_stop_by_expected_reward")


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


def draw_reward(table, panel):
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
            draw_reward(pd.read_csv(TABLES / f"{stem}.csv"), panel)


STEM = "d_policy_uncertainty"


def draw_policy(table):
    register_fonts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        width, height = 2.65, 3.68
        fig = plt.figure(figsize=(width, height))
        fig.text(0.045 / width, 0.982, "d", fontsize=9, weight="bold", va="top")
        for row, monkey in enumerate(SUBJECTS):
            bottom = (2.035, 0.54)[row]
            ax = fig.add_axes([0.63 / width, bottom / height, 1.88 / width, 1.32 / height])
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
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=6.3)
            ax.grid(axis="y", color=GRID, lw=0.5)
            x = (np.arange(10) + 0.5) / 10
            for j, source in enumerate(SOURCES):
                line = table[table.monkey.eq(monkey) & table.source.eq(source)].sort_values(
                    "uncertainty"
                )
                bars = trace(ax, x, line, bool(j))
                # Retain the model dashes and the observed point at near-identical rates.
                if j:
                    bars.lines[0].set_zorder(3.2)
                else:
                    ax.plot(x, line.estimate, "o", color=MONKEY, ms=2.7, mew=0, zorder=4)
            ax.set_xticks(np.arange(6) / 5)
            ax.set_xticks(np.arange(1, 10, 2) / 10, minor=True)
            ax.set_xlim(0, 1)
            ax.set_yticks(np.arange(6) / 5)
            ax.set_ylim(-0.035, 1.035)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not row:
                ax.tick_params(labelbottom=False)
                ax.legend(
                    loc="upper right",
                    borderaxespad=0.35,
                    handlelength=1.9,
                    frameon=True,
                    edgecolor="none",
                    facecolor="white",
                    framealpha=1,
                )
            else:
                ax.set_xlabel("Policy-weighted node uncertainty", labelpad=5)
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
            fig.savefig(OUTPUT / f"{STEM}.{ext}", dpi=400, facecolor="white")
        plt.close(fig)


def trace(ax, x, d, pred):
    label, color, marker = SOURCE_STYLES["belief_search" if pred else "monkey"]
    y = d.estimate.to_numpy()
    return ax.errorbar(
        x,
        y,
        yerr=[y - d.low.to_numpy(), d.high.to_numpy() - y],
        capsize=1.5,
        color=color,
        marker=marker,
        mfc="white" if pred else color,
        ms=4 if pred else 3,
        lw=1.1,
        elinewidth=0.65,
        mew=0.8,
        ls="--" if pred else "-",
        label=label,
        zorder=2 if pred else 3,
    )


if __name__ == "__main__":
    plot()
    draw_policy(pd.read_csv(TABLES / f"{STEM}.csv"))
