"""Figure 5e,f. Exclusive search categories and their conditional random-gaze baselines."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.plot.shared.style import (
    CHANCE,
    DASH,
    GREY,
    GRID,
    INK,
    MONKEYS,
    PLOT_STYLE,
    TEAL,
    VIOLET,
    register_fonts,
)

from . import OUTPUT, TABLES

LABELS = ("Confirmation", "Alternative", "Shared", "Other")


STEMS = ("e_search_composition", "f_search_vs_chance")
SUMMARY = "ef_search_categories.csv"
EVENTS = "ef_search_events.csv"
COLORS = (VIOLET, TEAL, "#F4C469", "#CBD6DF")
XS = np.arange(len(MONKEYS))


def axes_style(ax, table):
    n = table.groupby("monkey").trials.first()
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.8)
    ax.grid(axis="y", lw=0.45, color=GRID)
    ax.set(xticks=XS, xticklabels=[f"{name}\n(n = {n[name]})" for name in MONKEYS])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def export(fig, stem):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)


def composition(table):
    fig, ax = plt.subplots(figsize=(2.45, 3.0))
    fig.subplots_adjust(left=0.218, right=0.975, top=0.84, bottom=0.15)
    fig.text(0.018, 0.982, "e", fontsize=8.9, weight="bold", va="top")
    axes_style(ax, table)
    ax.set(xlim=(-0.55, 1.55), ylim=(0, 1), yticks=np.arange(6) / 5, ylabel="Share of trials")
    bottom = np.zeros(len(MONKEYS))
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        values = (
            table[table.category == label].set_index("monkey").loc[list(MONKEYS), "rate"].to_numpy()
        )
        ax.bar(XS, values, width=0.70, bottom=bottom, color=color, label=label, zorder=2)
        for x, y in zip(XS, bottom + values / 2, strict=True):
            ax.text(
                x,
                y,
                f"{values[x]:.1%}",
                color="white" if i < 2 else INK,
                ha="center",
                va="center",
                weight="bold",
                fontsize=6.65,
            )
        bottom += values
        if i < 3:
            ax.hlines(bottom, XS - 0.35, XS + 0.35, color="white", linewidth=0.55, zorder=3)
    handles, labels = ax.get_legend_handles_labels()
    order = (0, 2, 1, 3)  # Place Confirmation and Alternative in the first row.
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.35,
        labelspacing=0.55,
        fontsize=6.65,
    )
    export(fig, STEMS[0])


def comparison(table):
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.85), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.905, bottom=0.16, wspace=0.10)
    fig.text(0.008, 0.982, "f", fontsize=10.3, weight="bold", va="top")
    axes[0].set_ylabel("Share of trials")
    for ax, label, color in zip(axes, LABELS[:2], COLORS[:2], strict=True):
        axes_style(ax, table)
        d = table[table.category == label].set_index("monkey").loc[list(MONKEYS)]
        ax.set(xlim=(-0.44, 1.64), ylim=(0, 0.602), yticks=np.arange(7) / 10, title=label)
        ax.bar(XS, d.rate, width=0.49, color=color, zorder=2)
        ax.errorbar(
            XS,
            d.rate,
            yerr=[d.rate - d.rate_low, d.rate_high - d.rate],
            fmt="none",
            color=INK,
            capsize=2.5,
            elinewidth=0.9,
            capthick=0.9,
            zorder=5,
        )
        for x, row in zip(XS, d.itertuples(), strict=True):
            ax.text(
                x,
                min(0.028, row.rate_low / 2),
                f"{row.rate:.1%}",
                ha="center",
                va="center",
                weight="bold",
                color="white",
                fontsize=6.95,
            )
            ends = [x - 0.31, x + 0.31]
            ax.plot(ends, [row.chance] * 2, lw=2.3, color="white", zorder=3)
            ax.plot(
                ends,
                [row.chance] * 2,
                color=CHANCE,
                ls=DASH,
                lw=1.05,
                zorder=4,
                label="Random gaze" if x == 0 else None,
            )
            ax.text(
                x + 0.33,
                row.chance,
                f"{row.chance:.1%}",
                ha="left",
                va="center",
                color=GREY,
                fontsize=6.65,
            )
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(0, 0.98),
            fontsize=6.75,
            handlelength=2.6,
            borderaxespad=0.35,
        )
    export(fig, STEMS[1])


if __name__ == "__main__":
    table = pd.read_csv(TABLES / SUMMARY)
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        composition(table[table.panel == "e"])
        comparison(table[table.panel == "f"])
