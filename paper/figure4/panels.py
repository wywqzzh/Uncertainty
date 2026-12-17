"""Draw Figure 4 from the full masked sample and frozen model weights."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.style import CHANCE, DASH, GREY, GRID, SOURCES
from paper.figure4 import sibling_regression, sibling_simulation, sibling_weights, stage_behavior
from paper.figure4.search import MIN_EVENTS, TABLES
from uncertainty.paths import FIGURES

OUTPUT = FIGURES / "paper/figure4"
ORDER = ("No mask", "1", "0.25", "0.125", "0.0625")
X = np.arange(len(ORDER))
MONKEYS = ("Xixi", "Yaya")
LABELS = {
    "intermediate": "P(higher reward at level 2)",
    "local": "P(higher reward at level 3)",
}
HEIGHT = 92
ROW_TOP, ROW_STEP, ROW_HEIGHT = 8, 40, 32.5


def monkey_label(panel, row):
    panel.text(
        3,
        ROW_TOP + ROW_STEP * row + ROW_HEIGHT / 2,
        MONKEYS[row],
        rotation=90,
        size=7.3,
        weight="bold",
    )


def axes(panel, row, left, label, annotate):
    ax = panel.chart(left, ROW_TOP + ROW_STEP * row, panel.w - left - 2.3, ROW_HEIGHT)
    ax.set(xlim=(-0.48, 4.48), xticks=X, xticklabels=ORDER, ylabel=label)
    ax.tick_params(axis="x", labelsize=6, labelbottom=bool(row))
    if row:
        ax.set_xlabel("Contrast")
    ax.grid(axis="y", lw=0.45, color=GRID)
    ax.set_axisbelow(True)
    if annotate:
        monkey_label(panel, row)
    ax.set(ylim=(0.375, 0.96), yticks=np.arange(4, 10) * 0.1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.axhline(0.5, lw=0.73, ls=DASH, color=CHANCE, zorder=1)
    return ax


def curve(ax, rows, key):
    _, color, marker = SOURCES[key]
    model = key == "belief_search"
    v = rows.loc[key].loc[list(ORDER)]
    y = v.estimate.to_numpy()
    ax.plot(X, y, color=color, lw=1, ls="--" if model else "-", zorder=2)
    ax.vlines(X, v.low, v.high, lw=0.68, color=color, zorder=3)
    for bound in [v.low, v.high]:
        ax.hlines(bound, X - 0.066, X + 0.066, color=color, lw=0.68, zorder=3)
    ax.plot(
        X,
        y,
        color=color,
        ls="none",
        marker=marker,
        ms=4.3 if model else 3.1,
        mec=color if model else "white",
        mfc="white" if model else color,
        mew=.7 if model else .36,
        zorder=4,
    )


def legend(ax):
    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker=m,
            ms=3.1,
            lw=0.9,
            ls="--" if key == "belief_search" else "-",
            label=label,
            mfc="white" if key == "belief_search" else c,
            mew=.6,
        )
        for key, (label, c, m) in SOURCES.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=1,
        fontsize=5.6,
        handlelength=1.5,
        handletextpad=0.5,
        labelspacing=0.32,
        frameon=True,
        borderpad=0.36,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )


def plot_panel(fig, data, letter, bounds, probe, show_names=True):
    p = Panel(fig, bounds, letter)
    left = 16.1 if show_names else 12.1
    for row, monkey in enumerate(MONKEYS):
        ax = axes(p, row, left, LABELS[probe], show_names)
        df = data[data.monkey == monkey].set_index(["source", "condition"])
        for key in reversed(SOURCES):
            curve(ax, df, key)
        if "matched_n" in df:
            for x, n in zip(X, df.loc["monkey"].loc[list(ORDER), "matched_n"]):
                if n < MIN_EVENTS:
                    ax.text(x, 0.63, f"n = {n}", ha="center", va="center", color=GREY, fontsize=5.3)
        if not row and letter:
            legend(ax)


def render_choice(tables, output):
    """Draw 4d–f from the choice summary and the paired behavioral softmax fits."""
    sibling_simulation.render(tables, output, choice=True)
    stage_behavior.render(tables, output)


def render(tables, output):
    """Render the six main panels and one supplement from frozen tables."""
    data = tables
    sibling_simulation.render(data, output)
    sibling_regression.draw(pd.read_csv(data / "regression/coefficients.csv"), output)
    sibling_weights.draw(pd.read_csv(data / "weights/by_level.csv"), output)
    render_choice(tables, output)

    estimates = pd.read_csv(tables / "supp/estimates.csv", dtype={"condition": str})
    fig = plt.figure(figsize=(151 / 25.4, HEIGHT / 25.4))
    for i, probe in enumerate(("intermediate", "local")):
        bounds = (77 * i, 0, 74 if i else 77, HEIGHT)
        plot_panel(
            fig, estimates[estimates.probe == probe], "ab"[i], bounds, probe, show_names=i == 0
        )
    (output / "supp").mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "supp/by_level.png", dpi=500)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    register_fonts()
    with plt.rc_context({**PLOT_STYLE, "svg.hashsalt": "paper-figure4"}):
        render(args.tables, args.output)
