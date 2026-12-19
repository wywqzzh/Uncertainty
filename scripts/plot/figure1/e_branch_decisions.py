"""Figure 1e. Compare local reward congruence at the first two choices."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.shared.style import (
    CHANCE,
    DASH,
    GRID,
    MONKEYS,
    STYLE,
    TEAL,
    VIOLET,
    register_fonts,
)

from . import OUTPUT, TABLES

STEM = "e_branch_levels"
LAYER_STYLES = ((1, TEAL, "o"), (2, VIOLET, "^"))
GROUPS = ("Congruent", "Incongruent")


def make_panel(summary):
    width, height = 183, 71
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        ax = fig.add_axes([(13 + 94 * i) / width, 10 / height, 74 / width, 55 / height])
        if i == 0:
            ax.text(
                -0.125, 1.025, "e", transform=ax.transAxes, va="bottom", fontsize=8, weight="bold"
            )
        ax.set_title(monkey, fontsize=7.5, weight="bold", pad=2)
        for layer, ink, symbol in LAYER_STYLES:
            for j, group in enumerate(GROUPS):
                points = (
                    summary.loc[
                        (summary.monkey == monkey)
                        & (summary.layer == layer)
                        & (summary.group == group)
                    ]
                    .set_index("condition")
                    .loc[list(CONDITIONS)]
                )
                y = points.rate.to_numpy()
                ax.errorbar(
                    x,
                    y,
                    yerr=[y - points.low.to_numpy(), points.high.to_numpy() - y],
                    fmt="none",
                    color=ink,
                    elinewidth=0.72,
                    capsize=2.25,
                    capthick=0.65,
                    zorder=2,
                )
                ax.plot(
                    x,
                    y,
                    color=ink,
                    ls="--" if j else "-",
                    lw=1.05,
                    marker=symbol,
                    ms=3.1 if layer == 1 else 3.6,
                    mfc="white" if j else ink,
                    mec=ink if j else "white",
                    mew=0.7 if j else 0.32,
                    label=f"L{layer}  {group}",
                    zorder=3,
                )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.axhline(0.5, color=CHANCE, ls=DASH, lw=0.75, label="Chance", zorder=1)
        ax.set(
            xticks=x,
            xticklabels=CONDITIONS,
            xlim=(-0.53, 4.48),
            xlabel="Contrast",
            ylim=(0.24, 1.04),
            yticks=np.arange(0.3, 1.01, 0.1),
            ylabel="Optimal branch choice",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=2.5, width=0.65, pad=2)
        handles, labels = ax.get_legend_handles_labels()
        order = [0, 1, 4, 2, 3]
        ax.legend(
            [handles[k] for k in order],
            [labels[k] for k in order],
            loc="lower left",
            ncol=2,
            frameon=False,
            handlelength=2.25,
            handletextpad=0.45,
            columnspacing=1.6,
            labelspacing=0.35,
            borderaxespad=0.45,
        )
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    args = parser.parse_args()
    table = pd.read_csv(args.table_dir / f"{STEM}.csv", dtype={"condition": str})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    register_fonts()
    with mpl.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 7, "axes.linewidth": 0.65}):
        fig = make_panel(table)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(args.output_dir / f"{STEM}.{ext}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
