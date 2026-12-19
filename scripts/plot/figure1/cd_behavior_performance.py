"""图 1c、d。根据统计表绘制最优选择率和平均注视次数。"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.shared.style import CHANCE, DASH, GRID, MONKEYS, STYLE, register_fonts

from . import OUTPUT, TABLES


def choice_panel(summary):
    """Compare each monkey to its own tie-aware random choice rates."""
    fig = plt.figure(figsize=(183 / 25.4, 58 / 25.4))
    x = np.arange(len(CONDITIONS))
    for i, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
        ax = fig.add_axes([(13 + 88 * i) / 183, 10 / 58, 79 / 183, 42 / 58])
        group = summary.loc[summary.monkey == monkey].set_index("condition").loc[list(CONDITIONS)]
        ax.set_title(monkey, fontsize=7.5, weight="bold", pad=2)
        if i == 0:
            ax.set_ylabel("Choice rate")
            ax.text(
                -0.129, 1.025, "c", transform=ax.transAxes, fontsize=8, weight="bold", va="bottom"
            )
        for key, label, top2 in (("optimal", "Optimal", False), ("top2", "Top 2 by reward", True)):
            y = group[key].to_numpy()
            ax.plot(
                x,
                y,
                color=color,
                lw=1.05,
                ls="--" if top2 else "-",
                marker=marker,
                mfc="white" if top2 else color,
                mec=color if top2 else "white",
                ms=3,
                mew=0.75 if top2 else 0.32,
                label=label,
                zorder=3,
            )
            ax.errorbar(
                x,
                y,
                yerr=[y - group[key + "_low"].to_numpy(), group[key + "_high"].to_numpy() - y],
                fmt="none",
                color="#253442",
                elinewidth=0.9,
                capsize=2.55,
                capthick=0.65,
                zorder=2,
            )
        # All trials have a unique best path. Tied runners-up vary by condition.
        (chance,) = group.chance.unique()
        ax.axhline(chance, color=CHANCE, lw=0.7, label="Chance (optimal)", zorder=1)
        top2_rates = group.top2_chance.to_numpy()
        ax.plot(
            np.r_[-0.5, x, x[-1] + 0.5],
            np.r_[top2_rates[0], top2_rates, top2_rates[-1]],
            color=CHANCE,
            lw=0.7,
            ls=DASH,
            label="Chance (top 2)",
            zorder=1,
        )
        ax.set(
            xticks=x,
            xticklabels=CONDITIONS,
            xlim=(-0.5, x[-1] + 0.5),
            ylim=(0, 1),
            yticks=np.arange(0, 1.01, 0.2),
            xlabel="Contrast",
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.45)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=2.5, pad=2, width=0.65)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 0.133),
            fontsize=6.1,
            borderaxespad=0.25,
            borderpad=0.23,
            frameon=False,
            ncol=2,
            handlelength=1.8,
            handletextpad=0.4,
            columnspacing=0.85,
            labelspacing=0.32,
        )
    return fig


def fixation_panel(summary):
    fig = plt.figure(figsize=(89 / 25.4, 57 / 25.4))
    ax = fig.add_axes([13 / 89, 10 / 57, 74 / 89, 42 / 57])
    ax.text(
        -0.125,
        1.025,
        "d",
        transform=ax.transAxes,
        weight="bold",
        fontsize=8,
        ha="left",
        va="bottom",
    )
    x = np.arange(len(CONDITIONS))
    ax.set(ylim=(0, 14), yticks=np.arange(0, 15, 2), ylabel="Fixations per trial")
    for monkey, (color, marker) in MONKEYS.items():
        group = summary.loc[summary.monkey == monkey].set_index("condition").loc[list(CONDITIONS)]
        y = group["fixations"].to_numpy()
        low, high = group["fixations_low"].to_numpy(), group["fixations_high"].to_numpy()
        ax.plot(x, y, color=color, lw=1.05, ls="-", zorder=2)
        ax.errorbar(
            x,
            y,
            yerr=[y - low, high - y],
            fmt="none",
            color="#253442",
            elinewidth=0.9,
            capsize=2.55,
            capthick=0.65,
            zorder=3,
        )
        ax.plot(
            x,
            y,
            ls="none",
            marker=marker,
            ms=3.0,
            color=color,
            mew=0.32,
            mfc=color,
            mec="white",
            zorder=4,
        )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.45)
    ax.set(xticks=x, xticklabels=CONDITIONS, xlim=(-0.53, 4.48), xlabel="Contrast")
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.65, pad=2)
    handles = [
        Line2D(
            [],
            [],
            ls="-",
            lw=1.05,
            marker=marker,
            ms=3.5,
            color=color,
            markeredgewidth=0.75,
            label=name,
        )
        for name, (color, marker) in MONKEYS.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        ncol=1,
        handlelength=1,
        handletextpad=0.35,
        labelspacing=0.3,
        borderaxespad=0.35,
    )
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    args = parser.parse_args()
    summary = pd.read_csv(args.table_dir / "cd_behavior_summary.csv", dtype={"condition": str})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    register_fonts()
    with mpl.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 7, "axes.linewidth": 0.65}):
        for stem, render in (
            ("c_optimal_choice", choice_panel),
            ("d_fixation_count", fixation_panel),
        ):
            fig = render(summary)
            for ext in ("png", "svg", "pdf"):
                fig.savefig(args.output_dir / f"{stem}.{ext}", dpi=600)
            plt.close(fig)


if __name__ == "__main__":
    main()
