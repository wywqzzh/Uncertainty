"""Figure 5d. Regression-standardized stopping by policy-weighted node uncertainty."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import PLOT_STYLE
from paper.style import GRID, MONKEY

from .panel_a import SOURCES
from .panels_ab import OUTPUT, TABLES
from .plot_mechanisms import trace
from .regression import write_tables
from .stop_events import SUBJECTS

STEM = "d_policy_uncertainty"


def analyze():
    write_tables("d", (STEM,))
    return pd.read_csv(TABLES / f"{STEM}.csv")


def draw(table):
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
                line = table[table.monkey.eq(monkey) & table.source.eq(source)].sort_values("uncertainty")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    table = pd.read_csv(TABLES / f"{STEM}.csv") if args.plot_only else analyze()
    draw(table)
