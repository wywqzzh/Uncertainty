#!/usr/bin/env python
"""Export Figure 1 behavior results for Chapter 3 of the model slides.

Reads the reviewed paper tables without recomputing statistics or changing
the paper figures. PGF keeps the charts vector-based and uses the slide fonts.
"""

from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
from scripts.paper.figure1.plot import (
    COLORS, CONDITIONS, CONDITION_NAMES, DATA_DIR, GROUPS, LABELS, MARKERS,
)

matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.special import expit


OUTPUT = ROOT / "docs/model_slides/assets/results"
INK = "#38454F"


def set_style():
    plt.rcParams.update({
        "pgf.texsystem": "xelatex", "pgf.rcfonts": False,
        "pgf.preamble": "\n".join([
            r"\usepackage{fontspec}", r"\usepackage{unicode-math}",
            r"\setmainfont{Times New Roman}", r"\setsansfont{Times New Roman}",
            r"\setmathfont{Cambria Math}", r"\setmathrm{Cambria Math}",
        ]),
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.linewidth": .6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1, "savefig.facecolor": "white",
    })


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(142 / 25.4, 54 / 25.4))
    fig.subplots_adjust(left=.10, right=.985, bottom=.23, top=.81, wspace=.36)
    for ax, monkey in zip(axes, GROUPS):
        ax.set_title(monkey, loc="left", pad=5)
        ax.tick_params(pad=3)
    return fig, axes


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.pgf")
    plt.close(fig)


def psychometric(points, fits):
    fig, axes = figure()
    grid = np.linspace(-6, 6, 301)
    for ax, monkey in zip(axes, GROUPS):
        ax.axhline(.5, color="#CCD5DA", lw=.6, ls=":")
        ax.axvline(0, color="#CCD5DA", lw=.6, ls=":")
        for condition in CONDITIONS:
            rows = points.loc[points.monkey.eq(monkey) &
                              points.condition.eq(condition) & points.displayed]
            fit = fits.loc[fits.monkey.eq(monkey) & fits.condition.eq(condition)].iloc[0]
            color = COLORS[condition]
            ax.plot(grid, expit(fit.intercept + fit.slope * grid), color=color)
            ax.vlines(rows.difference, rows.lower, rows.upper, color=color, lw=.6, alpha=.65)
            ax.plot(rows.difference, rows["mean"], ls="none", marker=MARKERS[condition],
                    color=color, ms=2.7)
        ax.set(xlim=(-6.3, 6.3), ylim=(0, 1), xticks=[-6, -3, 0, 3, 6],
               yticks=[0, .5, 1], xlabel=r"$\Delta R$", ylabel=r"$P(\mathrm{choose\ left})$")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [Line2D([], [], color=COLORS[c], marker=MARKERS[c], ms=3,
                      label=CONDITION_NAMES[c]) for c in CONDITIONS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, 1.02),
               ncol=5, frameon=False, fontsize=8, handlelength=1.2,
               columnspacing=1.15, handletextpad=.4)
    save(fig, "figure1_psychometric")


def interval(ax, x, item):
    """Draw the saved endpoints directly, including asymmetric intervals."""
    ax.vlines(x, item.lower, item.upper, color=INK, lw=.7, zorder=5)
    ax.hlines([item.lower, item.upper], x - .04, x + .04, color=INK, lw=.7, zorder=5)


def condition_axis(ax):
    ax.set_xlim(-.4, 4.45)
    ax.set_xticks(range(5), LABELS)
    ax.set_xlabel("Contrast")


def path_quality(summary, sessions):
    fig, axes = figure()
    for index, (ax, monkey) in enumerate(zip(axes, GROUPS)):
        rng = np.random.default_rng(1234 + index)
        for metric, offset, style, filled in [
            ("optimal", -.085, "-", True), ("top2", .085, "--", False),
        ]:
            rows = summary.loc[summary.monkey.eq(monkey) & summary.metric.eq(metric)]
            rows = rows.set_index("condition").loc[list(CONDITIONS)]
            ax.plot(np.arange(5) + offset, rows["mean"], color=INK, ls=style, lw=.8, zorder=1)
            for x, condition in enumerate(CONDITIONS):
                part = sessions.loc[sessions.monkey.eq(monkey) & sessions.condition.eq(condition)]
                color = COLORS[condition]
                ax.scatter(x + offset + rng.uniform(-.055, .055, len(part)), part[metric],
                           s=8, marker=MARKERS[condition], alpha=.25,
                           facecolors=color if filled else "none", edgecolors=color,
                           linewidths=.4, zorder=2)
                item = rows.loc[condition]
                ax.plot(x + offset, item["mean"], MARKERS[condition],
                        mfc=color if filled else "white", mec=color, mew=.9, ms=4, zorder=4)
                interval(ax, x + offset, item)
        condition_axis(ax)
        ax.set(ylim=(0, 1), yticks=[0, .25, .5, .75, 1], ylabel="Choice probability")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    handles = [Line2D([], [], color=INK, marker="o", mfc=INK, ls="-", ms=4, label="Top-1"),
               Line2D([], [], color=INK, marker="o", mfc="white", ls="--", ms=4, label="Top-2")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, 1.02),
               ncol=2, frameon=False, fontsize=9, columnspacing=2)
    save(fig, "figure1_path_quality")


def search_effort(summary, sessions):
    fig, axes = figure()
    for index, (ax, monkey) in enumerate(zip(axes, GROUPS)):
        rng = np.random.default_rng(1234 + index)
        rows = summary.loc[summary.monkey.eq(monkey) & summary.metric.eq("length")]
        rows = rows.set_index("condition").loc[list(CONDITIONS)]
        ax.plot(range(5), rows["mean"], color=INK, lw=.8, zorder=1)
        for x, condition in enumerate(CONDITIONS):
            part = sessions.loc[sessions.monkey.eq(monkey) & sessions.condition.eq(condition)]
            color = COLORS[condition]
            ax.scatter(x + rng.uniform(-.12, .12, len(part)), part.length,
                       s=8, marker=MARKERS[condition], color=color, alpha=.28, linewidths=0, zorder=2)
            item = rows.loc[condition]
            ax.plot(x, item["mean"], MARKERS[condition], mfc=color, mec=color, mew=.9, ms=4, zorder=4)
            interval(ax, x, item)
        condition_axis(ax)
        ax.set(ylim=(0, 14), yticks=[0, 4, 8, 12], ylabel="Mean node visits")
    save(fig, "figure1_search_effort")


def main():
    names = ("summary.csv", "sessions.csv", "side_choice_points.csv", "side_choice_fits.csv",
             "metadata.json", "side_choice_metadata.json")
    sources = {str((DATA_DIR / name).relative_to(ROOT)):
               hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() for name in names}
    summary = pd.read_csv(DATA_DIR / "summary.csv")
    sessions = pd.read_csv(DATA_DIR / "sessions.csv")
    points = pd.read_csv(DATA_DIR / "side_choice_points.csv")
    fits = pd.read_csv(DATA_DIR / "side_choice_fits.csv")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    set_style()
    psychometric(points, fits)
    path_quality(summary, sessions)
    search_effort(summary, sessions)
    (OUTPUT / "sources.json").write_text(json.dumps({
        "panels": {"psychometric": "Figure 1c", "path_quality": "Figure 1d",
                   "search_effort": "Figure 1e"},
        "sources_sha256": sources,
        "statistics": "Unchanged paper estimates, intervals, bins and logistic fits; no refitting",
        "scope": "Real behavior only; Xixi BHV and Yaya MVB, five conditions each",
    }, indent=2) + "\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
