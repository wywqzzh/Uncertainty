"""Grouped model estimates (3a–b) and paired differences (3c)."""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from scripts.figure3.significance import paired_results, symbol
from scripts.shared.samples import CONDITIONS
from scripts.shared.style import CHANCE as CHANCE_COLOR
from scripts.shared.style import DASH, GRID, INK, MONKEYS, Panel

DARK, LIGHT = "#205D91", "#65ACD7"
COLORS = {"top1": DARK, "top2": LIGHT, "roc_auc": DARK, "id_auc": LIGHT}
LABELS = {"top1": "Top 1", "top2": "Top 2", "roc_auc": "ROC-AUC", "id_auc": "I/D AUC"}
AB_HEIGHT = 90
DELTA = .18
CHANCE = dict(color=CHANCE_COLOR, lw=.65, ls=DASH)


def bars(ax, centers, estimates, color, *, base=0, filled=True):
    """Draw estimates with their own interval endpoints in the axis units."""
    y, lo, hi = estimates.T
    ax.bar(centers, y - base, bottom=base, width=.307, facecolor=color if filled else "white",
           edgecolor=color, linewidth=0 if filled else .85, zorder=2)
    ax.errorbar(centers, y, yerr=[y - lo, hi - y], fmt="none", ecolor=INK,
                elinewidth=.55, capsize=1.2, capthick=.55, zorder=4)


def brackets(ax, highs, pvals, span):
    for x, (high, p) in enumerate(zip(highs, pvals, strict=True)):
        mark = symbol(p)
        if mark:
            top = high + .030 * span
            ends = top - .014 * span
            ax.plot([x-DELTA, x-DELTA, x+DELTA, x+DELTA], [ends, top, top, ends],
                    color=INK, lw=.45, zorder=5)
            ax.text(x, top - .005 * span, mark, va="bottom", ha="center", fontsize=5.6,
                    weight="bold", zorder=6)


def model_legend(ax, color, *, choice):
    handles = [
        Patch(facecolor=color, label="Belief"),
        Patch(facecolor="white", edgecolor=color, linewidth=.8, label="History"),
    ]
    if choice:
        handles.append(Line2D([], [], label="Chance", **CHANCE))
    ax.legend(handles=handles, loc="upper right" if choice else "upper left",
              bbox_to_anchor=(1, .94) if choice else (0, 1),
              ncol=len(handles), fontsize=5.1, borderpad=.1, borderaxespad=.23 if choice else .12,
              handlelength=1.12, handletextpad=.35, columnspacing=.85,
              frameon=True, facecolor="white", framealpha=1, edgecolor="none")


def model_panel(table, letter, *, fig=None, origin=(0, 0)):
    """A column per metric, a row per monkey and a pair of bars per condition."""
    choice = letter == "a"
    metrics = ("top1", "top2") if choice else ("roc_auc", "id_auc")
    if choice:
        table = table.assign(metric="top" + table.top.astype(str)).drop(columns="top")
    tests = paired_results(table)
    keys = ["monkey", "metric", "model", "condition"]
    data = table.set_index(keys, verify_integrity=True).sort_index()
    if fig is None:
        fig = plt.figure(figsize=(89 / 25.4, AB_HEIGHT / 25.4))
    panel = Panel(fig, (*origin, 89, AB_HEIGHT), letter)
    x = np.arange(len(CONDITIONS))
    base = 0 if choice else .5
    for i, monkey in enumerate(MONKEYS):
        top, height = 7 + i * 39.3, 33
        panel.text(2.6, top + height / 2, monkey, rotation=90, size=7.4, weight="bold")
        for j, metric in enumerate(metrics):
            color = COLORS[metric]
            ax = panel.chart(15.3 + j * 37.9, top, 34.8, height)
            ax.set(xlim=(-.56, 4.56), xticks=x, xticklabels=CONDITIONS,
                   ylim=(base, 1.065 if choice else 1.028), yticks=np.linspace(base, 1, 6))
            ax.tick_params(axis="x", labelsize=5.1)
            ax.tick_params(axis="y", labelsize=5.45)
            ax.grid(axis="y", color=GRID, lw=.45)
            ax.set_axisbelow(True)
            if choice:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not j:
                ax.set_ylabel("Choice accuracy" if choice else "Stop decision (AUC)")
            else:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if i:
                ax.set_xlabel("Contrast")
            else:
                ax.set_title(LABELS[metric], fontsize=7.2)
                model_legend(ax, color, choice=choice)
            rows = data.loc[monkey, metric]
            for model, offset in (("full", -DELTA), ("history", DELTA)):
                values = rows.loc[model].loc[list(CONDITIONS), ["rate", "low", "high"]]
                bars(ax, x + offset, values.to_numpy(), color, base=base, filled=model == "full")
            if choice:
                chance, = rows.chance.unique()
                line = ax.axhline(chance, zorder=3, **CHANCE)
                line.set_path_effects([pe.Stroke(linewidth=1.25, foreground="white"), pe.Normal()])
            highs = rows.high.groupby(level="condition").max().loc[list(CONDITIONS)]
            pvals = tests.loc[monkey, metric, :].loc[list(CONDITIONS), "p_holm"]
            brackets(ax, highs, pvals, 1 - base)
    return fig
