"""Overlay first- and second-level search in the 2 × 4 Figure 3 draft.

Run PYTHONPATH=src:. python -m paper.figure3.drafts.branch_overlay.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3.drafts import branch_levels, branch_search
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.panels_dg import SOURCES, canvas, decorate

NAME = "fi_branch_overlay"
LEVEL2 = {"monkey": ("Monkey", "#AF4725", "^"),
          "belief_search": ("Belief-guided", "#7653A1", "D")}


def collect():
    # Match the reference L1 analysis. Both levels use the same session draws.
    grouped = pd.read_csv(TABLES / f"drafts/{branch_search.NAME}.csv")
    levels = pd.read_csv(TABLES / f"drafts/{branch_levels.NAME}.csv")
    rng = np.random.default_rng(1234)
    l2 = []
    for subject in MONKEYS:
        blocks = branch_search.get_blocks(subject, partial(branch_search.counts, descent_level=2))
        for row in branch_search.summarize(subject, blocks, rng):
            if row["metric"] == "descend":
                l2.append(dict(row, metric="grouped_l2"))
    return pd.concat([
        grouped[grouped.metric == "descend"].assign(metric="grouped_l1"),
        pd.DataFrame(l2), levels
    ], ignore_index=True)


def render(data, six=False):
    fig = canvas(183, 96)
    for j, (key, (ticks, xlabel, ylabel)) in enumerate(branch_search.PANELS.items()):
        if j < 2:
            if six:
                ticks = branch_levels.REWARDS
                metric = ("descend", "share")[j]
            else:
                metric = ("grouped", "relative")[j]
            xlabel = "Node reward" if j == 0 or six else "Relative reward"
            ylabel = ("P(descend)", "Descendant gaze share")[j]
        left = 0 if not j else 5.2 + 44.4*j
        panel = Panel(fig, (left, 0, 49.6 if not j else 44.4, 96), "fghi"[j])
        for i, subject in enumerate(MONKEYS):
            ax = panel.chart(16.5 if not j else 11.3, 4 + 43*i, 31.3, 35.8)
            decorate(ax, subject if not j else None, -.45)
            x = np.arange(len(ticks))
            ax.set(xticks=x, xticklabels=ticks, ylabel=ylabel, xlim=(-.35, x[-1]+.35))
            if j == 0:
                ax.set(ylim=(.3, 1.035), yticks=np.arange(3, 11)/10)
            elif j == 1:
                ax.set(ylim=(.2, .8), yticks=np.arange(2, 9)/10)
            else:
                ax.set(ylim=(0, 1.035), yticks=np.arange(6)/5)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(axis="x", labelsize=5.5)
            for level, styles in enumerate((SOURCES, LEVEL2) if j < 2 else (SOURCES,), 1):
                field = f"{metric}_l{level}" if j < 2 else key
                rows = data[(data.subject == subject) & (data.metric == field)].set_index("group").loc[list(ticks)]
                for src, (name, color, marker) in styles.items():
                    real = src == "monkey"
                    y = rows[src].to_numpy()
                    ax.errorbar(x, y, yerr=[y-rows[src+"_low"], rows[src+"_high"]-y],
                                color=color, marker=marker, ls="-" if real else "--",
                                mfc=color if real else "white", ms=3.1, lw=.95,
                                capsize=1.45, elinewidth=.62, mew=.65,
                                label=f"L{level} · {name}" if j < 2 else name)
            if i:
                ax.set_xlabel(xlabel)
            if not i and j == 0:
                ax.legend(loc="upper left", fontsize=5.1, handlelength=1.6, labelspacing=.23,
                          borderaxespad=.15, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
            if not i and j == 2:
                ax.legend(loc="upper left", fontsize=5.3, handlelength=1.8, borderaxespad=.32)
    return fig


if __name__ == "__main__":
    table = collect()
    grouped = table[table.metric.str.startswith(("grouped_", "relative_", "both_"))]
    grouped.to_csv(TABLES / f"drafts/{NAME}.csv", index=False)
    print(grouped[grouped.metric.str.startswith("grouped_")][
        ["subject", "metric", "group", "monkey", "belief_search"]].round(4).to_string(index=False))
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        for six, suffix in ((False, ""), (True, "_six")):
            fig = render(table, six)
            for fmt in ("png", "pdf", "svg"):
                fig.savefig(OUTPUT / f"drafts/{NAME}{suffix}.{fmt}", dpi=450)
            plt.close(fig)
