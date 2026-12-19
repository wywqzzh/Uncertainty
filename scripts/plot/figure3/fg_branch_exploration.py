"""Figure 3 · fg branch exploration."""

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.plot.shared.style import MONKEYS, SOURCES, Panel

from .layout import FG_HEIGHT, HALF_WIDTH, decorate

MAIN = {
    "f": ("grouped_l1", ("1–2", "3–4", "5–6"), "First-level reward", "P(fixate a descendant)"),
    "g": ("relative_l1", ("Lower", "Higher"), "First-level reward", "Descendant gaze share"),
}


def plot_pair(ax, data, level=None):
    for source, (label, color, marker) in SOURCES.items():
        real = source == "monkey"
        if level == 2:
            marker = "^" if real else "D"
        y = data[source].to_numpy()
        err = np.stack([y - data[source + "_low"], data[source + "_high"] - y])
        ax.errorbar(
            np.arange(len(y)),
            y,
            yerr=err,
            color=color,
            marker=marker,
            ls="-" if real else "--",
            mfc=color if real else "white",
            mew=0.65,
            lw=0.92,
            ms=3.05,
            capsize=1.3,
            elinewidth=0.62,
            label=f"L{level} · {label}" if level else label,
        )


def branch_panel(fig, table, letter, left=0, top=0):
    metric, ticks, xlabel, ylabel = MAIN[letter]
    panel = Panel(fig, (left, top, HALF_WIDTH, FG_HEIGHT), letter)
    for i, subject in enumerate(MONKEYS):
        for j, condition in enumerate(("No mask", "Mask")):
            ax = panel.chart(16.5 + j * 38.5, 7 + i * 43, 34.5, 36.5)
            decorate(ax, subject if not j else None, -0.375)
            ax.set(xlim=(-0.33, len(ticks) - 0.67), xticks=np.arange(len(ticks)), xticklabels=ticks)
            if letter == "f":
                ax.set(ylim=(0.15, 1.035), yticks=np.arange(1, 6) / 5)
            else:
                ax.set(ylim=(0.2, 0.8), yticks=np.arange(2, 9) / 10)
            ax.tick_params(axis="x", labelsize=5.8)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not j:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title(condition, fontsize=7.2)
            rows = table[
                (table.subject == subject)
                & (table.condition == condition)
                & (table.metric == metric)
            ]
            plot_pair(ax, rows.set_index("group").loc[list(ticks)])
            if not i and not j:
                ax.legend(
                    loc="upper left" if letter == "g" else "lower left",
                    fontsize=5.5,
                    handlelength=1.6,
                    labelspacing=0.3,
                    borderaxespad=0.45,
                    borderpad=0.3,
                )
    panel.text(53, FG_HEIGHT - 3.8, xlabel)
