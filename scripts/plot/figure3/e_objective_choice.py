"""Figure 3 · e objective choice."""

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.shared.style import MONKEYS, SOURCES, Panel

from .layout import E_HEIGHT, HALF_WIDTH, decorate, legend


def objective_choice(fig, table, top=0):
    panel = Panel(fig, (0, top, 183, E_HEIGHT), "e")
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        ax = panel.chart(16.5 + HALF_WIDTH * i, 7, 73, 38)
        ax.set(
            xlim=(-0.42, 4.42),
            xticks=x,
            xticklabels=CONDITIONS,
            ylabel="Choice by reward rank",
            ylim=(0, 1.04),
            yticks=np.arange(6) / 5,
        )
        ax.set_title(monkey, fontsize=7.2)
        ax.set_xlabel("Contrast")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        decorate(ax, None, 0)
        rows = (
            table[table.monkey == monkey].set_index(["metric", "source", "condition"]).sort_index()
        )
        for metric in ("top1", "top2"):
            for k, (source, (_, color, marker)) in enumerate(reversed(SOURCES.items())):
                group = rows.loc[metric, source, :].loc[list(CONDITIONS)]
                y = group.estimate.to_numpy()
                open_marker = metric == "top2"
                ax.errorbar(
                    x,
                    y,
                    yerr=[y - group.low, group.high - y],
                    fmt="none",
                    color=color,
                    elinewidth=0.62,
                    capsize=1.8 - 0.28 * k,
                    capthick=0.6,
                    zorder=2,
                )
                ax.plot(
                    x,
                    y,
                    ls="--" if open_marker else "-",
                    marker=marker,
                    color=color,
                    ms=3.8 - 0.48 * k,
                    mfc="white" if open_marker else color,
                    mec=color if open_marker else "white",
                    mew=0.65 if open_marker else 0.35,
                    lw=0.95,
                    zorder=3 + k,
                )
        if not i:
            legend(ax, "e", SOURCES)
