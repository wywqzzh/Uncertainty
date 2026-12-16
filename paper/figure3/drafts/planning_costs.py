"""Compare all first-step reward gaps on the four masked validation conditions.

Run PYTHONPATH=src:. python -m paper.figure3.drafts.planning_costs.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.panels import INK, PLOT_STYLE, Panel
from paper.figure3.drafts.planning import collect, summarize
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.panels_dg import SOURCES, canvas, decorate

COSTS = np.arange(1, 6)
METRICS = {"gaze": "Gaze share (L2–3)", "choice": "Choice probability"}


def bins_for(cost):
    # Retain the original bins at cost=1. Combine the sparse winning tail at costs 3–5.
    end = cost + (2 if cost <= 2 else 1)
    keys = [v for v in range(-1, end + 1) if v != cost]
    return keys, ["≤−1", *map(str, keys[1:-1]), f"≥{end}"]


def compute(frame):
    rng = np.random.default_rng(1234)
    results = []
    for monkey in MONKEYS:
        masked = frame[(frame.monkey == monkey) & (frame.condition != "No mask")]
        for cost in COSTS:
            part = masked[masked.cost == cost]
            keys, labels = bins_for(cost)
            bins = np.searchsorted(keys, part.gap.clip(-1, keys[-1]))
            matched = part[(part.gap - cost).abs() == 1]
            for analysis, data, index, groups in [
                ("future", part, bins, labels),
                ("matched", matched, (matched.gap > cost).astype(int), ["−1", "+1"]),
            ]:
                for row in summarize(data, index, groups, "Mask", rng):
                    if row["group"] != "difference":
                        results.append(dict(analysis=analysis, cost=cost, **row))
    return pd.DataFrame(results)


def curve(ax, data, source, x, style, filled):
    name, color, marker = SOURCES[source]
    y = data.estimate.to_numpy()
    ax.errorbar(x, y, yerr=[y-data.low, data.high-y], color=color, marker=marker,
                ls=style, lw=.95, ms=3.1, capsize=1.25, elinewidth=.6, mew=.6,
                mfc=color if filled else "white", label=name)


def future_plot(table):
    fig = canvas(183, 177)
    for m, (metric, title) in enumerate(METRICS.items()):
        panel = Panel(fig, (0, 89*m, 183, 88), "fg"[m])
        for i, monkey in enumerate(MONKEYS):
            for j, cost in enumerate(COSTS):
                data = table[(table.metric == metric) & (table.monkey == monkey) & (table.cost == cost)]
                ax = panel.chart(16.5+33.4*j, 8+i*37.3, 30.2, 28)
                decorate(ax, monkey if not j else None, -.45)
                keys, labels = bins_for(cost)
                x = np.arange(len(keys))
                n = data[data.source == "monkey"].set_index("group").loc[labels]
                counts = n.observed_eligible if metric == "gaze" else n.trials
                ax.set(xlim=(-.45, len(keys)-.55), ylim=(-.03, 1.02), yticks=np.arange(5)/4,
                       xticks=x, xticklabels=labels)
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.tick_params(axis="x", labelsize=5.5)
                for a, count in enumerate(counts):
                    ax.text(a, -.207, str(count), transform=ax.get_xaxis_transform(),
                            ha="center", va="center", fontsize=5, color="#61727C")
                if not j:
                    ax.set_ylabel(title)
                    ax.text(-.09, -.207, "n", transform=ax.transAxes, va="center", ha="right",
                            fontsize=5, color="#61727C")
                else:
                    ax.tick_params(axis="y", labelleft=False, length=0)
                if not i:
                    ax.set_title(f"First-step gap = {cost}", fontsize=6.5)
                ax.axvline(cost+.5, color="#A3AFB5", lw=.65, ls=":")
                for src in SOURCES:
                    sub = data[data.source == src].set_index("group").loc[labels]
                    curve(ax, sub, src, x, "-" if src == "monkey" else "--", src == "monkey")
                if not j and not i:
                    ax.legend(loc="upper left", fontsize=5.3, handlelength=1.7, borderaxespad=.2)
        panel.text(98, 86, "Future reward advantage")
    return fig


def matched_plot(table):
    fig = canvas(133, 103)
    for j, (metric, title) in enumerate(METRICS.items()):
        panel = Panel(fig, (66.5*j, 0, 66.5, 103), "fg"[j])
        for i, monkey in enumerate(MONKEYS):
            ax = panel.chart(16, 3.6 + 46.5*i, 48, 40)
            decorate(ax, monkey, -.277)
            part = table[(table.monkey == monkey) & (table.metric == metric)]
            ax.set(xticks=COSTS, xlim=(.65, 5.35), ylim=(-.025, 1.03), ylabel=title)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            for src in SOURCES:
                for sign, style in (("+1", "-"), ("−1", "--")):
                    sub = part[(part.source == src) & (part.group == sign)].set_index("cost").loc[COSTS]
                    curve(ax, sub, src, COSTS, style, sign == "+1")
            if i:
                ax.set_xlabel("First-step reward gap")
            else:
                handles = [Line2D([], [], color=c, marker=marker, ms=3, lw=1, label=name)
                           for name, c, marker in SOURCES.values()]
                handles += [Line2D([], [], color=INK, lw=.95, ls=style, label=f"Net {sign}")
                            for sign, style in (("+1", "-"), ("−1", "--"))]
                ax.legend(handles=handles, ncol=2, loc="upper center", fontsize=5.6)
    return fig


if __name__ == "__main__":
    table = compute(collect(all_costs=True))
    assert table.loc[(table.analysis == "future") & (table.source == "monkey")
                     & (table.metric == "choice"), "trials"].sum() == 5116
    (TABLES / "drafts").mkdir(exist_ok=True, parents=True)
    (OUTPUT / "drafts").mkdir(exist_ok=True, parents=True)
    table.to_csv(TABLES / "drafts/fg_planning_costs.csv", index=False)
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        for mode, draw in (("future", future_plot), ("matched", matched_plot)):
            fig = draw(table[table.analysis == mode])
            fig.savefig(OUTPUT / f"drafts/fg_planning_costs_{mode}.png", dpi=450)
            plt.close(fig)
