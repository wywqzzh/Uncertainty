"""Figure 3 · c hybrid comparison."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from scripts.paper import CONDITIONS, prediction_table
from scripts.plot.figure3 import OUTPUT, TABLES
from scripts.plot.shared.prediction_bars import COLORS, DELTA, LABELS, bars, symbol
from scripts.plot.shared.style import GRID, MONKEYS, PLOT_STYLE, Panel, register_fonts

NAME = "c_belief_vs_hybrid"
COLUMNS = (
    ("transition", "Next fixation", ("top1", "top2")),
    ("stop", "Stop decision", ("roc_auc", "id_auc")),
    ("choice", "Path choice", ("top1", "top2")),
)


def difference_bars(ax, rows, metrics, *, stop):
    """Each bar and its paired interval use the same units and reference model."""
    x = np.arange(len(CONDITIONS))
    scale = 1 if stop else 100
    ax.set(xticks=x, xticklabels=CONDITIONS, xlim=(-0.55, 4.55))
    if stop:
        ax.set(ylim=(-0.04, 0.16), yticks=np.arange(-1, 5) * 0.04, ylabel="Δ AUC")
    else:
        ax.set(ylim=(-5, 20), yticks=range(-5, 21, 5), ylabel="Δ Accuracy (pp)")
    ax.grid(axis="y", color=GRID, lw=0.45)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#4B6070", lw=0.55, zorder=2)
    ax.tick_params(labelsize=5.45)
    for metric, offset in zip(metrics, (-DELTA, DELTA), strict=True):
        data = rows.loc[metric].loc[list(CONDITIONS)]
        estimates = data[["difference", "low", "high"]].to_numpy() * scale
        positions = x + offset
        bars(ax, positions, estimates, COLORS[metric])
        for pos, top, p in zip(positions, estimates[:, 2], data.p_holm, strict=True):
            mark = symbol(p)
            if mark:
                ax.annotate(
                    mark,
                    (pos, top),
                    xytext=(0, 0.6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    weight="bold",
                    zorder=5,
                )


def render(table, *, fig=None, origin=(0, 0)):
    width, height = 183, 108
    if fig is None:
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (*origin, width, height), "c")
    panel.text(98.15, 3.6, "Belief − Hybrid", size=7.8, weight="bold")
    for j, (stage, title, metrics) in enumerate(COLUMNS):
        left, w = 16.8 + 57.6 * j, 47.5
        stop = stage == "stop"
        for i, monkey in enumerate(MONKEYS):
            top, h = 15 + 45 * i, 36.5
            ax = panel.chart(left, top, w, h)
            rows = table[(table.monkey == monkey) & (table.stage == stage)]
            difference_bars(
                ax,
                rows.set_index(["metric", "condition"], verify_integrity=True),
                metrics,
                stop=stop,
            )
            if not j:
                panel.text(3.6, top + h / 2, monkey, rotation=90, size=8, weight="bold")
            if i:
                ax.set_xlabel("Contrast")
            else:
                ax.set_title(title, fontsize=7.2)
                handles = [Patch(facecolor=COLORS[m], label=LABELS[m]) for m in metrics]
                ax.legend(
                    handles=handles,
                    loc="upper right",
                    ncol=2,
                    fontsize=5.6,
                    borderpad=0.15,
                    borderaxespad=0.55,
                    handlelength=1.15,
                    columnspacing=1.1,
                )
    return fig


def main():
    table = prediction_table(TABLES / f"{NAME}.csv")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = render(table)
        for fmt in ("png", "pdf", "svg"):
            fig.savefig(OUTPUT / f"{NAME}.{fmt}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
