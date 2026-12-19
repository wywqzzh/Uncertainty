"""Render the model diagram, validation trial and performance plots of Figure 2."""

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.shared.style import AUC_STYLES, CHANCE, DASH, GRID, MONKEYS, TEAL


def performance(p, table):
    """Use the same model and rank encodings in both rows, with one legend per column."""
    columns = (
        (
            "Next fixation",
            (
                ("belief_search_transition_top1", TEAL, "o", "-"),
                ("belief_search_transition_top2", TEAL, "o", "--"),
            ),
        ),
        (
            "Stop decision (AUC)",
            tuple(
                (f"belief_search_stop_{metric}", TEAL, "o", style)
                for metric, _, style in AUC_STYLES
            ),
        ),
        (
            "Path choice",
            (
                ("belief_search_choice_top1", TEAL, "o", "-"),
                ("belief_search_choice_top2", TEAL, "o", "--"),
            ),
        ),
    )
    draw_accuracy_grid(p, table, columns, accuracy_legend)


def draw_accuracy_grid(p, table, columns, legend, *, offsets=None):
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        rows = table.loc[table.monkey == monkey].set_index(["metric", "condition"])
        for j, (title, curves) in enumerate(columns):
            ax = p.chart(17.1 + 57.3 * j, 7 + 39.5 * i, 48.9, 31.5)
            if i == 0:
                ax.set_title(title, fontsize=7.3, pad=4.5)
            else:
                ax.set_xlabel("Contrast")
            if j == 0:
                ax.set_ylabel("Accuracy")
                ax.text(
                    -0.285,
                    0.5,
                    monkey,
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=7.4,
                    weight="bold",
                )
            ax.set(
                xticks=x,
                xticklabels=CONDITIONS,
                xlim=(-0.35, len(x) - 0.65),
                yticks=np.arange(6) / 5,
                ylim=(0, 1.035),
            )
            ax.tick_params(axis="x", labelsize=5.55)
            if curves[0][0].endswith("_auc"):
                ax.set(ylim=(0.47, 1.02), yticks=np.arange(5, 11) / 10)
            else:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color=GRID, lw=0.45)
            ax.set_axisbelow(True)
            handles, chance_lines = [], {}
            for key, colour, marker, style in curves:
                data = rows.loc[key].loc[list(CONDITIONS)]
                if "chance" in data:
                    (chance,) = data.chance.unique()
                    if chance not in chance_lines:
                        chance_lines[chance] = ax.axhline(
                            chance, color=CHANCE, lw=0.8, ls=DASH if j == 1 else style, zorder=2
                        )
                y = data.rate.to_numpy()
                positions = x if offsets is None else x + offsets[colour]
                ax.errorbar(
                    positions,
                    y,
                    yerr=[y - data.low, data.high - y],
                    fmt="none",
                    color=colour,
                    elinewidth=0.63,
                    capsize=1.35,
                    capthick=0.63,
                    zorder=3,
                )
                (line,) = ax.plot(
                    positions,
                    y,
                    color=colour,
                    marker=marker,
                    lw=1,
                    ms=3.05,
                    ls=style,
                    mfc="white" if style == "--" else colour,
                    mew=0.65,
                    zorder=4 if marker == "o" else 3,
                )
                handles.append(line)
            if i == 0:
                legend(ax, j, [*handles, *chance_lines.values()])


def accuracy_legend(ax, column, handles):
    if column == 1:
        labels = (*[label for _, label, _ in AUC_STYLES], "Chance")
    else:
        labels = ("Top 1", "Top 2", "Chance (Top 1)", "Chance (Top 2)")
    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.012, (0.20, 0.08, 0.265)[column]),
        ncol=3 if column == 1 else 2,
        fontsize=5.6,
        handlelength=1.7,
        handletextpad=0.4,
        columnspacing=1,
        labelspacing=0.36,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=1,
    )


# Physical layout, in mm. Each panel is also exported separately at its final size.
