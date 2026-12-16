"""Render the model diagram, validation trial and performance plots of Figure 2."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import STYLE, register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.stop_auc import AUC_STYLES
from uncertainty.paths import FIGURES

from .measurements import CONDITIONS, TABLES, collect, save_tables

OUTPUT = FIGURES / "paper" / "figure2"
INK = "#192733"
GREY = "#536576"
EDGE = "#93A6B3"
TEAL = "#007A76"
FOCUS = "#AD4160"
VIOLET = "#654E99"
CONTRASTS = ("#303F51", "#4476C2", "#068976", "#DF8219", "#883D83")
CERTAINTY = mpl.colors.LinearSegmentedColormap.from_list(
    "certainty", ["#F3F7F8", "#93D6CE", "#00766F"]
)

PLOT_STYLE = {
    **STYLE,
    "svg.hashsalt": "paper-figure2",
    "font.size": 6.4,
    "axes.labelsize": 6.4,
    "axes.titlesize": 7,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.6,
    "axes.titleweight": "bold",
    "axes.titlepad": 3.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 2,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.labelpad": 2.4,
    "legend.frameon": False,
    "legend.borderaxespad": 0.1,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.25,
    "lines.solid_capstyle": "round",
}


class Panel:
    """Place the same artwork on a single-panel or full-figure page, in mm from top left."""

    def __init__(self, fig, bounds, letter):
        self.fig = fig
        self.x, self.y, self.w, self.h = bounds
        self.ax = self.chart(0, 0, self.w, self.h)
        self.ax.set(xlim=(0, self.w), ylim=(self.h, 0))
        self.ax.set_axis_off()
        self.text(1.1, 2.8, letter, size=8, weight="bold", ha="left")

    def chart(self, x, y, w, h):
        width, height = self.fig.get_size_inches() * 25.4
        return self.fig.add_axes(
            [(self.x + x) / width, 1 - (self.y + y + h) / height, w / width, h / height]
        )

    def text(self, x, y, text, size=6.4, color=INK, weight="normal", ha="center", **kw):
        self.ax.text(
            x, y, text, ha=ha, va="center", fontsize=size, color=color, weight=weight, **kw
        )

    def arrow(self, start, end, color=GREY, lw=0.8):
        self.ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                mutation_scale=6,
                linewidth=lw,
                color=color,
            )
        )


def tree(p, geometry, origin, scale, *, focus=None, certainty=None, path=()):
    """Preserve the stimulus coordinates. Node colour encodes certainty only in c."""
    xy = origin + geometry.coordinates * [scale, -scale]
    radius = 1.38 if certainty is not None else 0.74
    edges = dict(
        (child, parent) for route in geometry.paths for parent, child in zip((0, *route), route)
    )
    for child, parent in edges.items():
        highlight = child in path
        p.ax.plot(
            *xy[[parent, child]].T,
            lw=1.65 if highlight else 0.8,
            color=VIOLET if highlight else EDGE,
            zorder=1,
        )
    for j, pos in enumerate(xy):
        r = radius if j else radius * 0.53
        color, border = ("white", GREY) if j else (INK, INK)
        if j and certainty is not None:
            c = np.clip(certainty[j - 1], 0, 1)
            color, border = CERTAINTY(c), TEAL if c > 0.2 else EDGE
        if j in path:
            color = border = VIOLET
        if focus == j:
            p.ax.add_patch(Circle(pos, r + 0.66, ec=FOCUS, fc="white", lw=1, zorder=2))
        p.ax.add_patch(Circle(pos, r, fc=color, ec=border, lw=0.65, zorder=3))
        if certainty is not None and j in (2, 6, 14):
            p.text(
                *pos, str(j), size=5.15, color="white" if c > 0.6 else INK, weight="bold", zorder=4
            )


def architecture(p, example):
    """One loop for continued search and an exit for the conditional path decision."""
    geom = example["geometry"]
    for x, text in [(14, "Observe"), (38, "Bayesian update"), (82, "Choose a path")]:
        p.text(x, 6, text, size=6.8, weight="bold")
    tree(p, geom, (14, 17), 3.05, focus=example["gaze"][2])
    p.arrow((24.6, 17), (29.2, 17))
    # One six-level marginal just before directly looking at node 14.
    for i, mass in enumerate(example["belief"][2, 13]):
        x = 31.5 + i * 2.6
        height = mass * 21
        p.ax.add_patch(Rectangle((x - 1, 22 - height), 2, height, facecolor=TEAL, lw=0))
        p.text(x, 23.8, str(i + 1), 5.1)
    p.ax.plot([30.2, 45.8], [22, 22], lw=0.55, color=INK)
    p.text(38, 26.9, "Reward at node 14", size=5.55, color=GREY)
    p.arrow((46.7, 17), (50.2, 17))
    p.ax.add_patch(
        Polygon([(51, 17), (58.5, 10.5), (66, 17), (58.5, 23.5)], fc="#F2F6F8", ec=GREY, lw=0.75)
    )
    p.text(58.5, 17, "Stop?", size=6.6, weight="bold")
    p.arrow((66.5, 17), (71.8, 17), VIOLET)
    p.text(69, 14.5, "Yes", color=VIOLET, size=6.1)
    tree(p, geom, (82, 17), 3.05, path=tuple(example["chosen"]))
    p.ax.plot([58.5, 58.5, 14, 14], [23.5, 32, 32, 29.5], lw=0.8, color=TEAL)
    p.arrow((14, 29.5), (14, 23.6), TEAL)
    p.text(
        36.3,
        32,
        "Next fixation",
        color=TEAL,
        weight="bold",
        bbox=dict(fc="white", ec="none", pad=2.2),
    )
    p.text(61.2, 27.5, "No", color=TEAL, size=6.1)


def observation(p, curves):
    handles = []
    for j, monkey in enumerate(MONKEYS):
        ax = p.chart(13 + 39 * j, 6.5, 34.2, 25.4)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xticks=[0, 0.5, 1],
            xticklabels=["0", "0.5", "1"],
            yticks=[0, 0.5, 1],
        )
        ax.set_title(monkey)
        ax.axhline(1 / 6, lw=0.55, ls=(0, (3, 2)), color=GREY, zorder=0)
        ax.text(0.035, 0.066, "Chance", va="center", fontsize=5.15, color=GREY)
        if j == 0:
            ax.set_ylabel("P(correct observation)", fontsize=6.15)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.tick_params(labelleft=False)
        for i, (condition, color) in enumerate(zip(CONDITIONS, CONTRASTS, strict=True)):
            group = curves.loc[(curves.monkey == monkey) & (curves.condition == condition)]
            ax.plot(
                group.relative_distance,
                group.p_correct,
                color=color,
                lw=0.92,
                ls="-" if i < 3 else (0, (3, 3)) if i == 3 else (0, (1.2, 2.6)),
            )
            # Interleave symbols on the three overlapping low-contrast curves.
            shape = ("", "", "o", "^", "s")[i]
            if shape:
                knots = group.iloc[[22 + 16 * (i - 2), 82 + 16 * (i - 2)]]
                ax.plot(
                    knots.relative_distance,
                    knots.p_correct,
                    marker=shape,
                    ls="none",
                    ms=2.9,
                    mew=0.28,
                    mec="white",
                    mfc=color,
                    zorder=6,
                )
            if j == 0:
                handles.append(
                    Line2D([], [], marker=shape, ms=2.35, mew=0, lw=1, color=color, label=condition)
                )
        if j == 0:
            ax.legend(
                handles=handles,
                loc="upper right",
                ncol=1,
                handlelength=1.35,
                handletextpad=0.4,
                labelspacing=0.12,
                borderpad=0.1,
                fontsize=5.4,
            )
    p.text(49.5, 37.9, "Relative distance")


def belief_sequence(p, data):
    p.text(6.5, 2.8, "Xixi   ·   c = 0.25", weight="bold", ha="left")
    p.text(31, 2.8, "Observed gaze   " + " → ".join(map(str, data["gaze"][1:])), ha="left", size=6)
    p.ax.add_patch(Circle((103, 2.8), 0.94, ec=FOCUS, fc="none", lw=0.9))
    p.text(105.6, 2.8, "Fixation", ha="left", size=6)
    p.text(139, 2.8, "Node certainty", ha="right", size=6)
    p.text(142.8, 2.8, "0", size=5.7)
    for i in range(100):
        p.ax.add_patch(Rectangle((145 + 0.31 * i, 2), 0.32, 1.6, ec="none", fc=CERTAINTY(i / 99)))
    p.ax.add_patch(Rectangle((145, 2), 31, 1.6, ec=EDGE, fc="none", lw=0.36))
    p.text(178.1, 2.8, "1", size=5.7)
    centres = np.linspace(23, 165, 5)
    for t, (x, fix) in enumerate(zip(centres, data["gaze"], strict=True)):
        if t:
            p.arrow((x - 21, 8.8), (x - 14.7, 8.8), EDGE, lw=0.65)
        title = f"Fixation {t}" if t else "Centre"
        p.text(x, 8.8, title, 6.6, weight="bold")
        tree(p, data["geometry"], (x, 20.1), 4.9, certainty=data["certainty"][t], focus=fix)
        # The small histogram tracks the same leaf throughout, including after the revisit.
        ax = p.chart(x - 11.5, 32.0, 23, 10.4)
        pmf = data["belief"][t, 13]
        ax.bar(np.arange(1, 7), pmf, width=0.74, color=TEAL, linewidth=0)
        ax.set(xlim=(0.5, 6.5), ylim=(0, 1.04), xticks=range(1, 7), yticks=[0, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(labelsize=5.4, pad=1.2, length=1.6)
        if t == 0:
            ax.set_ylabel("P(reward)", fontsize=5.8, labelpad=1)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False, labelleft=False)
    p.text(94, 48.6, "Reward at node 14")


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
            tuple((f"belief_search_stop_{metric}", TEAL, "o", style)
                  for metric, _, style in AUC_STYLES),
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
                ax.set(ylim=(.33, 1.02), yticks=np.arange(4, 11) / 10)
            else:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", color="#E2E8EB", lw=0.45)
            ax.set_axisbelow(True)
            handles, chance_lines = [], {}
            for key, colour, marker, style in curves:
                data = rows.loc[key].loc[list(CONDITIONS)]
                if "chance" in data:
                    (chance,) = data.chance.unique()
                    if chance not in chance_lines:
                        chance_lines[chance] = ax.axhline(
                            chance, color="#737c85", lw=.8, ls=":" if j == 1 else style, zorder=2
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
        bbox_to_anchor=(0.012, (0.20, 0.018, 0.265)[column]),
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
PANELS = {
    "a_model": (0, 0, 94, 40),
    "b_observation": (94, 0, 89, 40),
    "c_belief_updates": (0, 41, 183, 51),
    "d_validation": (0, 93, 183, 88),
}


def render(data, name=None):
    example, curves, performance_data = data
    calls = [
        (architecture, example),
        (observation, curves),
        (belief_sequence, example),
        (performance, performance_data),
    ]
    width, height = (183, 181) if name is None else PANELS[name][2:]
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    for (key, bounds), (draw, values) in zip(PANELS.items(), calls, strict=True):
        if name is None or name == key:
            panel = Panel(fig, bounds if name is None else (0, 0, width, height), key[0])
            draw(panel, values)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    register_fonts()
    data = collect()
    save_tables(*data, args.table_dir)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(PLOT_STYLE):
        for panel in [*PANELS, None]:
            fig = render(data, panel)
            for fmt in ("pdf", "svg", "png"):
                fig.savefig(args.output_dir / f"{panel or 'figure2'}.{fmt}", dpi=600)
            plt.close(fig)
    print(args.output_dir / "figure2.pdf")


if __name__ == "__main__":
    main()
