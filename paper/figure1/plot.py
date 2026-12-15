#!/usr/bin/env python
"""Draw Fig. 1 and its five panels from the reviewed real-behavior tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

from uncertainty.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import PercentFormatter

from paper.figure1.analyze import CONDITIONS, DATA_DIR, GROUPS
from paper.style import COLORS, INK, LABELS, MONKEY_MARKERS, condition_handles, legend, monkey_label
from uncertainty.task import make_geometry

FIGURE_DIR = ROOT / "figures/paper/figure1"
MARKERS = {"reference": "D", "c1": "o", "c0.25": "s", "c0.125": "^", "c0.0625": "v"}
GEOMETRY = make_geometry(1.0)
EDGES = sorted({(path[i - 1] if i else 0, node) for path in GEOMETRY.paths for i, node in enumerate(path)})


def set_style():
    # Liberation Sans is installed here and metrically compatible with Arial.
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "axes.titlesize": 7,
            "axes.titleweight": "normal",
            "axes.linewidth": 0.55,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "lines.linewidth": 0.8,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "mathtext.cal": "Liberation Sans:italic",
        }
    )


def axes_in(fig, rectangle, inner):
    x, y, w, h = rectangle
    a, b, c, d = inner
    return fig.add_axes([x + a * w, y + b * h, c * w, d * h])


def heading(fig, rect, letter, title):
    x, y, _, h = rect
    letter_gap = 3.5 / (fig.get_figwidth() * 25.4)
    fig.text(x - letter_gap, y + h + 0.003, letter, fontsize=8, weight="bold", va="bottom")


def shape(ax, value, center, radius=0.15, color=INK, linewidth=0.7, alpha=1.0):
    """Vector outline stimuli, consistent with the six documented value shapes."""
    center = np.asarray(center)
    if value == 3:
        patch = Circle(center, radius, fill=False)
    else:
        if value == 1:
            angles = np.pi / 2 + np.arange(10) * np.pi / 5
            radii = np.where(np.arange(10) % 2 == 0, radius, radius * 0.43)
            vertices = np.c_[np.cos(angles), np.sin(angles)] * radii[:, None]
        elif value == 2:
            vertices = radius * np.array([[0, 1], [-1, -1], [1, -1]])
        elif value == 4:
            angles = np.linspace(0, np.pi, 45)
            vertices = radius * np.c_[np.cos(angles), np.sin(angles) - 0.5]
        elif value == 5:
            vertices = radius * np.array([[0, 1], [-1, 0], [0, -1], [1, 0]])
        else:
            angles = np.pi / 2 + np.arange(5) * 2 * np.pi / 5
            vertices = radius * np.c_[np.cos(angles), np.sin(angles)]
        patch = Polygon(vertices + center, fill=False, closed=True)
    patch.set_edgecolor(color)
    patch.set_linewidth(linewidth)
    patch.set_alpha(alpha)
    ax.add_patch(patch)


def task_axes(ax, dark=False):
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-1.95, 1.95)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    if dark:
        ax.set_facecolor("#050505")


def draw_edges(ax, color="#A0A0A0", linewidth=0.6, selected=(), gap=0.0, path_color=INK):
    xy = GEOMETRY.coordinates
    highlighted = set(zip((0, *selected[:-1]), selected)) if len(selected) else set()
    for start, end in EDGES:
        on_path = (start, end) in highlighted
        direction = xy[end] - xy[start]
        direction /= np.linalg.norm(direction)
        points = np.array([xy[start] + gap * direction, xy[end] - gap * direction])
        ax.plot(
            *points.T, color=path_color if on_path else color, lw=1.5 if on_path else linewidth, zorder=1
        )


def draw_screen(ax, values, contrast=1.0, fixation=None, selected=(), centre_only=False):
    task_axes(ax, dark=True)
    if not centre_only:
        draw_edges(ax, color="#A53737", linewidth=0.45, selected=selected, gap=0.21, path_color="#56B4E9")
        for node, (position, value) in enumerate(zip(GEOMETRY.coordinates[1:], values), 1):
            shape(
                ax,
                value,
                position,
                radius=0.16,
                color="white",
                linewidth=0.55,
                alpha=1.0 if node == fixation else contrast,
            )
    ax.plot(0, 0, ".", color="white", ms=2)
    if fixation is not None:
        xy = GEOMETRY.coordinates[fixation]
        ax.add_patch(Circle(xy, 0.28, fill=False, ec="#56B4E9", lw=0.6))


def panel_a(fig, rect, data):
    heading(fig, rect, "a", "Eight paths through a reward tree")
    ax = axes_in(fig, rect, [0, 0.23, 1, 0.77])
    task_axes(ax)
    draw_edges(ax, selected=(1, 3, 7))
    for node, position in enumerate(GEOMETRY.coordinates):
        if node == 0:
            ax.plot(*position, ".", ms=3, color=INK)
            continue
        selected = node in (1, 3, 7)
        ax.add_patch(Circle(position, 0.205, fc="white", ec=INK, lw=0.9 if selected else 0.65, zorder=2))
        ax.text(*position, str(node), ha="center", va="center", fontsize=5.5, zorder=3)
    key = axes_in(fig, rect, [0.10, 0, 0.80, 0.21])
    key.set_xlim(0.4, 6.6)
    key.set_ylim(-0.65, 0.55)
    key.set_aspect("equal")
    key.axis("off")
    for value in range(1, 7):
        shape(key, value, (value, 0.18), 0.19)
        key.text(value, -0.38, str(value), ha="center", va="center", fontsize=6)


def panel_b(fig, rect, data):
    heading(fig, rect, "b", "Self-paced exploration and choice")
    labels = ("Fixate", "Explore", "Return", "Choose")
    example = data["example"]
    for i, label in enumerate(labels):
        screen = axes_in(fig, rect, [i * 0.255, 0.24, 0.235, 0.69])
        draw_screen(
            screen,
            example["node_values"],
            contrast=0.25,
            fixation=3 if i == 1 else (0 if i == 2 else None),
            selected=tuple(example["chosen_path"]) if i == 3 else (),
            centre_only=i == 0,
        )
        if i == 3:
            for node in example["chosen_path"]:
                screen.plot(*GEOMETRY.coordinates[node], "o", ms=2, mfc="#56B4E9", mec="white", mew=0.35)
        screen.text(
            0.5, 0.94, label, transform=screen.transAxes, color="white", ha="center", va="top", fontsize=5.2
        )
    arrows = axes_in(fig, rect, [0, 0, 1, 1])
    arrows.axis("off")
    for i in range(3):
        arrows.annotate(
            "",
            xy=(i * 0.255 + 0.253, 0.58),
            xytext=(i * 0.255 + 0.236, 0.58),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "->", "lw": 0.65, "mutation_scale": 5},
        )
    legend(arrows, condition_handles(), loc="lower center", ncol=5, fontsize=4.8)


def panel_c(fig, rect, data):
    from paper.figure1.side_choice import draw_panel

    draw_panel(fig, rect, data["side_choice_points"], data["side_choice_fits"])


def behavior_axes(fig, rect, row):
    ax = axes_in(fig, rect, [0, 0.57 if row == 0 else 0.08, 1, 0.41])
    ax.spines[["top", "right"]].set_visible(False)
    monkey_label(ax, tuple(GROUPS)[row])
    return ax


def panel_metric(fig, rect, data, metric, letter, title):
    heading(fig, rect, letter, title)
    for row, monkey in enumerate(GROUPS):
        ax = behavior_axes(fig, rect, row)
        summary = data["summary"].loc[
            (data["summary"].monkey == monkey) & (data["summary"].metric == metric)
        ]
        summary = summary.set_index("condition").loc[list(CONDITIONS)]
        sessions = data["sessions"].loc[data["sessions"].monkey.eq(monkey)]
        rng = np.random.default_rng(1234 + row)
        for x, condition in enumerate(CONDITIONS):
            part = sessions.loc[sessions.condition.eq(condition)]
            jitter = rng.uniform(-0.12, 0.12, len(part))
            ax.scatter(
                x + jitter,
                part[metric],
                s=7,
                marker=MONKEY_MARKERS[monkey],
                color=COLORS[condition],
                alpha=0.28,
                linewidths=0,
                zorder=2,
            )
            item = summary.loc[condition]
            error = np.array([[item["mean"] - item.lower], [item.upper - item["mean"]]])
            ax.plot(
                x,
                item["mean"],
                MONKEY_MARKERS[monkey],
                mfc=COLORS[condition],
                mec=INK,
                mew=0.4,
                ms=4,
                zorder=4,
            )
            # Draw the actual interval above the marker, including narrow CIs.
            ax.errorbar(
                x,
                item["mean"],
                yerr=error,
                fmt="none",
                ecolor=INK,
                elinewidth=0.7,
                capsize=2,
                capthick=0.7,
                zorder=5,
            )
        ax.plot(range(5), summary["mean"], lw=0.7, color="#555555", zorder=1)
        ax.set_xlim(-0.4, 4.45)
        ax.set_xticks(range(5), LABELS if row else [""] * 5)
        if metric == "optimal":
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_ylabel("Optimal choices")
        else:
            ax.set_ylim(0, 14)
            ax.set_yticks([0, 4, 8, 12])
            ax.set_ylabel("Fixations")
        if row:
            ax.set_xlabel("Contrast", labelpad=3)


def panel_d(fig, rect, data):
    heading(fig, rect, "d", "Path selection quality")
    for row, monkey in enumerate(GROUPS):
        ax = behavior_axes(fig, rect, row)
        rows = data["summary"].loc[data["summary"].monkey.eq(monkey)]
        sessions = data["sessions"].loc[data["sessions"].monkey.eq(monkey)]
        jitter_rng = np.random.default_rng(1234 + row)
        for metric, offset, style, filled in [("optimal", -0.085, "-", True), ("top2", 0.085, "--", False)]:
            summary = rows.loc[rows.metric.eq(metric)].set_index("condition").loc[list(CONDITIONS)]
            for x, condition in enumerate(CONDITIONS):
                part = sessions.loc[sessions.condition.eq(condition)]
                jitter = jitter_rng.uniform(-0.055, 0.055, len(part))
                ax.scatter(
                    x + offset + jitter,
                    part[metric],
                    s=6,
                    marker=MONKEY_MARKERS[monkey],
                    alpha=0.22,
                    facecolors=COLORS[condition] if filled else "none",
                    edgecolors=COLORS[condition],
                    linewidths=0.3,
                    zorder=2,
                )
                item = summary.loc[condition]
                ax.plot(
                    x + offset,
                    item["mean"],
                    MONKEY_MARKERS[monkey],
                    mfc=COLORS[condition] if filled else "white",
                    mec=COLORS[condition],
                    mew=0.85,
                    ms=4,
                    zorder=4,
                )
                midpoint = (item.lower + item.upper) / 2
                ax.errorbar(
                    x + offset,
                    midpoint,
                    yerr=(item.upper - item.lower) / 2,
                    fmt="none",
                    ecolor=INK,
                    elinewidth=0.6,
                    capsize=1.6,
                    capthick=0.6,
                    zorder=5,
                )
            ax.plot(np.arange(5) + offset, summary["mean"], lw=0.7, color="#555555", ls=style, zorder=1)
        ax.set_xlim(-0.4, 4.45)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel("Choice accuracy")
        ax.set_xticks(range(5), LABELS if row else [""] * 5)
        if row:
            ax.set_xlabel("Contrast", labelpad=3)
        else:
            handles = [
                Line2D([], [], color=INK, marker="o", mfc=INK, ls="-", ms=3, label="Top-1"),
                Line2D([], [], color=INK, marker="o", mfc="white", ls="--", ms=3, label="Top-2"),
            ]
            legend(ax, handles, loc="lower left", ncol=2)


def panel_e(fig, rect, data):
    panel_metric(fig, rect, data, "length", "e", "Exploration effort")


PANELS = {
    "a_task_structure": panel_a,
    "b_trial_sequence": panel_b,
    "c_psychometric_curves": panel_c,
    "d_path_quality": panel_d,
    "e_search_effort": panel_e,
}


def save(fig, output: Path, name: str, dpi: int):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=dpi)
    plt.close(fig)


def combined(data, output: Path, dpi: int):
    fig = plt.figure(figsize=(183 / 25.4, 170 / 25.4))
    rectangles = (
        (0.055, 0.785, 0.34, 0.18),
        (0.435, 0.785, 0.53, 0.18),
        (0.055, 0.465, 0.91, 0.255),
        (0.09, 0.035, 0.39, 0.355),
        (0.575, 0.035, 0.39, 0.355),
    )
    for function, rect in zip(PANELS.values(), rectangles):
        function(fig, rect, data)
    save(fig, output, "figure1_task_behavior", dpi)


def separate_panels(data, output: Path, dpi: int):
    panel_dir = output / "panels"
    panel_dir.mkdir(exist_ok=True)
    for name, function in PANELS.items():
        if name.startswith("c"):
            width, height, rect = 183, 65, (0.045, 0.14, 0.92, 0.79)
        elif name.startswith("b"):
            width, height, rect = 110, 40, (0.045, 0.08, 0.92, 0.84)
        elif name.startswith("a"):
            width, height, rect = 89, 55, (0.08, 0.08, 0.87, 0.84)
        else:
            width, height, rect = 89, 100, (0.15, 0.07, 0.78, 0.86)
        fig = plt.figure(figsize=(width / 25.4, height / 25.4))
        function(fig, rect, data)
        save(fig, panel_dir, name, dpi)


def write_caption(data, output: Path):
    info = data["metadata"]
    caption = f"""# Figure 1 | Task structure, visual information and behavioral performance

**a**, The task contains 14 reward-bearing nodes and eight three-node paths. The
highlighted path illustrates summation of node values. Six outline shapes encode
values 1–6; the central fixation point contributes no reward. **b**, Monkeys
initiated a trial centrally, explored freely, returned to the centre to terminate
exploration and confirmed a three-node path. Exploration had no fixed duration.
The condition key identifies no mask and the four masked contrasts. Unfixated shapes become more
transparent at lower contrast; the fixated shape becomes fully visible. Screens
are vector schematics, not luminance-calibrated reproductions.
**c**, Subtree-choice psychometric curves plot selection of a left-side path against
best-left-minus-best-right objective path reward. Each monkey has five curves:
no mask (grey) and four masked contrasts. Lines are two-parameter logistic fits
to unbinned real choices, with a free intercept for side bias. Points and vertical
lines are empirical fractions and 95% session-bootstrap intervals (trial bootstrap
for the single stored Xixi no-mask session); fitted curves have no confidence
bands. Only integer bins with n≥20 in the common −6…6 display range are drawn;
all bins remain in the source table. No zero-difference trials exist, so the
curve at zero is interpolation. This is subtree choice, not eight-path optimality.
**d**, Cumulative choice accuracy among the eight paths: Top-1 is selection of
a maximum-reward path; Top-2 is selection of a path with reward at least the
second-largest of the eight path rewards. Top-2 includes Top-1. All ties at each
cutoff count as correct, so more than two paths can qualify if the second-place
reward is tied. Filled markers/solid lines denote Top-1; open markers/dashed lines
denote Top-2. Both use the same legal trial denominator and show 95% bootstrap
intervals. All five conditions use the same display convention. **e**, Number of
deduplicated node visits per trial. In d/e, small points represent stored session
means within conditions; large points are the trial-weighted condition means.

Panels c–e derive from all {info['checks']['trial_count']:,} legal real trials
({info['checks']['visit_count']:,} node visits), with Yaya mask trials restricted to
reveal_radius = 2.4. The five ordered visual conditions are no mask and four masked contrasts;
no-mask trials are not merged into c=1. Error bars in d/e are pointwise 95% percentile bootstrap intervals
({info['bootstrap_samples']:,} draws, seed {info['seed']}); shared session draws
preserve pairing across mask contrasts. Xixi no-mask has one stored session
label: its interval uses trial bootstrap and does not measure between-session
uncertainty.
Visit counts are not elapsed time. All plotted behavior is real, not model-derived.
Across Figures 1–3, grey/blue/green/orange/purple identify No mask/c=1/0.25/0.125/0.0625; circles denote Xixi and squares Yaya. Keys are inside plotting axes; panel labels contain letters only. Methods and qualifications are provided here rather than in figure annotations.

## Source and style

- Source tables and exact denominators: `data/paper/figure1/`.
- Input hashes, eligibility and saved-result reconciliation: `metadata.json` and `inclusion.csv`.
- Schematic example: `example.json`; selected without using model fit or correctness.
- Width 183 mm, height 170 mm; 6–7 pt body/axis text, 8 pt panel letters;
  Liberation Sans (installed Arial-compatible font); embedded Type 42 PDF fonts.
- Vector PDF/SVG plus {data['dpi']} dpi PNG preview. No model fitting or TEST re-evaluation.
- Style reference: [Nature research figure guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/).

## 中文口径

Top1指选中任一并列最优路径；Top2是选中奖励不低于八条路径中奖励第二大值的路径，包含Top1以及第二名奖励的并列路径；两者分母都是全部合法trial，均不是模型预测准确率。均值按trial加权；浅色点为各session均值。
五个呈现条件统一展示：No mask及四个masked contrast，按同一顺序连线。无mask不与c=1合并。
Xixi no-mask的单个session标签不能证明只采集了一天，所以不给它伪造session误差。
b面板解释任务流程与五个呈现条件的颜色；示意屏幕不是显示器亮度校准结果。
c面板为左右子树选择曲线，含reference与四contrast。横轴是左右最佳路径奖励差，纵轴是选择左侧任一路径的概率；线为logistic描述性拟合，点及误差来自真实数据。它不等于八路径的最优率。
本图展示任务掌握程度与当前行为表现，不展示随训练日期变化的学习过程。
"""
    (output / "figure1_caption.md").write_text(caption)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    parser.add_argument("--dpi", type=int, default=450)
    args = parser.parse_args(argv)
    set_style()
    data = {
        "summary": pd.read_csv(args.data_dir / "summary.csv"),
        "sessions": pd.read_csv(args.data_dir / "sessions.csv"),
        "side_choice_points": pd.read_csv(args.data_dir / "side_choice_points.csv"),
        "side_choice_fits": pd.read_csv(args.data_dir / "side_choice_fits.csv"),
        "example": json.loads((args.data_dir / "example.json").read_text()),
        "metadata": json.loads((args.data_dir / "metadata.json").read_text()),
        "dpi": args.dpi,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined(data, args.output_dir, args.dpi)
    separate_panels(data, args.output_dir, args.dpi)
    write_caption(data, args.output_dir)
    print(args.output_dir / "figure1_task_behavior.png")


if __name__ == "__main__":
    main()
