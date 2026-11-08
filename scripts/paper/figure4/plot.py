#!/usr/bin/env python
"""Figure 4: free-running search, stopping and choice, without latent evidence."""

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.paper.figure1.plot import set_style, heading
from scripts.paper.figures2_6.common import CONDITIONS, FIGURES, GROUPS
from scripts.paper.figures2_6.plot_common import clean, grid, save
from scripts.paper.figure4.analyze import OUT as DATA, SOURCES_ORDER, MODELS, NON_DDM
from scripts.paper.style import (
    COLORS, CONDITION_NAMES, LABELS, MONKEY_MARKERS, INK,
    condition_handles, legend, monkey_label,
)

OUT = FIGURES / "figure4"
QUALITY_COLORS = {"top1": INK, "top2": "#777777"}
LINE_STYLES = {"no_forgetting": "-", "forgetting": "--", NON_DDM: ":"}


def table(name):
    return pd.read_csv(DATA / f"freerun_{name}.csv")


def source_handles(monkey):
    return [Line2D([], [], color=INK, marker=MONKEY_MARKERS[monkey], ls="none", ms=2.6, label="Observed"),
            Line2D([], [], color=INK, lw=.85, ls="-", label="No forgetting"),
            Line2D([], [], color=INK, lw=.85, ls="--", label="Forgetting"),
            Line2D([], [], color=INK, lw=.85, ls=":", label="Non-DDM")]


def curves(ax, rows, monkey, condition, min_n=20, *, limits=None):
    """Real markers and model line styles share the condition color."""
    color = COLORS[condition]
    for source in SOURCES_ORDER:
        part = rows.loc[rows.source.eq(source)].sort_values("x")
        valid = part.n.ge(min_n) & part["mean"].notna()
        values = part[["mean", "lower", "upper"]].where(valid, axis=0)
        if source == "real":
            x = part.loc[valid, "x"].to_numpy(float)
            lower = values.loc[valid, "lower"].to_numpy(float)
            upper = values.loc[valid, "upper"].to_numpy(float)
            ax.vlines(x, lower, upper, color=color, lw=.55, alpha=.8)
            ax.plot(x, values.loc[valid, "mean"], ls="none", marker=MONKEY_MARKERS[monkey],
                    ms=2.7, mew=.45, color=color, zorder=4)
        else:
            ax.plot(part.x, values["mean"], color=color, lw=.85,
                    ls=LINE_STYLES[source])
            ax.fill_between(part.x, values.lower, values.upper, color=color, alpha=.06, lw=0)
    if limits is not None:
        ax.set_ylim(*limits)


def count_distribution(fig, rect):
    data = table("counts")
    axes = grid(fig, rect, 2, 5, left=.045, right=.008, gap_x=.037,
                gap_y=.20, bottom=.12, top=.045)
    maximum = int(data.x.max())
    ymax = min(1., float(data.upper.max()) * 1.08)
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)]
            curves(ax, rows, monkey, condition, min_n=0)
            ax.set_xlim(-.6, maximum + .6)
            ax.set_xticks([0, 10, 20, 30] if maximum <= 35 else [0, 20, 40, maximum])
            ax.set_ylim(0, ymax)
            clean(ax, True)
            ax.tick_params(labelsize=5.1, pad=1.5, labelleft=j == 0)
            if j == 0:
                ax.set_ylabel(monkey + "\nProbability", fontsize=5.8)
            if i == 0:
                ax.set_title(CONDITION_NAMES[condition], color=COLORS[condition], fontsize=6, pad=3)
            else:
                ax.set_xlabel("Fixations", fontsize=5.8, labelpad=2)
    legend(axes[0, -1], source_handles("Xixi"), loc="upper right", fontsize=4.7)


def coverage(fig, rect):
    data = table("coverage")
    axes = grid(fig, rect, 1, 2, left=.06, right=.01, gap_x=.13, bottom=.20, top=.04)
    for ax, monkey in zip(axes[0], GROUPS):
        for condition in CONDITIONS:
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)]
            curves(ax, rows, monkey, condition)
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixations")
        ax.set_ylabel("Distinct nodes visited")
        ax.set_xlim(.7, 15.3)
        ax.set_xticks([1, 5, 10, 15])
        ax.set_ylim(0, 14)
        ax.set_yticks([0, 7, 14])
    legend(axes[0, 0], condition_handles(), loc="lower right", ncol=3, fontsize=4.9)
    legend(axes[0, 1], source_handles("Yaya"), loc="lower right", fontsize=4.9)


def reward_guidance(fig, rect):
    data = table("conditional")
    axes = grid(fig, rect, 2, 3, left=.06, right=.01, gap_x=.10,
                gap_y=.24, bottom=.12, top=.04)
    for i, monkey in enumerate(GROUPS):
        for j, (metric, label) in enumerate((("root_down", "Root → child"),
                                             ("middle_down", "Middle → child"),
                                             ("cross_side", "Cross-side"))):
            ax = axes[i, j]
            for condition in CONDITIONS:
                rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition) & data.metric.eq(metric)]
                curves(ax, rows, monkey, condition, limits=(0, 1))
            ax.set_xlim(.7, 6.3)
            ax.set_xticks(range(1, 7))
            ax.set_xlabel("Node reward", fontsize=5.8, labelpad=2)
            ax.set_title(label, fontsize=5.8, pad=3)
            ax.set_ylabel((monkey + "\n") + "P(next move)" if j == 0 else "P(next move)", fontsize=5.8)
            clean(ax, True)
            ax.set_yticks([0, .5, 1])
            ax.tick_params(labelsize=5.3)
    legend(axes[0, 0], condition_handles(), loc="lower right", ncol=3, fontsize=4.8)
    legend(axes[0, 2], source_handles("Xixi"), loc="upper right", fontsize=4.8)


def reward_guidance_residual(fig, rect):
    data = table("reward_residuals")
    included = data.loc[data.n.ge(20)]
    low = min(0, included.lower.min() * 100)
    high = max(0, included.upper.max() * 100)
    padding = .1 * (high - low)
    bottom = low - padding
    limits = (bottom, bottom + (high + padding - bottom) / .72)
    axes = grid(fig, rect, 2, 3, left=.07, right=.01, gap_x=.11,
                gap_y=.19, bottom=.11, top=.06)
    for i, monkey in enumerate(GROUPS):
        for j, (metric, label) in enumerate((("root_down", "Root → child"),
                                             ("middle_down", "Middle → child"),
                                             ("cross_side", "Cross-side"))):
            ax = axes[i, j]
            ax.axhline(0, color="#888888", ls=":", lw=.6)
            for condition in CONDITIONS:
                for model in MODELS:
                    part = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric)
                                    & data.condition.eq(condition) & data.source.eq(model)].sort_values("x")
                    values = part[["mean", "lower", "upper"]].where(part.n.ge(20), axis=0) * 100
                    color = COLORS[condition]
                    ax.plot(part.x, values["mean"], color=color, ls=LINE_STYLES[model],
                            marker=MONKEY_MARKERS[monkey], ms=2.2, mew=.6, lw=.8,
                            mfc="white" if model == "forgetting" else color)
                    ax.fill_between(part.x, values.lower, values.upper, color=color, alpha=.08, lw=0)
            panel = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric)]
            star_offsets = {NON_DDM: -.16, "no_forgetting": 0., "forgetting": .16}
            for model in MODELS:
                for condition_index, condition in enumerate(CONDITIONS):
                    y = .965 - condition_index * .045
                    selected = panel.loc[panel.source.eq(model) & panel.condition.eq(condition) & panel.significant]
                    for x in selected.x:
                        ax.plot(x + star_offsets[model], y, marker="*", ls="none",
                                transform=ax.get_xaxis_transform(), ms=3.6, mew=.6, color=COLORS[condition],
                                mfc="white" if model == "forgetting" else COLORS[condition], clip_on=True)
            ax.set_xlim(.7, 6.3)
            ax.set_xticks(range(1, 7))
            ax.set_ylim(*limits)
            if i == 0:
                ax.set_title(label, fontsize=6.5, pad=4)
            else:
                ax.set_xlabel("Node reward", fontsize=6)
            if j == 0:
                ax.set_ylabel(monkey + "\nΔ probability (pp)", fontsize=6)
    legend(axes[0, 0], condition_handles(), loc="upper right", ncol=3, fontsize=5)
    legend(axes[0, 2], [Line2D([], [], color=INK, ls=style, marker="*", ms=4,
                             mfc=fill, label=label) for style, fill, label in
                        ((":", INK, "Non-DDM"), ("-", INK, "No forgetting"), ("--", "white", "Forgetting"))],
           loc="upper right", fontsize=5)


def supplementary():
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    rect = (.07, .08, .87, .86)
    heading(fig, rect, "c", "")
    reward_guidance_residual(fig, rect)
    save(fig, OUT / "supplementary/reward_guidance_residuals")
    from scripts.paper.figures2_6.captions import CAPTIONS
    (OUT / "figure4_caption.md").write_text(CAPTIONS[4])


def conditional_stop(fig, rect):
    data = table("conditional")
    axes = grid(fig, rect, 1, 2, left=.12, right=.01, gap_x=.22, bottom=.18, top=.05)
    for ax, monkey in zip(axes[0], GROUPS):
        for condition in CONDITIONS:
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)
                            & data.metric.eq("path_reward_stop")]
            curves(ax, rows, monkey, condition, limits=(0, 1))
        monkey_label(ax, monkey)
        ax.set_xlim(-.18, 2.18)
        ax.set_xticks([0, 1, 2], ["3–7", "8–10", "11–18"], fontsize=5.2)
        ax.set_xlabel("Visited path reward", fontsize=5.8, labelpad=2)
        ax.set_ylabel("P(stop)", fontsize=5.8)
        clean(ax, True)
        ax.set_yticks([0, .5, 1])
    legend(axes[0, 0], condition_handles(), loc="upper left", ncol=2, fontsize=4.7)
    legend(axes[0, 1], source_handles("Yaya"), loc="center left", fontsize=4.7,
           bbox_to_anchor=(.02, .40))


def choice_quality(fig, rect):
    data = table("quality")
    axes = grid(fig, rect, 1, 2, left=.13, right=.01, gap_x=.19, bottom=.18, top=.05)
    for ax, monkey in zip(axes[0], GROUPS):
        for metric, color in QUALITY_COLORS.items():
            for s, source in enumerate(SOURCES_ORDER):
                rows = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric) & data.source.eq(source)]
                rows = rows.set_index("condition").loc[list(CONDITIONS)]
                x = np.arange(5) + (s - (len(SOURCES_ORDER) - 1) / 2) * .11
                if source != "real":
                    ax.plot(x, rows["mean"], color=color, lw=.75,
                            ls=LINE_STYLES[source])
                for position, (_, row) in zip(x, rows.iterrows()):
                    ax.vlines(position, row.lower, row.upper, color=color, lw=.55)
                    if source == "real":
                        ax.plot(position, row["mean"], marker=MONKEY_MARKERS[monkey], ls="none",
                                color=color, ms=2.7, mew=.5, zorder=4)
                    else:
                        ax.plot(position, row["mean"], ls="none", marker=MONKEY_MARKERS[monkey],
                                color=color, mfc="white", ms=2, mew=.55)
        ax.set_xlim(-.4, 4.4)
        ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], rotation=35, ha="right", fontsize=4.9)
        ax.set_ylabel("Choice rate", fontsize=5.8)
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_yticks([0, .5, 1])
        ax.tick_params(labelsize=5.2, pad=1.5)
        monkey_label(ax, monkey)
        ax.set_xlabel("Contrast", fontsize=5.8, labelpad=1.5)
    legend(axes[0, 0], source_handles("Xixi"), loc="lower left", ncol=2, fontsize=4.5)
    legend(axes[0, 1], [Line2D([], [], color=color, lw=1, label="Top-1" if metric == "top1" else "Top-2")
                        for metric, color in QUALITY_COLORS.items()], loc="lower left", fontsize=4.8)


PANELS = [("a", count_distribution), ("b", coverage), ("c", reward_guidance),
          ("d", conditional_stop), ("e", choice_quality)]
LAYOUT = [(.055, .765, .91, .205), (.055, .620, .91, .110),
          (.055, .370, .91, .215), (.055, .205, .91, .130), (.055, .035, .91, .130)]


def archive_previous():
    """Keep the superseded conditional-prediction Figure 4 outside the active panels."""
    main = OUT / "figure4_model_and_prediction"
    if not main.with_suffix(".png").exists():
        return
    archive = OUT / "supplementary/historical_prediction"
    archive.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        main.with_suffix("." + suffix).rename(archive / main.with_suffix("." + suffix).name)
    for path in (OUT / "panels").glob("*"):
        target = archive / "panels" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
    caption = OUT / "figure4_caption.md"
    if caption.exists():
        caption.rename(archive / caption.name)


def run():
    set_style()
    archive_previous()
    fig = plt.figure(figsize=(183 / 25.4, 300 / 25.4))
    for (letter, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, "")
        function(fig, rect)
    save(fig, OUT / "figure4_generative_behavior")
    for letter, function in PANELS:
        height = 108 if function in (count_distribution, reward_guidance) else 75
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (.055, .08, .91, .86)
        heading(fig, rect, letter, "")
        function(fig, rect)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    supplementary()
    from scripts.paper.figures2_6.captions import CAPTIONS
    (OUT / "figure4_caption.md").write_text(CAPTIONS[4])
    manifest = dict(
        figure="figure4_generative_behavior", models=list(MODELS), subset="test",
        panels={letter: function.__name__ for letter, function in PANELS},
        supplementary={"reward_guidance_residuals": "real minus simulated reward-guided probabilities"},
        source_manifest=str(DATA / "freerun_sources.json"),
        visual_encoding=dict(contrast_colors=COLORS, monkey_markers=MONKEY_MARKERS,
                             choice_quality=dict(layout="one axis per monkey, Top-1 and Top-2 overlaid", metric_colors=QUALITY_COLORS),
                             observed="markers", model_lines=LINE_STYLES,
                             legends="inside axes"),
        formats=["png", "pdf", "svg"], width_mm=183, height_mm=300, png_dpi=450,
    )
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward-residuals-only", action="store_true", help="Render only the supplemental difference panel.")
    args = parser.parse_args()
    if args.reward_residuals_only:
        supplementary()
    else:
        run()
