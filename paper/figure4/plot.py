#!/usr/bin/env python
"""Figure 4: free-running search, stopping and choice, without latent evidence."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figure1.plot import heading, set_style
from paper.figure4.analyze import OUT as DATA
from paper.figures2_6.common import FIGURES
from paper.figures2_6.plot_common import clean, grid, save
from paper.style import (
    COLORS,
    CONDITION_NAMES,
    INK,
    LABELS,
    MODEL_LINES,
    MONKEY_MARKERS,
    PAPER_MODELS,
    condition_handles,
    legend,
    model_handles,
    monkey_label,
)

OUT = FIGURES / "figure4"
QUALITY_COLORS = {"top1": INK, "top2": "#777777"}
MODELS = PAPER_MODELS
NON_DDM = MODELS[0]
SOURCES_ORDER = ("real", *MODELS)
LINE_STYLES = MODEL_LINES


def table(name):
    data = pd.read_csv(DATA / f"freerun_{name}.csv")
    return data.loc[data.source.isin(SOURCES_ORDER)]


def source_handles(monkey):
    return [
        Line2D([], [], color=INK, marker=MONKEY_MARKERS[monkey], ls="none", ms=2.6, label="Observed"),
        *model_handles(),
    ]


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
            ax.vlines(x, lower, upper, color=color, lw=0.55, alpha=0.8)
            ax.plot(
                x,
                values.loc[valid, "mean"],
                ls="none",
                marker=MONKEY_MARKERS[monkey],
                ms=2.7,
                mew=0.45,
                color=color,
                zorder=4,
            )
        else:
            ax.plot(part.x, values["mean"], color=color, lw=0.85, ls=LINE_STYLES[source])
            ax.fill_between(part.x, values.lower, values.upper, color=color, alpha=0.06, lw=0)
    if limits is not None:
        ax.set_ylim(*limits)


def count_distribution(fig, rect):
    data = table("counts")
    axes = grid(fig, rect, 2, 5, left=0.045, right=0.008, gap_x=0.037, gap_y=0.20, bottom=0.12, top=0.045)
    maximum = int(data.x.max())
    ymax = min(1.0, float(data.upper.max()) * 1.08)
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)]
            curves(ax, rows, monkey, condition, min_n=0)
            ax.set_xlim(-0.6, maximum + 0.6)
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
    axes = grid(fig, rect, 1, 2, left=0.06, right=0.01, gap_x=0.13, bottom=0.20, top=0.04)
    for ax, monkey in zip(axes[0], GROUPS):
        for condition in CONDITIONS:
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)]
            curves(ax, rows, monkey, condition)
        monkey_label(ax, monkey)
        ax.set_xlabel("Fixations")
        ax.set_ylabel("Distinct nodes visited")
        ax.set_xlim(0.7, 15.3)
        ax.set_xticks([1, 5, 10, 15])
        ax.set_ylim(0, 14)
        ax.set_yticks([0, 7, 14])
    legend(axes[0, 0], condition_handles(), loc="lower right", ncol=3, fontsize=4.9)
    legend(axes[0, 1], source_handles("Yaya"), loc="lower right", fontsize=4.9)


def reward_guidance(fig, rect):
    data = table("conditional")
    axes = grid(fig, rect, 2, 3, left=0.06, right=0.01, gap_x=0.10, gap_y=0.24, bottom=0.12, top=0.04)
    for i, monkey in enumerate(GROUPS):
        for j, (metric, label) in enumerate(
            (("root_down", "Root → child"), ("middle_down", "Middle → child"), ("cross_side", "Cross-side"))
        ):
            ax = axes[i, j]
            for condition in CONDITIONS:
                rows = data.loc[
                    data.monkey.eq(monkey) & data.condition.eq(condition) & data.metric.eq(metric)
                ]
                curves(ax, rows, monkey, condition, limits=(0, 1))
            ax.set_xlim(0.7, 6.3)
            ax.set_xticks(range(1, 7))
            ax.set_xlabel("Node reward", fontsize=5.8, labelpad=2)
            ax.set_title(label, fontsize=5.8, pad=3)
            ax.set_ylabel((monkey + "\n") + "P(next move)" if j == 0 else "P(next move)", fontsize=5.8)
            clean(ax, True)
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=5.3)
    legend(axes[0, 0], condition_handles(), loc="lower right", ncol=3, fontsize=4.8)
    legend(axes[0, 2], source_handles("Xixi"), loc="upper right", fontsize=4.8)


def reward_guidance_residual(fig, rect):
    data = table("reward_residuals")
    included = data.loc[data.n.ge(20)]
    low = min(0, included.lower.min() * 100)
    high = max(0, included.upper.max() * 100)
    padding = 0.1 * (high - low)
    bottom = low - padding
    limits = (bottom, bottom + (high + padding - bottom) / 0.72)
    axes = grid(fig, rect, 2, 3, left=0.07, right=0.01, gap_x=0.11, gap_y=0.19, bottom=0.11, top=0.06)
    for i, monkey in enumerate(GROUPS):
        for j, (metric, label) in enumerate(
            (("root_down", "Root → child"), ("middle_down", "Middle → child"), ("cross_side", "Cross-side"))
        ):
            ax = axes[i, j]
            ax.axhline(0, color="#888888", ls=":", lw=0.6)
            for condition in CONDITIONS:
                for model in MODELS:
                    part = data.loc[
                        data.monkey.eq(monkey)
                        & data.metric.eq(metric)
                        & data.condition.eq(condition)
                        & data.source.eq(model)
                    ].sort_values("x")
                    values = part[["mean", "lower", "upper"]].where(part.n.ge(20), axis=0) * 100
                    color = COLORS[condition]
                    ax.plot(
                        part.x,
                        values["mean"],
                        color=color,
                        ls=LINE_STYLES[model],
                        marker=MONKEY_MARKERS[monkey],
                        ms=2.2,
                        mew=0.6,
                        lw=0.8,
                        mfc="white" if model == "forgetting" else color,
                    )
                    ax.fill_between(part.x, values.lower, values.upper, color=color, alpha=0.08, lw=0)
            panel = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric)]
            star_offsets = {NON_DDM: -0.08, "forgetting": 0.08}
            for model in MODELS:
                for condition_index, condition in enumerate(CONDITIONS):
                    y = 0.965 - condition_index * 0.045
                    selected = panel.loc[
                        panel.source.eq(model) & panel.condition.eq(condition) & panel.significant
                    ]
                    for x in selected.x:
                        ax.plot(
                            x + star_offsets[model],
                            y,
                            marker="*",
                            ls="none",
                            transform=ax.get_xaxis_transform(),
                            ms=3.6,
                            mew=0.6,
                            color=COLORS[condition],
                            mfc="white" if model == "forgetting" else COLORS[condition],
                            clip_on=True,
                        )
            ax.set_xlim(0.7, 6.3)
            ax.set_xticks(range(1, 7))
            ax.set_ylim(*limits)
            if i == 0:
                ax.set_title(label, fontsize=6.5, pad=4)
            else:
                ax.set_xlabel("Node reward", fontsize=6)
            if j == 0:
                ax.set_ylabel(monkey + "\nΔ probability (pp)", fontsize=6)
    legend(axes[0, 0], condition_handles(), loc="upper right", ncol=3, fontsize=5)
    legend(
        axes[0, 2],
        [
            Line2D(
                [],
                [],
                color=INK,
                ls=LINE_STYLES[model],
                marker="*",
                ms=4,
                mfc="white" if model == "forgetting" else INK,
                label="DDM" if model == "forgetting" else "Non-DDM",
            )
            for model in MODELS
        ],
        loc="upper right",
        fontsize=5,
    )


def supplementary():
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    rect = (0.07, 0.08, 0.87, 0.86)
    heading(fig, rect, "c", "")
    reward_guidance_residual(fig, rect)
    save(fig, OUT / "supplementary/reward_guidance_residuals")
    from paper.figures2_6.captions import CAPTIONS

    (OUT / "figure4_caption.md").write_text(CAPTIONS[4])


def conditional_stop(fig, rect):
    data = table("conditional")
    axes = grid(fig, rect, 1, 2, left=0.12, right=0.01, gap_x=0.22, bottom=0.18, top=0.05)
    for ax, monkey in zip(axes[0], GROUPS):
        for condition in CONDITIONS:
            rows = data.loc[
                data.monkey.eq(monkey) & data.condition.eq(condition) & data.metric.eq("path_reward_stop")
            ]
            curves(ax, rows, monkey, condition, limits=(0, 1))
        monkey_label(ax, monkey)
        ax.set_xlim(-0.18, 2.18)
        ax.set_xticks([0, 1, 2], ["3–7", "8–10", "11–18"], fontsize=5.2)
        ax.set_xlabel("Visited path reward", fontsize=5.8, labelpad=2)
        ax.set_ylabel("P(stop)", fontsize=5.8)
        clean(ax, True)
        ax.set_yticks([0, 0.5, 1])
    legend(axes[0, 0], condition_handles(), loc="upper left", ncol=2, fontsize=4.7)
    legend(axes[0, 1], source_handles("Yaya"), loc="center left", fontsize=4.7, bbox_to_anchor=(0.02, 0.40))


def choice_quality(fig, rect):
    data = table("quality")
    axes = grid(fig, rect, 1, 2, left=0.13, right=0.01, gap_x=0.19, bottom=0.18, top=0.05)
    for ax, monkey in zip(axes[0], GROUPS):
        for metric, color in QUALITY_COLORS.items():
            for s, source in enumerate(SOURCES_ORDER):
                rows = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric) & data.source.eq(source)]
                rows = rows.set_index("condition").loc[list(CONDITIONS)]
                x = np.arange(5) + (s - (len(SOURCES_ORDER) - 1) / 2) * 0.11
                if source != "real":
                    ax.plot(x, rows["mean"], color=color, lw=0.75, ls=LINE_STYLES[source])
                for position, (_, row) in zip(x, rows.iterrows()):
                    ax.vlines(position, row.lower, row.upper, color=color, lw=0.55)
                    if source == "real":
                        ax.plot(
                            position,
                            row["mean"],
                            marker=MONKEY_MARKERS[monkey],
                            ls="none",
                            color=color,
                            ms=2.7,
                            mew=0.5,
                            zorder=4,
                        )
                    else:
                        ax.plot(
                            position,
                            row["mean"],
                            ls="none",
                            marker=MONKEY_MARKERS[monkey],
                            color=color,
                            mfc="white" if source == "forgetting" else color,
                            ms=2,
                            mew=0.55,
                        )
        ax.set_xlim(-0.4, 4.4)
        ax.set_xticks(range(5), ["No\nmask", *LABELS[1:]], rotation=35, ha="right", fontsize=4.9)
        ax.set_ylabel("Choice rate", fontsize=5.8)
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=5.2, pad=1.5)
        monkey_label(ax, monkey)
        ax.set_xlabel("Contrast", fontsize=5.8, labelpad=1.5)
    legend(axes[0, 0], source_handles("Xixi"), loc="lower left", ncol=2, fontsize=4.5)
    legend(
        axes[0, 1],
        [
            Line2D([], [], color=color, lw=1, label="Top-1" if metric == "top1" else "Top-2")
            for metric, color in QUALITY_COLORS.items()
        ],
        loc="lower left",
        fontsize=4.8,
    )


PANELS = [
    ("a", count_distribution),
    ("b", coverage),
    ("c", reward_guidance),
    ("d", conditional_stop),
    ("e", choice_quality),
]
LAYOUT = [
    (0.055, 0.765, 0.91, 0.205),
    (0.055, 0.620, 0.91, 0.110),
    (0.055, 0.370, 0.91, 0.215),
    (0.055, 0.205, 0.91, 0.130),
    (0.055, 0.035, 0.91, 0.130),
]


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
        rect = (0.055, 0.08, 0.91, 0.86)
        heading(fig, rect, letter, "")
        function(fig, rect)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    supplementary()
    from paper.figures2_6.captions import CAPTIONS

    (OUT / "figure4_caption.md").write_text(CAPTIONS[4])
    manifest = dict(
        figure="figure4_generative_behavior",
        models=list(MODELS),
        subset="test",
        panels={letter: function.__name__ for letter, function in PANELS},
        supplementary={"reward_guidance_residuals": "real minus simulated reward-guided probabilities"},
        source_manifest=str(DATA / "freerun_sources.json"),
        visual_encoding=dict(
            contrast_colors=COLORS,
            monkey_markers=MONKEY_MARKERS,
            choice_quality=dict(
                layout="one axis per monkey, Top-1 and Top-2 overlaid", metric_colors=QUALITY_COLORS
            ),
            observed="markers",
            model_lines=LINE_STYLES,
            legends="inside axes",
        ),
        formats=["png", "pdf", "svg"],
        width_mm=183,
        height_mm=300,
        png_dpi=450,
    )
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reward-residuals-only",
        action="store_true",
        help="Render only the supplemental difference panel.",
    )
    args = parser.parse_args()
    if args.reward_residuals_only:
        supplementary()
    else:
        run()
