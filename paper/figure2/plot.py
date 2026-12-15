#!/usr/bin/env python
"""Figure 2: what a TRAIN-only transition model captures and misses."""
import argparse

import matplotlib

from uncertainty.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figure1.plot import axes_in, heading, set_style
from paper.figure2.analyze import MOTIFS, OUT
from paper.figures2_6.common import FIGURES
from paper.figures2_6.plot_common import clean, error, grid, save
from paper.style import (
    COLORS,
    CONDITION_NAMES,
    LABELS,
    MONKEY_MARKERS,
    condition_handles,
    legend,
    monkey_label,
)

DEST = FIGURES / "figure2"
MOTIF_LABELS = [
    "Descent",
    "Siblings",
    "Backtrack",
    "Within-side\nswitch",
    "Cross-side\nswitch",
    "Side return",
]


def table(name):
    return pd.read_csv(OUT / f"{name}.csv", low_memory=False)


def source_legend(ax):
    handles = [
        Line2D([], [], color="#333333", ls="-", label="Observed"),
        Line2D([], [], color="#333333", ls="--", label="Transition"),
    ]
    legend(ax, handles, loc="upper right")


def lines(ax, part, color, marker=None, min_n=20):
    for source, style in [("real", "-"), ("model", "--")]:
        rows = part.loc[part.source.eq(source) & part.n.ge(min_n)].sort_values("x")
        ax.plot(
            rows.x,
            rows["mean"],
            color=color,
            ls=style,
            lw=0.8,
            marker=marker,
            ms=2.2,
            mfc=color if source == "real" else "white",
            mew=0.65,
        )
        ax.fill_between(rows.x, rows.lower, rows.upper, color=color, alpha=0.09, lw=0)


def transition_heatmaps(fig, rect):
    data = table("transitions")
    axes = grid(fig, rect, 2, 5, left=0.045, right=0.05, gap_x=0.025, gap_y=0.10, bottom=0.10, top=0.05)
    cmap = LinearSegmentedColormap.from_list("white_orange", ["#FFFFFF", "#FD8D3C", "#A63603"])
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)]
            matrix = rows.pivot(index="source", columns="target", values="probability").reindex(
                index=range(1, 15), columns=range(1, 15)
            )
            im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            for boundary in (1.5, 5.5):
                ax.axhline(boundary, color="#AAAAAA", lw=0.3)
                ax.axvline(boundary, color="#AAAAAA", lw=0.3)
            ticks = [0, 3, 6, 9, 13]
            ax.set_xticks(ticks, [1, 4, 7, 10, 14])
            ax.set_yticks(ticks, [1, 4, 7, 10, 14])
            ax.tick_params(labelsize=4.8, length=1.4, pad=1.5, labelbottom=i == 1, labelleft=j == 0)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(CONDITION_NAMES[condition], fontsize=6, pad=4, color=COLORS[condition])
            else:
                ax.set_xlabel("Next node", fontsize=5.5, labelpad=2)
            if j == 0:
                ax.set_ylabel(monkey + "\nCurrent node", fontsize=6, labelpad=3)
    bar = fig.colorbar(im, cax=axes_in(fig, rect, [0.967, 0.17, 0.009, 0.66]), ticks=[0, 0.5, 1])
    bar.set_label("P", fontsize=5.8, labelpad=3)
    bar.ax.tick_params(labelsize=5.2, length=2, pad=2)
    bar.outline.set_linewidth(0.4)


def sequence_patterns(fig, rect):
    data = table("motif_tests")
    # Difference units are percentage points, rather than percent of the model rate.
    data[["mean", "lower", "upper"]] *= 100
    limit = np.ceil(np.abs(data[["lower", "upper"]].to_numpy()).max() / 5) * 5 + 5
    axes = grid(fig, rect, 1, 2, left=0.075, gap_x=0.15, bottom=0.20, top=0.03)
    for ax, monkey in zip(axes[0], GROUPS):
        ax.axhline(0, color="#888888", lw=0.6, ls=":")
        for j, condition in enumerate(CONDITIONS):
            rows = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)].set_index("metric")
            for k, metric in enumerate(MOTIFS):
                row = rows.loc[metric]
                x = k + (j - 2) * 0.12
                error(ax, x, row, COLORS[condition], MONKEY_MARKERS[monkey])
                if row.significant:
                    positive = row["mean"] > 0
                    ax.annotate(
                        "*",
                        (x, row.upper if positive else row.lower),
                        xytext=(0, 2 if positive else -2),
                        textcoords="offset points",
                        ha="center",
                        va="bottom" if positive else "top",
                        color=COLORS[condition],
                        fontsize=6,
                    )
        ax.set_xticks(range(6), MOTIF_LABELS, fontsize=5)
        ax.set_ylim(-limit, limit)
        monkey_label(ax, monkey)
        ax.set_ylabel("Δ motif rate (pp)", fontsize=6)
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=3)


def motif_rates(fig, rect):
    data = table("motifs")
    axes = grid(fig, rect, 1, 2, left=0.075, gap_x=0.15, bottom=0.20, top=0.03)
    for ax, monkey in zip(axes[0], GROUPS):
        for j, condition in enumerate(CONDITIONS):
            part = data.loc[data.monkey.eq(monkey) & data.condition.eq(condition)]
            for k, metric in enumerate(MOTIFS):
                base = k + (j - 2) * 0.12
                rows = part.loc[part.metric.eq(metric)].set_index("source")
                for source, dx in [("real", -0.022), ("model", 0.022)]:
                    r = rows.loc[source]
                    ax.vlines(base + dx, r.lower, r.upper, color=COLORS[condition], lw=0.5)
                    ax.plot(
                        base + dx,
                        r["mean"],
                        marker=MONKEY_MARKERS[monkey],
                        ms=2.6,
                        mew=0.65,
                        color=COLORS[condition],
                        mfc=COLORS[condition] if source == "real" else "white",
                    )
        ax.set_xticks(range(6), MOTIF_LABELS, fontsize=5.0)
        ax.set_ylim(0, 1)
        monkey_label(ax, monkey)
        clean(ax, True)
        ax.set_ylabel("Trials containing motif", fontsize=6)
    legend(axes[0, 0], condition_handles(), loc="upper left", ncol=3)
    source_legend(axes[0, 1])


def significance_rows(ax, rows, spacing=0.045):
    """Five compact, color-only rows inside the axes, aligned to tested x values."""
    for i, condition in enumerate(CONDITIONS):
        y = 0.965 - i * spacing
        selected = rows.loc[rows.condition.eq(condition) & rows.significant]
        for x in selected.x:
            ax.text(
                x,
                y,
                "*",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                color=COLORS[condition],
                fontsize=5,
                clip_on=True,
            )


def coverage_fraction(rows):
    """Display distinct nodes per completed fixation; retain count-based sources.

    At a fixed step, division by that step rescales both means and intervals
    equally. The paired t statistic, P value and Holm decisions are unchanged.
    """
    rows = rows.copy()
    selected = rows.metric.eq("unique")
    columns = rows.columns.intersection(["mean", "lower", "upper", "se", "sd", "mcse"])
    rows.loc[selected, columns] = rows.loc[selected, columns].div(rows.loc[selected, "x"], axis=0)
    return rows


def search_organization(fig, rect, absolute=False):
    trajectories = coverage_fraction(table("trajectories"))
    conditional = table("conditional")
    tests = None if absolute else coverage_fraction(table("search_tests"))
    axes = grid(
        fig,
        rect,
        1,
        4,
        left=0.06,
        right=0.005,
        gap_x=0.09,
        bottom=0.19,
        top=0.03,
    )
    for i, monkey in enumerate(GROUPS):
        for j, metric in enumerate(("unique", "cross_coverage")):
            ax = axes[0, 2 * i + j]
            data = trajectories if j == 0 else conditional
            differences = tests.loc[tests.metric.eq(metric)] if not absolute else None
            if j == 0:
                if not absolute:
                    differences = differences.loc[differences.x.le(15)]
            scale = 100
            if not absolute:
                ax.axhline(0, color="#888888", lw=0.6, ls=":")
            for condition in CONDITIONS:
                part = data.loc[
                    data.monkey.eq(monkey) & data.condition.eq(condition) & data.metric.eq(metric)
                ]
                if absolute:
                    lines(ax, part, COLORS[condition], MONKEY_MARKERS[monkey] if j else None)
                else:
                    rows = differences.loc[
                        differences.monkey.eq(monkey) & differences.condition.eq(condition)
                    ].sort_values("x")
                    ax.plot(
                        rows.x,
                        rows["mean"] * scale,
                        color=COLORS[condition],
                        lw=0.8,
                        marker=MONKEY_MARKERS[monkey],
                        ms=2.2,
                        mew=0.65,
                    )
                    ax.fill_between(
                        rows.x,
                        rows.lower * scale,
                        rows.upper * scale,
                        color=COLORS[condition],
                        alpha=0.12,
                        lw=0,
                    )
            if j == 0:
                monkey_label(ax, monkey)
                ax.set_xlabel("Fixations", fontsize=5.8)
                if absolute:
                    ax.set_ylabel("Distinct nodes / fixations", fontsize=5.8)
                    ax.set_ylim(0, 1)
                    clean(ax, True)
                else:
                    ax.set_ylabel("Δ distinct / fixations (pp)", fontsize=5.8)
                ax.set_xlim(0.5, 15.5)
                ax.set_xticks([1, 5, 10, 15])
            else:
                monkey_label(ax, monkey)
                ax.set_xlabel("Visited nodes (side)", fontsize=5.8)
                if absolute:
                    ax.set_ylabel("P(next visit on other side)", fontsize=5.8)
                    ax.set_ylim(0, 1)
                    clean(ax, True)
                else:
                    ax.set_ylabel("Δ switch (pp)", fontsize=5.8)
                ax.set_xticks([1, 3, 5, 7])
            if not absolute:
                significance_rows(ax, differences.loc[differences.monkey.eq(monkey)])
                # Use the same limits for both monkeys within each metric.
                low = min(0, differences.lower.min() * scale)
                high = max(0, differences.upper.max() * scale)
                padding = 0.10 * (high - low)
                bottom = low - padding
                # Keep the curve and its CI below the five significance rows.
                ax.set_ylim(bottom, bottom + (high - bottom) / 0.72)
    if absolute:
        legend(axes[0, 0], condition_handles(), loc="upper left", ncol=2, fontsize=4.8)
        source_legend(axes[0, -1])
    else:
        legend(
            axes[0, 1],
            condition_handles(),
            loc="upper left",
            ncol=2,
            fontsize=4.8,
            bbox_to_anchor=(0.02, 0.74),
        )


def reward_guidance(fig, rect):
    data = table("reward_absolute")
    axes = grid(fig, rect, 2, 3, left=0.07, right=0.01, gap_x=0.11, gap_y=0.19, bottom=0.11, top=0.06)
    titles = ["Root → child", "Middle → child", "Cross-side"]
    for i, monkey in enumerate(GROUPS):
        for j, metric in enumerate(("root_down", "middle_down", "reward_cross")):
            ax = axes[i, j]
            panel = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric)]
            for condition in CONDITIONS:
                for source in ("real", "model"):
                    rows = panel.loc[panel.condition.eq(condition) & panel.source.eq(source)].sort_values(
                        "x"
                    )
                    values = rows[["mean", "lower", "upper"]].where(rows.included, axis=0)
                    color = COLORS[condition]
                    if source == "real":
                        ax.vlines(rows.x, values.lower, values.upper, color=color, lw=0.55)
                        ax.plot(
                            rows.x,
                            values["mean"],
                            color=color,
                            ls="none",
                            marker=MONKEY_MARKERS[monkey],
                            ms=2.7,
                            mew=0.5,
                            zorder=4,
                        )
                    else:
                        ax.plot(rows.x, values["mean"], color=color, ls="--", lw=0.85)
                        ax.fill_between(rows.x, values.lower, values.upper, color=color, alpha=0.07, lw=0)
            ax.set_xlim(0.7, 6.3)
            ax.set_xticks(range(1, 7))
            ax.set_ylim(0, 1)
            clean(ax, True)
            ax.set_yticks([0, 0.5, 1])
            if i == 0:
                ax.set_title(titles[j], fontsize=6.5, pad=4)
            else:
                ax.set_xlabel("Node reward", fontsize=6)
            if j == 0:
                ax.set_ylabel(monkey + "\nP(next move)", fontsize=6)
    legend(axes[0, 0], condition_handles(), loc="lower right", ncol=3, fontsize=5)
    legend(
        axes[0, 2],
        [
            Line2D([], [], color="#333333", marker="o", ms=3, ls="none", label="Observed"),
            Line2D([], [], color="#333333", ls="--", label="Transition"),
        ],
        loc="upper right",
        fontsize=5,
    )


def reward_guidance_residual(fig, rect):
    data = table("reward_tests")
    included = data.loc[data.included]
    low = min(0, included.lower.min() * 100)
    high = max(0, included.upper.max() * 100)
    bottom = low - 0.10 * (high - low)
    axes = grid(fig, rect, 2, 3, left=0.07, right=0.01, gap_x=0.11, gap_y=0.19, bottom=0.11, top=0.06)
    titles = ["Root → child", "Middle → child", "Cross-side"]
    for i, monkey in enumerate(GROUPS):
        for j, metric in enumerate(("root_down", "middle_down", "reward_cross")):
            ax = axes[i, j]
            ax.axhline(0, color="#888888", lw=0.6, ls=":")
            panel = data.loc[data.monkey.eq(monkey) & data.metric.eq(metric)]
            for condition in CONDITIONS:
                part = panel.loc[panel.condition.eq(condition)].sort_values("x")
                values = part[["mean", "lower", "upper"]].where(part.included, axis=0) * 100
                ax.plot(
                    part.x,
                    values["mean"],
                    color=COLORS[condition],
                    marker=MONKEY_MARKERS[monkey],
                    ms=2.2,
                    lw=0.8,
                    mew=0.65,
                )
                ax.fill_between(
                    part.x, values.lower, values.upper, color=COLORS[condition], alpha=0.12, lw=0
                )
            significance_rows(ax, panel, spacing=0.045)
            ax.set_xlim(0.7, 6.3)
            ax.set_xticks(range(1, 7))
            ax.set_ylim(bottom, bottom + (high - bottom) / 0.72)
            if i == 0:
                ax.set_title(titles[j], fontsize=6.5, pad=4)
            else:
                ax.set_xlabel("Reward", fontsize=6)
            if j == 0:
                ax.set_ylabel(monkey + "\nΔ probability (pp)", fontsize=6)
    legend(axes[0, 1], condition_handles(), loc="upper right", ncol=3)


def supplementary():
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    rect = (0.07, 0.08, 0.87, 0.86)
    heading(fig, rect, "c", "")
    reward_guidance_residual(fig, rect)
    save(fig, DEST / "supplementary/reward_guidance_residuals")
    # Direct held-out predictive check; neither start nor total length is scored.
    pred = table("prediction")
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 130 / 25.4))
    for i, monkey in enumerate(GROUPS):
        for j, metric in enumerate(("nll", "top1")):
            ax = axes[i, j]
            for source, marker in [
                ("model", MONKEY_MARKERS[monkey]),
                ("frequency", MONKEY_MARKERS[monkey]),
            ]:
                for k, c in enumerate(CONDITIONS):
                    r = pred.loc[
                        pred.monkey.eq(monkey)
                        & pred.condition.eq(c)
                        & pred.subset.eq("test")
                        & pred.source.eq(source)
                        & pred.metric.eq(metric)
                    ].iloc[0]
                    error(ax, k + (-0.08 if source == "model" else 0.08), r, COLORS[c], marker)
                    if source == "frequency":
                        ax.lines[-1].set_markerfacecolor("white")
            ax.set_xticks(range(5), LABELS, fontsize=6)
            monkey_label(ax, monkey)
            if j:
                ax.set_ylim(0, 1)
                ax.set_ylabel("Accuracy")
                clean(ax, True)
            else:
                ax.set_ylabel("NLL")
                clean(ax)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.9, bottom=0.17, hspace=0.4, wspace=0.25)
    legend(
        axes[0, 1],
        [
            Line2D([], [], color="#333333", ls="none", marker="o", label="Transition"),
            Line2D([], [], color="#333333", ls="none", marker="o", mfc="white", label="Frequency"),
        ],
        loc="lower left",
    )
    save(fig, DEST / "supplementary/heldout_prediction")
    fig = plt.figure(figsize=(183 / 25.4, 92 / 25.4))
    motif_rates(fig, (0.07, 0.19, 0.87, 0.67))
    save(fig, DEST / "supplementary/motif_rates")
    fig = plt.figure(figsize=(183 / 25.4, 92 / 25.4))
    search_organization(fig, (0.07, 0.19, 0.87, 0.67), absolute=True)
    save(fig, DEST / "supplementary/search_organization_absolute")
    trajectory = table("trajectories")
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 85 / 25.4))
    for ax, monkey in zip(axes, GROUPS):
        for c in CONDITIONS:
            part = trajectory.loc[
                trajectory.monkey.eq(monkey) & trajectory.condition.eq(c) & trajectory.metric.eq("new")
            ]
            lines(ax, part, COLORS[c])
        monkey_label(ax, monkey)
        ax.set_xlabel("Completed visits")
        ax.set_ylabel("P(next node not yet visited)")
        ax.set_xlim(1, 15)
        ax.set_ylim(0, 1)
        clean(ax, True)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.89, bottom=0.25, wspace=0.25)
    legend(axes[0], condition_handles(), loc="lower left", ncol=3)
    source_legend(axes[1])
    save(fig, DEST / "supplementary/new_node_search")
    bouts = table("side_bouts")
    fig, axes = plt.subplots(2, 5, figsize=(183 / 25.4, 115 / 25.4), sharex=True, sharey=True)
    for i, monkey in enumerate(GROUPS):
        for j, c in enumerate(CONDITIONS):
            ax = axes[i, j]
            part = bouts.loc[bouts.monkey.eq(monkey) & bouts.condition.eq(c)]
            lines(ax, part, COLORS[c], min_n=0)
            if i == 0:
                ax.set_title(CONDITION_NAMES[c], fontsize=6, color=COLORS[c])
            monkey_label(ax, monkey)
            ax.set_xticks([1, 4, 8], [1, 4, "8+"])
            ax.set_ylim(0, 1)
            clean(ax, True)
            if i:
                ax.set_xlabel("Visits per same-side bout", fontsize=5.7)
            if j == 0:
                ax.set_ylabel("Probability", fontsize=6)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.90, bottom=0.17, hspace=0.35, wspace=0.30)
    source_legend(axes[0, -1])
    save(fig, DEST / "supplementary/side_bout_distribution")


def run():
    set_style()
    panels = [
        ("a", "First-order transition model (TRAIN)", transition_heatmaps),
        ("b", "Search progression beyond first-order transitions", search_organization),
        (
            "c",
            "Reward-guided transitions and first-order predictions",
            reward_guidance,
        ),
        ("d", "Sequential search patterns beyond first-order transitions", sequence_patterns),
    ]
    layout = [
        (0.055, 0.720, 0.90, 0.255),
        (0.055, 0.515, 0.90, 0.160),
        (0.055, 0.225, 0.90, 0.245),
        (0.055, 0.040, 0.90, 0.140),
    ]
    fig = plt.figure(figsize=(183 / 25.4, 240 / 25.4))
    for (letter, title, function), rect in zip(panels, layout):
        heading(fig, rect, letter, title)
        function(fig, rect)
    save(fig, DEST / "figure2_exploration_process")
    for letter, title, function in panels:
        height = {"a": 120, "b": 92, "c": 120, "d": 92}[letter]
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (0.07, 0.08, 0.87, 0.86)
        heading(fig, rect, letter, title)
        function(fig, rect)
        save(fig, DEST / "panels" / f"{letter}_{function.__name__}")
    supplementary()
    active = {f"{letter}_{function.__name__}" for letter, _, function in panels}
    for path in (DEST / "panels").iterdir():
        if path.suffix in (".png", ".pdf", ".svg") and path.stem not in active:
            path.unlink()
    old = [
        "sequence_rasters",
        "branch_bout_distribution",
        "train_transition_matrices",
        "reward_descent",
        "reward_side_switch",
        "depth_occupancy",
        "motif_residuals",
    ]
    for name in old:
        for suffix in (".png", ".pdf", ".svg"):
            (DEST / "supplementary" / name).with_suffix(suffix).unlink(missing_ok=True)
    from paper.figures2_6.captions import CAPTIONS

    (DEST / "figure2_caption.md").write_text(CAPTIONS[2])
    paths = [DEST / "figure2_exploration_process.png", *sorted((DEST / "panels").glob("*.png"))]
    manifest = pd.DataFrame(
        [
            dict(
                figure=2,
                panel=p.stem,
                location=str(p.relative_to(ROOT)),
                pdf_bytes=p.with_suffix(".pdf").stat().st_size,
            )
            for p in paths
        ]
    )
    manifest.to_csv(OUT / "figure_manifest.csv", index=False)
    overall = OUT.parents[1] / "figures2_6_manifest.csv"
    if overall.exists():
        prior = pd.read_csv(overall)
        pd.concat([manifest, prior.loc[prior.figure.ne(2)]], ignore_index=True).to_csv(overall, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
