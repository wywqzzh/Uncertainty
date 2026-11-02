#!/usr/bin/env python
"""Render the exploration-process figure and its sequence-level supplements."""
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
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scripts.paper.figure1.plot import heading, axes_in, set_style, LABELS
from scripts.paper.figures2_6.plot_common import (
    FIGURES,
    COLORS,
    MARKERS,
    CONDITIONS,
    CONDITION_NAMES,
    GROUPS,
    grid,
    clean,
    error,
    save,
    condition_legend,
)
from scripts.paper.figure2.analyze import OUT, REGION, MOTIFS

DEST = FIGURES / "figure2"
REGION_COLORS = ["#555555", "#AAAAAA", "#0072B2", "#56B4E9", "#D55E00", "#E69F00"]
MOTIF_NAMES = ["Root→middle\n→leaf", "Middle→leaf\n→sibling", "Branch\nA→B→A"]
DIRECTION = dict(
    within=("Within branch", "#0072B2"),
    same_side_other=("Other region, same side", "#E69F00"),
    cross_side=("Other side", "#CC79A7"),
)


def table(name):
    return pd.read_csv(OUT / f"{name}.csv", low_memory=False)


def transition_heatmaps(fig, rect):
    data = table("observed_transitions")
    axes = grid(
        fig, rect, 2, 5, left=0.055, right=0.075, gap_x=0.025, gap_y=0.10, bottom=0.13, top=0.09
    )
    cmap = LinearSegmentedColormap.from_list("white_orange", ["#FFFFFF", "#FD8D3C", "#A63603"])
    cmap.set_bad("#DDDDDD")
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
    colorbar = fig.colorbar(
        im, cax=axes_in(fig, rect, [0.945, 0.20, 0.012, 0.61]), ticks=[0, 0.5, 1]
    )
    colorbar.set_label("Transition probability", fontsize=5.8, labelpad=3)
    colorbar.ax.tick_params(labelsize=5.2, length=2, pad=2)
    colorbar.outline.set_linewidth(0.4)
    fig.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.008,
        "All legal trials; rows sum to 1; grey = no outgoing observations",
        ha="center",
        fontsize=5.5,
    )


def sequence_control(fig, rect):
    data = table("motifs")
    axes = grid(fig, rect, 1, 2, left=0.075, gap_x=0.15, bottom=0.26, top=0.12)
    limits = [min(-0.02, data.lower.min() * 1.15), max(0.02, data.upper.max() * 1.15)]
    for ax, monkey in zip(axes[0], GROUPS):
        ax.axhline(0, color="#999999", lw=0.6, ls=":")
        for j, c in enumerate(CONDITIONS):
            part = data.loc[data.monkey.eq(monkey) & data.condition.eq(c)].set_index("metric")
            for k, name in enumerate(MOTIFS):
                error(ax, k + (j - 2) * 0.12, part.loc[name], COLORS[c], MARKERS[c])
        ax.set_xticks(range(3), MOTIF_NAMES, fontsize=5.7)
        ax.set_ylim(limits)
        ax.set_title(monkey, loc="left", pad=3)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylabel(
            "Observed − first-order control\n(trials with motif, percentage points)", fontsize=5.8
        )
    fig.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.012,
        "Held-out trials with ≥3 visits; same initial node and trial length",
        ha="center",
        fontsize=5.6,
    )


def turning_rules(fig, rect):
    data = table("turns")
    axes = grid(fig, rect, 1, 4, left=0.06, right=0, gap_x=0.085, bottom=0.25, top=0.14)
    for i, monkey in enumerate(GROUPS):
        ax = axes[0, i * 2]
        part = data.loc[data.monkey.eq(monkey) & data.analysis.eq("coverage")]
        for metric, (label, color) in DIRECTION.items():
            rows = part.loc[part.metric.eq(metric)].sort_values("x")
            ax.plot(rows.x, rows["mean"], color=color, marker="o", ms=2.5, label=label)
            ax.fill_between(rows.x, rows.lower, rows.upper, color=color, alpha=0.14, lw=0)
        ax.set_xticks([1, 2, 3])
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_title(monkey + " · branch coverage", fontsize=6, pad=3)
        ax.set_xlabel("Distinct nodes visited\nin current branch", fontsize=5.8)
        ax.set_ylabel("Next-region probability", fontsize=5.8)
        ax = axes[0, i * 2 + 1]
        part = data.loc[data.monkey.eq(monkey) & data.analysis.eq("reward")].sort_values("depth")
        ax.axhline(0, lw=0.6, color="#999999", ls=":")
        for j, row in enumerate(part.to_dict("records")):
            error(ax, j, row, "#333333")
        ax.set_xticks(range(3), ["Root:\ndescend", "Middle:\nstay", "Leaf:\nstay"], fontsize=5.5)
        low = min(-0.025, data.loc[data.analysis.eq("reward"), "lower"].min() * 1.15)
        high = max(0.025, data.loc[data.analysis.eq("reward"), "upper"].max() * 1.15)
        ax.set_ylim(low, high)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(monkey + " · reward association", fontsize=6, pad=3)
        ax.set_xlabel("Current node depth", fontsize=5.8)
        ax.set_ylabel("High − low reward\n(probability difference)", fontsize=5.8)
    for i, monkey in enumerate(GROUPS):
        coverage = data.loc[
            data.monkey.eq(monkey) & data.analysis.eq("coverage"), "real_coverage"
        ].iloc[0]
        axes[0, i * 2].text(
            0.5,
            1.02,
            f"Matched support: {coverage:.0%}",
            transform=axes[0, i * 2].transAxes,
            fontsize=4.9,
            ha="center",
            va="bottom",
        )
        axes[0, i * 2].set_title(monkey + " · branch coverage", fontsize=6, pad=13)
    handles = [
        Line2D([], [], color=color, lw=1, label=label) for label, color in DIRECTION.values()
    ]
    axes[0, 0].legend(
        handles=handles,
        frameon=False,
        fontsize=5,
        loc="upper left",
        bbox_to_anchor=(0, -0.44),
        ncol=3,
        handlelength=1.2,
        columnspacing=1.3,
    )


def condition_profiles(fig, rect):
    data = table("description")
    scores = table("scores")
    metrics = ["root_entry", *MOTIFS, "revisit"]
    labels = [
        "Root entry",
        "Connected descent",
        "Leaf comparison",
        "Branch A→B→A",
        "Revisited targets",
    ]
    axes = grid(fig, rect, 1, 2, left=0.20, right=0.015, gap_x=0.27, bottom=0.25, top=0.10)
    for ax, monkey in zip(axes[0], GROUPS):
        rows = data.loc[data.monkey.eq(monkey)]
        values = (
            rows.pivot(index="metric", columns="condition", values="mean")
            .reindex(index=metrics, columns=CONDITIONS)
            .to_numpy()
        )
        ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for y in range(len(metrics)):
            for x in range(len(CONDITIONS)):
                ax.text(
                    x,
                    y,
                    f"{values[y,x]*100:.1f}",
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="white" if values[y, x] > 0.58 else "#222222",
                )
        ax.set_yticks(range(len(labels)), labels, fontsize=5.7)
        ax.set_xticks(range(5), LABELS, fontsize=5.8)
        for label, c in zip(ax.get_xticklabels(), CONDITIONS):
            label.set_color(COLORS[c])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(monkey + " · observed (%)", loc="left", fontsize=6.5, pad=4)
        part = scores.loc[scores.monkey.eq(monkey)].set_index("condition").loc[list(CONDITIONS)]
        for x, row in enumerate(part.to_dict("records")):
            ax.text(x, 5.9, f'{row["mean"]:+.3f}', fontsize=5.5, ha="center", clip_on=False)
        ax.text(-0.65, 5.9, "ΔNLL", ha="right", fontsize=5.5, clip_on=False)
    fig.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.022,
        "ΔNLL: held-out gain from previous two nodes vs previous one (nats/visit; positive = better)",
        ha="center",
        fontsize=5.5,
    )


def raster_supplement():
    rows = json.loads((OUT / "rasters.json").read_text())
    counts = table("counts")
    fig, axes = plt.subplots(2, 5, figsize=(183 / 25.4, 180 / 25.4), sharex=True)
    max_length = max(len(r["sequence"]) for r in rows)
    cmap = ListedColormap(REGION_COLORS)
    cmap.set_bad("white")
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            part = [r for r in rows if r["monkey"] == monkey and r["condition"] == condition]
            matrix = np.full((len(part), max_length), np.nan)
            for k, row in enumerate(part):
                seq = row["sequence"]
                matrix[k, : len(seq)] = REGION[seq]
                for t, node in enumerate(seq):
                    if node in seq[:t]:
                        ax.plot(t, k, ".", color="black", ms=1.4)
            ax.imshow(
                matrix,
                vmin=-0.5,
                vmax=5.5,
                cmap=cmap,
                aspect="auto",
                interpolation="nearest",
                zorder=0,
            )
            n = counts.loc[counts.monkey.eq(monkey) & counts.condition.eq(condition)].iloc[0]
            ax.set_title(
                f"{monkey} · {CONDITION_NAMES[condition]}\n0 visits: {n.zero}/{n.trials}",
                fontsize=6,
            )
            ax.set_xticks([0, 9, 19, 29], [1, 10, 20, 30])
            ax.set_xlim(-0.5, max_length - 0.5)
            ax.set_xlabel("Visit number", fontsize=6)
            clean(ax)
            if j == 0:
                ax.set_ylabel("Sampled trials (sorted by length)", fontsize=6)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.14, hspace=0.36, wspace=0.33)
    labels = [
        "Left root",
        "Right root",
        "B3 = {3,7,8}",
        "B4 = {4,9,10}",
        "B5 = {5,11,12}",
        "B6 = {6,13,14}",
    ]
    handles = [
        Line2D([], [], marker="s", color=c, lw=0, label=l) for c, l in zip(REGION_COLORS, labels)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=6,
        frameon=False,
        bbox_to_anchor=(0.5, 0.035),
    )
    fig.suptitle(
        "Full sequences: 50 randomly selected trials per condition; black dot = revisit",
        fontsize=7,
        y=0.965,
    )
    save(fig, DEST / "supplementary/sequence_rasters")


def bout_supplement():
    data = table("bouts")
    all_bouts = table("branch_bouts")
    fig, axes = plt.subplots(2, 5, figsize=(183 / 25.4, 125 / 25.4), sharex=True, sharey=True)
    for i, monkey in enumerate(GROUPS):
        for j, c in enumerate(CONDITIONS):
            ax = axes[i, j]
            part = data.loc[data.monkey.eq(monkey) & data.condition.eq(c)]
            for source, style in [("real", "-"), ("null", "--")]:
                p = part.loc[part.source.eq(source)].sort_values("x")
                ax.plot(
                    p.x,
                    p["mean"],
                    color=COLORS[c],
                    ls=style,
                    marker="o" if source == "real" else None,
                    ms=2,
                )
                ax.fill_between(p.x, p.lower, p.upper, color=COLORS[c], alpha=0.12, lw=0)
            ax.set_title(monkey + " · " + CONDITION_NAMES[c], fontsize=6)
            ax.set_xticks([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, "6+"])
            ax.set_ylim(0, 1)
            clean(ax, True)
            ax.set_xlabel("Visits per branch bout", fontsize=6)
            if j == 0:
                ax.set_ylabel("Probability", fontsize=6)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.17, hspace=0.45, wspace=0.3)
    fig.legend(
        handles=[
            Line2D([], [], color="#444444", ls=ls, label=l)
            for ls, l in [("-", "Observed"), ("--", "First-order control")]
        ],
        frameon=False,
        loc="lower center",
        ncol=2,
        fontsize=6,
        bbox_to_anchor=(0.5, 0.03),
    )
    fig.suptitle(
        "Held-out branch bouts; terminal bouts included (censored by trial end)", fontsize=7, y=0.98
    )
    save(fig, DEST / "supplementary/branch_bout_distribution")
    # Report censoring explicitly, rather than treating the last bout as a switch.
    all_bouts.groupby(["monkey", "condition"]).agg(
        bouts=("terminal", "size"), terminal_fraction=("terminal", "mean")
    ).to_csv(OUT / "bout_censoring.csv")


def topology_supplement():
    data = table("transitions")
    fig, axes = plt.subplots(2, 5, figsize=(183 / 25.4, 118 / 25.4), sharex=True, sharey=True)
    for i, monkey in enumerate(GROUPS):
        for j, c in enumerate(CONDITIONS):
            ax = axes[i, j]
            part = data.loc[data.monkey.eq(monkey) & data.condition.eq(c)]
            matrix = part.pivot(index="source", columns="target", values="probability")
            im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(monkey + " · " + CONDITION_NAMES[c], fontsize=6)
            ax.set_xticks([0, 6, 13], [1, 7, 14])
            ax.set_yticks([0, 6, 13], [1, 7, 14])
            ax.set_xlabel("Next node", fontsize=6)
            if j == 0:
                ax.set_ylabel("Current node", fontsize=6)
    fig.subplots_adjust(left=0.065, right=0.90, bottom=0.12, top=0.90, wspace=0.35, hspace=0.35)
    fig.colorbar(im, cax=fig.add_axes([0.935, 0.25, 0.012, 0.5]), label="Probability")
    fig.suptitle(
        "TRAIN-only single-transition control; no center or repeated consecutive node",
        fontsize=7,
        y=0.97,
    )
    save(fig, DEST / "supplementary/train_transition_matrices")


def reward_supplement():
    # Preserve the useful earlier descriptive checks without a second main Fig. 2.
    from scripts.paper.figures2_6.plot_behavior import reward_descend, reward_switch

    for name, title, fn in [
        ("reward_descent", "Reward and descending", reward_descend),
        ("reward_side_switch", "Reward and crossing sides", reward_switch),
    ]:
        fig = plt.figure(figsize=(183 / 25.4, 82 / 25.4))
        rect = (0.06, 0.20, 0.89, 0.65)
        heading(fig, rect, "", title)
        fn(fig, rect)
        condition_legend(fig, 0.01)
        save(fig, DEST / "supplementary" / name)
    depth = pd.read_csv(OUT.parent / "depth.csv")
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 75 / 25.4))
    for ax, monkey in zip(axes, GROUPS):
        for d, color in [(1, "#555555"), (2, "#0072B2"), (3, "#CC79A7")]:
            part = depth.loc[depth.monkey.eq(monkey) & depth.depth.eq(d) & depth.n.ge(20)]
            curve = part.groupby("x")["mean"].mean()
            ax.plot(curve.index, curve, color=color, label=f"Depth {d}")
        ax.set_title(monkey, loc="left")
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_xlabel("Visit number")
        ax.set_ylabel("Depth occupancy")
    axes[0].legend(frameon=False, fontsize=6)
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.22, top=0.84, wspace=0.28)
    fig.suptitle(
        "Depth occupancy (equal condition weights; each contributing cell n ≥ 20)",
        fontsize=7,
        y=0.97,
    )
    save(fig, DEST / "supplementary/depth_occupancy")


def remove_replaced_figures():
    names = [
        "figure2_reward_guided_search",
        "panels/a_example_search",
        "panels/b_tree_transitions",
        "panels/c_reward_descend",
        "panels/d_reward_switch",
        "panels/e_reward_effects",
        "panels/a_actual_sequences",
        "panels/b_search_cycle",
        "panels/c_sequence_control",
        "panels/d_turning_rules",
        "panels/e_condition_profiles",
    ]
    for name in names:
        for suffix in (".png", ".pdf", ".svg"):
            (DEST / name).with_suffix(suffix).unlink(missing_ok=True)


def run():
    set_style()
    panels = [
        ("a", "Node-to-node transition probabilities", transition_heatmaps),
        ("b", "Multi-step organization beyond single transitions", sequence_control),
        ("c", "Where the search turns", turning_rules),
        ("d", "The same operations across visual conditions", condition_profiles),
    ]
    layout = [
        (0.055, 0.655, 0.89, 0.29),
        (0.055, 0.435, 0.89, 0.16),
        (0.055, 0.235, 0.89, 0.15),
        (0.055, 0.055, 0.89, 0.13),
    ]
    fig = plt.figure(figsize=(183 / 25.4, 260 / 25.4))
    for (letter, title, function), rect in zip(panels, layout):
        heading(fig, rect, letter, title)
        function(fig, rect)
    condition_legend(fig, 0.009)
    save(fig, DEST / "figure2_exploration_process")
    for letter, title, function in panels:
        height = 114 if letter == "a" else 92
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (0.07, 0.16 if letter == "a" else 0.22, 0.87, 0.70 if letter == "a" else 0.64)
        heading(fig, rect, letter, title)
        function(fig, rect)
        if letter in "bd":
            condition_legend(fig, 0.012)
        save(fig, DEST / "panels" / f"{letter}_{function.__name__}")
    raster_supplement()
    bout_supplement()
    topology_supplement()
    reward_supplement()
    remove_replaced_figures()
    from scripts.paper.figures2_6.captions import CAPTIONS

    (DEST / "figure2_caption.md").write_text(CAPTIONS[2])
    manifest = [
        dict(file=str(p.relative_to(ROOT)), bytes=p.stat().st_size)
        for p in DEST.rglob("*")
        if p.is_file()
    ]
    pd.DataFrame(manifest).to_csv(OUT / "figure_manifest.csv", index=False)
    all_manifest = OUT.parents[1] / "figures2_6_manifest.csv"
    if all_manifest.exists():
        old = pd.read_csv(all_manifest)
        added = [
            dict(
                figure=2,
                panel=p.stem,
                location=str(p.relative_to(ROOT)),
                pdf_bytes=p.with_suffix(".pdf").stat().st_size,
            )
            for p in [
                DEST / "figure2_exploration_process.png",
                *sorted((DEST / "panels").glob("*.png")),
            ]
        ]
        pd.concat([pd.DataFrame(added), old.loc[old.figure.ne(2)]], ignore_index=True).to_csv(
            all_manifest, index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
