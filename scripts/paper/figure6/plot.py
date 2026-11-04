#!/usr/bin/env python
"""Figure 6: behavioral dependencies captured and missed by exploration policies."""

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
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.paper.figure1.plot import set_style, heading
from scripts.paper.figures2_6.common import DATA, FIGURES, GROUPS, CONDITIONS
from scripts.paper.figures2_6.plot_common import grid, save
from scripts.paper.figure2.analyze import MOTIFS
from scripts.paper.style import COLORS, CONDITION_NAMES, MONKEY_MARKERS, legend

OUT = FIGURES / "figure6"
SOURCES = ("real", "transition", "no_forgetting", "forgetting")
INK = {"real": "#222222", "transition": "#999999", "no_forgetting": "#0072B2", "forgetting": "#D55E00"}
STYLES = {"real": "none", "transition": ":", "no_forgetting": "-", "forgetting": "--"}
NAMES = {"real": "Observed", "transition": "Transition", "no_forgetting": "DDM", "forgetting": "DDM + forgetting"}
MOTIF_LABELS = ("Descent", "Siblings", "Backtrack", "Within-side\nswitch + descent", "Cross-side\nswitch + descent", "Side return")


def source_legend(ax, loc):
    handles = [Line2D([], [], color=INK[s], ls=STYLES[s], marker="o" if s == "real" else None,
                      ms=2.5, lw=.8, label=NAMES[s]) for s in SOURCES]
    legend(ax, handles, loc=loc, fontsize=4.6)


def facets(fig, rect, ylabel, *, bottom=.13, left=.085):
    axes = grid(fig, rect, 2, 5, left=left, right=.005, gap_x=.025,
                gap_y=.22, bottom=bottom, top=.06)
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            ax.tick_params(labelsize=5, length=1.8, pad=2, labelleft=j == 0)
            if i == 0:
                ax.set_title(CONDITION_NAMES[condition], fontsize=6, pad=4, color=COLORS[condition])
            if j == 0:
                ax.set_ylabel(f"{monkey}\n{ylabel}", fontsize=5.8)
    return axes


def probabilities(fig, rect, data, metric, xlabel, ylabel, *, legend_loc=None):
    axes = facets(fig, rect, ylabel)
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            part = data.loc[data.metric.eq(metric) & data.monkey.eq(monkey) & data.condition.eq(condition)].copy()
            part["x"] = pd.to_numeric(part.x)
            for source in SOURCES:
                rows = part.loc[part.source.eq(source) & part.n.ge(20)].sort_values("x")
                if rows.empty:
                    continue
                color = INK[source]
                if source == "real":
                    ax.vlines(rows.x, rows.lower, rows.upper, color=color, lw=.5)
                    ax.plot(rows.x, rows["mean"], ls="none", marker=MONKEY_MARKERS[monkey], ms=2.5, color=color)
                else:
                    ax.plot(rows.x, rows["mean"], ls=STYLES[source], color=color, lw=.85)
                    ax.fill_between(rows.x, rows.lower, rows.upper, color=color, alpha=.08, lw=0)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, .5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks([1, 3, 5, 7] if metric == "switch_by_coverage" else [1, 2, 3, 4, 5, 6])
            ax.set_xlim((.75, 7.25) if metric == "switch_by_coverage" else (.75, 6.25))
            if i == 1 and j == 2:
                ax.set_xlabel(xlabel, fontsize=5.4, labelpad=3)
            if i == 0 and j == 0 and legend_loc:
                source_legend(ax, legend_loc)


def search_organization(fig, rect, data):
    probabilities(fig, rect, data, "switch_by_coverage", "Nodes visited on current side",
                  "P(cross-side)", legend_loc="upper right")


def reward_guidance(fig, rect, data):
    probabilities(fig, rect, data, "root_down", "Observed root reward", "P(root → child)")


def sequence_patterns(fig, rect, data):
    rows = data.loc[data.metric.eq("pattern_deviation")]
    bounds = rows[["lower", "upper"]].to_numpy(float) * 100
    extent = max(10, np.ceil(np.nanmax(bounds) / 10) * 10)
    axes = facets(fig, rect, "Pattern", bottom=.12, left=.12)
    sources = ("transition", "no_forgetting", "forgetting")
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            for offset, source in zip((-.21, 0, .21), sources):
                values = rows.loc[rows.monkey.eq(monkey) & rows.condition.eq(condition)
                                  & rows.source.eq(source)].set_index("x").reindex(MOTIFS)
                y = np.arange(6) + offset
                ax.hlines(y, values.lower * 100, values.upper * 100, color=INK[source], lw=.6,
                          ls="--" if source == "forgetting" else "-")
                ax.plot(values["mean"] * 100, y, ls="none", marker=MONKEY_MARKERS[monkey],
                        ms=2.2, color=INK[source], mfc=INK[source] if source == "transition" else "white", mew=.65)
            ax.set_yticks(range(6), MOTIF_LABELS, fontsize=4.8)
            ax.set_ylim(5.65, -.65)
            ax.set_xlim(0, extent)
            ax.set_xticks([0, extent / 2, extent])
            if i == 1 and j == 2:
                ax.set_xlabel("|P(model) − P(monkey)| (pp)", fontsize=5.4, labelpad=3)
    return axes


PANELS = (("a", search_organization), ("b", reward_guidance), ("c", sequence_patterns))
LAYOUT = ((.04, .68, .94, .285), (.04, .37, .94, .285), (.04, .025, .94, .315))

CAPTION = """# Fig.6 | Behavioral dependencies beyond fixed position transitions

All panels retain the five conditions (columns) and both monkeys (rows).
Colored column labels follow Figures 1–5: No mask, then contrasts 1, 0.25,
0.125 and 0.0625. In a/b, black observations are circles for Xixi and squares
for Yaya. Grey dotted predictions are the TRAIN-only first-order transition
model; blue solid and orange dashed predictions are the joint F8-8 agents
without and with belief forgetting. This figure displays behavioral
probabilities and pattern-specific absolute deviations, not aggregated fit
scores. Outcomes contrary to the DDM predictions remain.

**a. Search organization.** The x-axis is the number of distinct nodes so
far visited on the current seven-node side, including its root and the
current node. The y-axis is the probability that the next fixation switches
to the opposite side. Only real histories with a next fixation contribute;
all models predict the action-set probability at exactly those same states.
A first-order curve can vary across coverage bins because the distribution
of current nodes varies. Differences therefore describe history-dependent
behavior beyond those same-state position predictions, not an isolated
causal effect of coverage. At least 20 real tasks must support each point.

**b. Reward-guided continuation.** The x-axis is the displayed reward at
the currently fixated root (node 1 or 2). The y-axis is the probability that
the next fixation goes to either direct child of that root. All sources use
the same real continuing states. Exact fixation step, current node, first
versus repeat visit and current-side coverage are standardized on common
support across the six reward levels; target weights come only from real
states. The support and weights are recomputed in each bootstrap draw.
A position-only transition model has a flat reward curve after this
standardization. Reward is the environment value at an already visited
node, not a future target or reward input to the model. The relationships
are descriptive and are not causal manipulations. Unsupported points
(<20 tasks at that reward) remain absent. Corresponding middle-node and
cross-side curves are provided in the supplement without selecting which
relationships favor an agent.

**c. Multi-step exploration patterns.** The six rows are continuous
parent→child→grandchild descent; parent→child→sibling; child→parent→other
child; switching local branches within a side and then descending;
switching sides and then descending; and side return (A→B→A after
compressing runs on the same side). Each sequence contributes one
presence indicator for each pattern, which may overlap. All policies use
the same TEST task, its real first fixation and its real sequence length,
with 128 sampled sequences per task. The plotted x-value is
100*abs(P(model pattern)-P(monkey pattern)), in percentage points, separately
for all six patterns. Grey filled points are the transition model; blue and
orange open points are the two DDM agents. Zero means an exact match to the
monkey's occurrence rate, and smaller values mean closer correspondence.
The monkey is the common reference and is not plotted as another estimate.
Subtract paired probabilities and take the absolute value in each bootstrap
draw before calculating percentile intervals. Do not take absolute values
of the endpoints of a signed interval. Absolute occurrence rates remain in
the source table. No averaging across patterns or conditions is performed.

The same original 7,545 TEST tasks are used, with T>=3 for panel c. For c,
DDM STOP and choice are disabled only to compare exploration policies at
matched lengths. These samples are neither the original free simulation
nor the complete race conditional on T; they do not test stopping or path
choice. Panels a/b use teacher-forced real histories and panel c uses
generated histories. Thus this figure tests the belief-driven exploration
policy and does not independently establish that diffusion is required.

Intervals/bands are paired session-cluster bootstrap 95% percentile
intervals (2,000 draws), with trial bootstrap for a dataset with only one
stored session. Simulation repeats are averaged within task and do not
multiply the independent sample size. Uncertainty is conditional on the
fitted parameters and saved samples. TEST was previously viewed during
model development; this is an exploratory internal comparison. No model
parameters, original data, data splits or original free simulations were
changed. Full probabilities, task counts and provenance are saved in
 data/paper/figure6/comparison_behavior.csv and comparison_curves.csv.
"""


def archive_scores():
    paths = list(OUT.glob("figure6_exploration_comparison.*"))
    if not paths:
        return
    paths += [OUT / "figure6_caption.md", OUT / "supplementary/fixation_top1.png",
              OUT / "supplementary/fixation_top1.pdf", OUT / "supplementary/fixation_top1.svg"]
    for name in ("a_prediction", "b_coverage", "c_reward_guidance", "d_patterns"):
        paths += list((OUT / "panels").glob(name + ".*"))
    for path in paths:
        if path.exists():
            destination = OUT / "supplementary/historical_fit_scores" / path.relative_to(OUT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)


def run():
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    archive_scores()
    behavior = pd.read_csv(DATA / "figure6/comparison_behavior.csv")
    curves = pd.read_csv(DATA / "figure6/comparison_curves.csv")
    data = pd.concat([behavior, curves], ignore_index=True)
    fig = plt.figure(figsize=(183 / 25.4, 260 / 25.4))
    for (letter, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, "")
        function(fig, rect, data)
    save(fig, OUT / "figure6_behavioral_explanation")
    for letter, function in PANELS:
        fig = plt.figure(figsize=(183 / 25.4, 100 / 25.4))
        rect = (.04, .04, .94, .90)
        heading(fig, rect, letter, "")
        function(fig, rect, data)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    for metric, xlabel, ylabel in (("middle_down", "Observed middle reward", "P(middle → child)"),
                                   ("cross_side", "Observed current reward", "P(cross-side)")):
        fig = plt.figure(figsize=(183 / 25.4, 100 / 25.4))
        probabilities(fig, (.04, .04, .94, .90), data, metric, xlabel, ylabel, legend_loc="lower left")
        save(fig, OUT / "supplementary" / f"{metric}_probabilities")
    (OUT / "figure6_caption.md").write_text(CAPTION)
    manifest = dict(figure="figure6_behavioral_explanation", panels={k: f.__name__ for k, f in PANELS},
                    models=list(SOURCES), columns=list(CONDITIONS), rows=list(GROUPS),
                    width_mm=183, height_mm=260, png_dpi=450, formats=["png", "pdf", "svg"],
                    source_colors=INK, condition_colors=COLORS, legends="inside axes",
                    scope="Behavioral dependencies of exploration, not isolated diffusion necessity.")
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
