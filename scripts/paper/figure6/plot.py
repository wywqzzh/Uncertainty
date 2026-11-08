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
from scripts.paper.figures2_6.common import DATA, FIGURES, GROUPS, CONDITIONS, NON_DDM
from scripts.paper.figure6.statistics import MODELS
from scripts.paper.figures2_6.plot_common import error, grid, save
from scripts.paper.figure2.analyze import MOTIFS
from scripts.paper.figure2.plot import (
    coverage_fraction, search_organization as transition_search, table as transition_table,
    MOTIF_LABELS as TRANSITION_MOTIF_LABELS,
)
from scripts.paper.style import COLORS, CONDITION_NAMES, MONKEY_MARKERS, condition_handles, legend

OUT = FIGURES / "figure6"
SOURCES = ("real", *MODELS)
INK = {"real": "#222222", "transition": "#999999", "no_forgetting": "#0072B2", "forgetting": "#D55E00", NON_DDM: "#009E73"}
STYLES = {"real": "none", "transition": ":", "no_forgetting": "-", "forgetting": "--", NON_DDM: "-."}
NAMES = {"real": "Observed", "transition": "Transition", "no_forgetting": "DDM", "forgetting": "DDM + forgetting", NON_DDM: "Non-DDM"}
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


def root_reward(fig, rect, data):
    probabilities(fig, rect, data, "root_down", "Observed root reward", "P(root → child)",
                  legend_loc="lower right")


def middle_reward(fig, rect, data):
    probabilities(fig, rect, data, "middle_down", "Observed middle reward", "P(middle → child)",
                  legend_loc="upper right")


def cross_side_reward(fig, rect, data):
    probabilities(fig, rect, data, "cross_side", "Observed current reward", "P(cross-side)",
                  legend_loc="upper right")


def sequence_patterns(fig, rect, data):
    rows = data.loc[data.metric.eq("pattern_deviation")]
    bounds = rows[["lower", "upper"]].to_numpy(float) * 100
    extent = max(10, np.ceil(np.nanmax(bounds) / 10) * 10)
    axes = facets(fig, rect, "Pattern", bottom=.12, left=.12)
    sources = MODELS
    for i, monkey in enumerate(GROUPS):
        for j, condition in enumerate(CONDITIONS):
            ax = axes[i, j]
            for offset, source in zip(np.linspace(-.27, .27, len(sources)), sources):
                values = rows.loc[rows.monkey.eq(monkey) & rows.condition.eq(condition)
                                  & rows.source.eq(source)].set_index("x").reindex(MOTIFS)
                y = np.arange(6) + offset
                ax.hlines(y, values.lower * 100, values.upper * 100, color=INK[source], lw=.6,
                          ls=STYLES[source])
                ax.plot(values["mean"] * 100, y, ls="none", marker=MONKEY_MARKERS[monkey],
                        ms=2.2, color=INK[source], mfc=INK[source] if source in ("transition", NON_DDM) else "white", mew=.65)
            ax.set_yticks(range(6), MOTIF_LABELS, fontsize=4.8)
            ax.set_ylim(5.65, -.65)
            ax.set_xlim(0, extent)
            ax.set_xticks([0, extent / 2, extent])
            if i == 1 and j == 2:
                ax.set_xlabel("|P(model) − P(monkey)| (pp)", fontsize=5.4, labelpad=3)
    return axes


PANELS = (("a", root_reward), ("b", middle_reward), ("c", cross_side_reward))
LAYOUT = ((.04, .68, .94, .285), (.04, .37, .94, .285), (.04, .06, .94, .285))

CAPTION = """# Fig.6 | Reward-guided exploration beyond fixed transitions

Panels a–c retain the three Figure2c outcomes. Each panel has monkey rows
and five condition columns: No mask, 1, 0.25, 0.125 and 0.0625. Black
observations are circles for Xixi and squares for Yaya. Model predictions
are grey dotted transition, blue solid no-forgetting DDM, orange dashed
forgetting DDM and green dash-dot non-DDM. Source keys are inside axes.
All probabilities use the same 0–100% scale; only panel letters are added.

**a. Root to child.** Current root (1 or 2) reward on the x axis; probability
that the next fixation visits either of its two direct children on y.
**b. Middle to child.** Current middle node (3–6) reward on x; next-fixation
probability of either direct child on y. Layer-skipping jumps do not count.
**c. Cross-side.** Current fixated-node reward at any depth on x; probability
of next fixation on the opposite seven-node side on y. Sides include roots:
L={1,3,4,7,8,9,10}, R={2,5,6,11,12,13,14}.

All four policies predict exactly the same real continuing states from the
same 7,545 original TEST tasks. Only histories with an actual next fixation
contribute; terminal states are not invented as continuation. Each point
needs at least 20 distinct real tasks. Six reward levels are standardized
to their real common support in exact fixation step, current node,
first/repeat visit and current-side coverage. Target weights come only
from real states, with support/weights reestimated in bootstrap draws.
Adding a prediction column does not alter this support or existing curves.
The grey position-only transition reward curve is flat after matching node.
Observed and transition means agree with Figure2c; Figure2c uses trial-t
intervals while this figure uses session-cluster bootstrap intervals.
The Xixi No mask middle-node reward-1 point has only 18 tasks and remains
absent for every source. No missing point is filled with zero.

Intervals are paired 95% percentile intervals from 2,000 session-cluster
bootstrap draws, seed1234, with task bootstrap for one stored session.
Repeated states remain in their task/session, not independent trials.
Uncertainty conditions on fitted parameters and saved samples. Displayed
reward is descriptive of an already fixated node, not future information
fed into the readout, nor a causal reward intervention. Non-DDM uses its
original 1339-parameter per-condition fits; DDM shares parameters across
five conditions except gamma. Thus this compares exploration policies,
not an isolated diffusion ablation or proof of diffusion STOP necessity.
Previously viewed TEST makes this an exploratory internal comparison.

No refitting or changes to original parameters, splits, full simulations
or transition/DDM matched-length samples occur. Only non-DDM fixed-first/T
samples are added for the supplements, with the same 128 per-task random
streams. Coverage-conditioned switching adds the non-DDM curve. Absolute
six-pattern deviations add a fourth offset point/interval per pattern.
Signed search residuals use three rows (transition, non-DDM, both DDMs);
signed motif residuals use four model rows. Trial inference and expanded
Holm families in these two supplements are documented beside each figure.
Source probabilities/support: data/paper/figure6/comparison_curves.csv,
comparison_behavior.csv and comparison_support.csv; per-task sources in
comparison/<dataset>/ and parameter/sample hashes in comparison_sources.json.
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


def organize_panels():
    """Move promoted reward panels and retained supplementary analyses in place."""
    moves = (
        ("panels/a_search_organization", "supplementary/switch_by_coverage_probabilities"),
        ("panels/b_reward_guidance", "panels/a_root_reward"),
        ("panels/c_sequence_patterns", "supplementary/sequence_patterns"),
        ("supplementary/middle_down_probabilities", "panels/b_middle_reward"),
        ("supplementary/cross_side_probabilities", "panels/c_cross_side_reward"),
    )
    for old, new in moves:
        stem = OUT / old
        for path in stem.parent.glob(stem.name + ".*"):
            target = (OUT / new).with_suffix(path.suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)


def search_comparison():
    """Figure 2b's residuals, with non-DDM and DDM policies on separate rows."""
    data = pd.read_csv(DATA / "figure6/comparison_search.csv")
    reference = coverage_fraction(transition_table("search_tests"))
    trained = data.loc[data.source.ne("transition")]
    combined = pd.concat([reference, trained], ignore_index=True)
    fig = plt.figure(figsize=(183 / 25.4, 245 / 25.4))
    rects = ((.07, .730, .87, .235), (.07, .4025, .87, .235), (.07, .075, .87, .235))
    transition_search(fig, rects[0])
    axes_rows = [list(fig.axes)]
    groups = (("Non-DDM", (NON_DDM,)), ("DDM", ("no_forgetting", "forgetting")))
    for (label, models), rect in zip(groups, rects[1:]):
        axes = grid(fig, rect, 1, 4, left=.06, right=.005, gap_x=.09, bottom=.19, top=.03)[0]
        axes_rows.append(axes)
        for i, monkey in enumerate(GROUPS):
            for j, metric in enumerate(("unique", "cross_coverage")):
                ax = axes[2 * i + j]
                ax.axhline(0, color="#888888", lw=.6, ls=":")
                for k, condition in enumerate(CONDITIONS):
                    for m, source in enumerate(models):
                        rows = trained.loc[trained.monkey.eq(monkey) & trained.condition.eq(condition)
                                           & trained.metric.eq(metric) & trained.source.eq(source)].sort_values("x")
                        color = COLORS[condition]
                        face = "white" if source == "forgetting" else color
                        ax.plot(rows.x, rows["mean"] * 100, color=color, ls=STYLES[source], lw=.8,
                                marker=MONKEY_MARKERS[monkey], ms=2.2, mew=.65, mfc=face)
                        ax.fill_between(rows.x, rows.lower * 100, rows.upper * 100, color=color, alpha=.075, lw=0)
                        marked = rows.loc[rows.significant]
                        spacing = .065 if len(models) == 2 else .045
                        y = .965 - k * spacing - m * .030
                        ax.plot(marked.x, np.full(len(marked), y), ls="none", marker="*", ms=3.6,
                                color=color, mec=color, mew=.45, mfc=face,
                                transform=ax.get_xaxis_transform(), clip_on=True, zorder=5)
                ax.set_title(monkey, loc="left", fontsize=6.3, pad=3)
                if j == 0:
                    ax.set_xlabel("Fixations", fontsize=5.8)
                    ax.set_ylabel("Δ distinct / fixations (pp)", fontsize=5.8)
                    ax.set_xlim(.5, 15.5)
                    ax.set_xticks([1, 5, 10, 15])
                else:
                    ax.set_xlabel("Visited nodes (side)", fontsize=5.8)
                    ax.set_ylabel("Δ switch (pp)", fontsize=5.8)
                    ax.set_xticks([1, 3, 5, 7])
        handles = [Line2D([], [], color="#333333", lw=.8, ls=STYLES[source], marker="o", ms=2.2,
                          mfc="white" if source == "forgetting" else "#333333", label=NAMES[source])
                   for source in models]
        legend(axes[1], handles, loc="upper left", fontsize=4.5, bbox_to_anchor=(.02, .64))
        fig.text(.045, rect[1] + rect[3] + .012, label, fontsize=7, weight="bold")
    for j, metric in enumerate(("unique", "cross_coverage")):
        rows = combined.loc[combined.metric.eq(metric)]
        low = min(0, rows.lower.min() * 100)
        high = max(0, rows.upper.max() * 100)
        floor = low - .10 * (high - low)
        limits = (floor, floor + (high - floor) / .60)
        for axes in axes_rows:
            for i in range(2):
                axes[2 * i + j].set_ylim(*limits)
    fig.text(.045, .977, "Transition", fontsize=7, weight="bold")
    save(fig, OUT / "supplementary/search_organization_comparison")
    caption = """# Supplement | Search progression beyond first-order transitions

Three rows and four columns: transition, non-DDM, then both DDM variants.
Columns are Xixi coverage, Xixi switching, Yaya coverage and Yaya switching.
Five colors identify No mask and four contrasts. Monkeys retain circles/
squares. Non-DDM is dash-dot/filled, no-forgetting DDM solid/filled and
forgetting DDM dashed/open. All rows/monkeys share limits within a metric.
The transition row retains exactly Figure2b means, trial intervals and stars;
its vertical range may expand to include all fitted-policy intervals.

Coverage is 100*(observed distinct nodes-expected model distinct nodes)/t
at each fixation1–15, with the same T>=t tasks for all four policies. Each
policy gets the real first fixation and T and128 sequences per task; STOP
and choice are disabled. These are exploration-policy interventions, not
full agents sampled conditional on T. Switching is observed cross-side
outcome minus action-set probability at identical real continuing states,
grouped by distinct nodes already seen on the current seven-node side.
It uses real histories, not freely generated state populations. Positive
means greater real coverage/switching, and closer to0 means correspondence.

All intervals use Figure2b's paired-trial95% t approach. Coverage uses one
residual per task after averaging128 repeats; switching is state-weighted
with trial-clustered CR1 SE, df=N-1. Each point needs20 distinct tasks.
Sessions are not the inference unit here. The first row keeps the original
170-test transition Holm family. All three trained policies jointly use
one new510-test Holm family over monkeys, conditions, metrics and steps,
including structural zero cells. One star means two-sided adjusted P<.05
for real-model residual=0, not a difference between models. Non-DDM has
five color-only star rows; DDM has paired filled/open rows at the exact
x positions, upper no-forgetting and lower forgetting. Unadjusted intervals
can exclude0 without a corrected star; no star does not imply equivalence.

Original transition/DDM samples, fitted parameters and free simulations
are unchanged; only non-DDM matched-length samples were added. Non-DDM
fits each condition independently; DDM shares five-condition parameters.
Fixed-parameter/sample inference and reused TEST imply exploratory scope.
Source: data/paper/figure6/comparison_search.csv; Figure2 read-only tables.
"""
    (OUT / "supplementary/search_organization_comparison_caption.md").write_text(caption)


def pattern_comparison():
    """Figure 2d's signed motif residuals, one row per exploration policy."""
    data = pd.read_csv(DATA / "figure6/comparison_patterns.csv")
    data[["mean", "lower", "upper"]] *= 100
    limit = np.ceil(np.abs(data[["lower", "upper"]].to_numpy()).max() / 5) * 5 + 5
    fig = plt.figure(figsize=(183 / 25.4, 260 / 25.4))
    axes = grid(fig, (.04, .035, .94, .93), 4, 2, left=.075, right=.015,
                gap_x=.15, gap_y=.075, bottom=.10, top=.045)
    for i, source in enumerate(("transition", NON_DDM, "no_forgetting", "forgetting")):
        for j, monkey in enumerate(GROUPS):
            ax = axes[i, j]
            ax.axhline(0, color="#888888", lw=.6, ls=":")
            for k, condition in enumerate(CONDITIONS):
                rows = data.loc[data.source.eq(source) & data.monkey.eq(monkey)
                                & data.condition.eq(condition)].set_index("metric")
                for m, metric in enumerate(MOTIFS):
                    row = rows.loc[metric]
                    x = m + (k - 2) * .12
                    error(ax, x, row, COLORS[condition], MONKEY_MARKERS[monkey])
                    if row.significant:
                        positive = row["mean"] > 0
                        ax.annotate("*", (x, row.upper if positive else row.lower),
                                    xytext=(0, 2 if positive else -2), textcoords="offset points",
                                    ha="center", va="bottom" if positive else "top",
                                    color=COLORS[condition], fontsize=6)
            ax.set_xticks(range(6), TRANSITION_MOTIF_LABELS, fontsize=5)
            ax.set_xlim(-.5, 5.5)
            ax.set_ylim(-limit, limit)
            ax.set_title(f"{NAMES[source]} · {monkey}", fontsize=6.5, pad=5)
            ax.set_ylabel("Δ motif rate (pp)", fontsize=6)
    legend(axes[0, 0], condition_handles(), loc="lower left", ncol=3)
    save(fig, OUT / "supplementary/sequence_patterns_comparison")
    (OUT / "supplementary/sequence_patterns_comparison_caption.md").write_text("""# Supplement | Signed multi-step pattern differences

Four rows show transition, non-DDM, no-forgetting DDM and forgetting DDM;
columns are Xixi/Yaya. Five colors retain No mask and the four contrasts;
circles/squares identify monkeys. All axes use the same signed pp scale.
At each of the six Figure2d patterns, d_i=real binary presence minus mean
presence across128 model samples with the same real task, first node and T.
Only T>=3 contributes; motifs can overlap. Plot100*mean(d_i), with positive
values meaning more frequent real occurrence and0 equal occurrence rates.

Error bars are unadjusted paired-trial95% t intervals, SD(d_i)/sqrt(N),
df=N-1; repeats never increase independent N. The transition row exactly
retains Figure2d's original means/intervals and60-test Holm family. All
three trained agents share one new180-test Holm family across monkeys,
conditions and motifs. A colored star indicates adjusted P<.05 against
zero residual, not significance between agents. Nonsignificance does not
establish equivalence. These trial intervals differ from the session
bootstrap in the separate absolute-deviation supplement.

STOP/choice are disabled for matched-length samples; this is not the full
agent conditional on T. Parameters and original transition/DDM samples
are fixed; new non-DDM matched-length samples alone are added. Non-DDM is
fitted per condition and DDM jointly across five conditions, so the plot
does not isolate diffusion necessity. TEST reuse is exploratory.
Source: comparison_patterns.csv and saved per-task sequence_statistics.joblib.
""")


def run():
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    archive_scores()
    organize_panels()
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
    for name, function in (("switch_by_coverage_probabilities", search_organization),
                            ("sequence_patterns", sequence_patterns)):
        height = 130 if name == "sequence_patterns" else 100
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        axes = function(fig, (.04, .04, .94, .90), data)
        if name == "sequence_patterns":
            handles = [Line2D([], [], color=INK[s], ls="none", marker="o", ms=2.5,
                                mfc=INK[s] if s in ("transition", NON_DDM) else "white", label=NAMES[s])
                       for s in MODELS]
            legend(axes[0, 0], handles, loc="center right", fontsize=4.2)
        save(fig, OUT / "supplementary" / name)
    (OUT / "supplementary/sequence_patterns_caption.md").write_text("""# Supplement | Multi-step pattern correspondence

Rows are monkeys, columns are the five conditions. Each of six patterns is
scored once per sequence according to whether it occurs at least once;
patterns can overlap. Grey filled, blue open, orange open and green filled points denote
the transition, no-forgetting, forgetting and non-DDM policies. The x-value is
100*abs(P(model pattern)-P(monkey pattern)), in percentage points; smaller
means closer correspondence. The six patterns retain the Figure2 definitions.
All models use the same TEST tasks with T>=3 and their real first node and T,
with 128 saved sampled sequences per task. This is an exploration-policy
intervention with STOP/choice disabled, not the full agent conditional on T.
Repeats are averaged within task. Each paired session-bootstrap draw first
subtracts model and observed probabilities, then takes the absolute value;
intervals are 95% percentile intervals from 2,000 draws, with task fallback
for one session.
Intervals condition on fitted parameters and saved samples, not refitting.
Source:data/paper/figure6/comparison_behavior.csv, metric pattern_deviation.
""")
    search_comparison()
    pattern_comparison()
    (OUT / "figure6_caption.md").write_text(CAPTION)
    manifest = dict(figure="figure6_behavioral_explanation", panels={k: f.__name__ for k, f in PANELS},
                    models=list(SOURCES), columns=list(CONDITIONS), rows=list(GROUPS),
                    main_metrics=["root_down", "middle_down", "cross_side"],
                    width_mm=183, height_mm=260, png_dpi=450, formats=["png", "pdf", "svg"],
                    source_colors=INK, condition_colors=COLORS, legends="inside axes",
                    supplementary_search=dict(file="supplementary/search_organization_comparison",
                                              rows=["transition", "non-DDM", "both DDM variants"], columns=4,
                                              intervals="Figure2b trial-based 95% t; CR1 for switching",
                                              stars="Original170-cell transition Holm family; new510-cell trained-agent Holm family; DDM filled/open=no forgetting/forgetting"),
                    supplementary_patterns=dict(file="supplementary/sequence_patterns_comparison",
                                                rows=["transition", NON_DDM, "no_forgetting", "forgetting"], columns=2,
                                                intervals="Figure2d paired-trial 95% t; original60/new180 Holm families"),
                    scope="Exploration policies: independent per-condition non-DDM versus joint DDM; not isolated diffusion necessity.")
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patterns-only", action="store_true", help="Draw only the signed Figure2d policy comparison supplement.")
    args = parser.parse_args()
    if args.patterns_only:
        set_style()
        pattern_comparison()
    else:
        run()
