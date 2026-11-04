#!/usr/bin/env python
"""Figure 5: path competition, contrast trajectories, drift and search length."""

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
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from scripts.paper.figure1.plot import set_style, heading
from scripts.paper.figures2_6.common import DATA, FIGURES, GROUPS, CONDITIONS, VARIANTS
from scripts.paper.figures2_6.plot_common import grid, save
from scripts.paper.style import COLORS, LABELS, INK, MONKEY_MARKERS, legend, condition_handles, model_handles

OUT = FIGURES / "figure5"
MODEL_NAMES = {"no_forgetting": "No forgetting", "forgetting": "Forgetting"}
LENGTH_COLORS = ("#222222", "#727272", "#AAAAAA")


def read_tables():
    data = {key: pd.read_csv(DATA / "figure5" / f"evidence_{key}.csv")
            for key in ("population", "drift", "length_curves", "examples", "length_selection",
                        "reward_drift", "competition", "leader_switches")}
    data["example_info"] = json.loads((DATA / "figure5/evidence_examples.json").read_text())
    return data


def label(ax, text):
    ax.set_title(text, loc="left", fontsize=6, pad=2)


def boundary(ax):
    ax.axhline(1, color=INK, lw=.55, ls=":", zorder=0)
    ax.axhline(0, color="#CCCCCC", lw=.4, zorder=0)


def examples(fig, rect, data, *, complete=False):
    models = VARIANTS if complete else VARIANTS[:1]
    axes = grid(fig, rect, len(models), 4, left=.045, gap_x=.08,
                bottom=.21 if not complete else .15, top=.085,
                gap_y=.30 if complete else 0)
    table = data["examples"]
    y_min = min(-.5, np.floor(table.evidence.min() * 2) / 2)
    for r, model in enumerate(models):
        for c, (monkey, source) in enumerate((m, s) for m in GROUPS for s in ("Inferred", "Simulated")):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.monkey.eq(monkey) & table.source.eq(source)]
            info = next(row for row in data["example_info"]
                        if row["model"] == model and row["monkey"] == monkey and row["source"] == source)
            for _, curve in part.loc[~part.chosen].groupby("path"):
                ax.plot(curve.time, curve.evidence, color="#AAAAAA", lw=.55, alpha=.85)
            curve = part.loc[part.chosen]
            ax.plot(curve.time, curve.evidence, color=COLORS["c0.0625"], lw=1.1)
            boundary(ax)
            # Visits occur at interval boundaries; labels are external node IDs 1..14.
            for step, node in enumerate(info["fixation_seq"], start=1):
                ax.plot([step, step], [1.08, 1.13], color=INK, lw=.4)
                ax.text(step, 1.16, str(node), fontsize=4.5, ha="center", va="bottom")
            ax.set_xlim(0, info["end"] + .25)
            ax.set_ylim(y_min, 1.45)
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.set_xlabel("Decision intervals", labelpad=1.5)
            if r == 0:
                label(ax, f"{monkey} · {source}")
            if c == 0:
                ax.set_ylabel((MODEL_NAMES[model] + "\n" if complete else "") + "Evidence / B")
            if r == c == 0:
                legend(ax, [Line2D([], [], color=COLORS["c0.0625"], lw=1, label="Chosen"),
                            Line2D([], [], color="#999999", lw=.6, label="Other paths")],
                       loc="lower left", fontsize=4.9)


def average_evidence(fig, rect, data):
    row_keys = [(model, source) for source in ("Inferred", "Simulated") for model in VARIANTS]
    axes = grid(fig, rect, len(row_keys), 4, left=.055, gap_x=.08,
                bottom=.075, top=.055, gap_y=.095)
    columns = [(monkey, signal) for monkey in GROUPS for signal in ("Chosen", "Unchosen")]
    table = data["population"]
    other = table.loc[table.signal.eq("Unchosen") & table.x.le(18)]
    other_min = min(-.25, np.floor((other["mean"] - other["sem"]).min() * 4) / 4)
    other_max = max(.15, np.ceil((other["mean"] + other["sem"]).max() * 4) / 4)
    for r, (model, source) in enumerate(row_keys):
        for c, (monkey, signal) in enumerate(columns):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.source.eq(source)
                             & table.monkey.eq(monkey) & table.signal.eq(signal) & table.x.le(18)]
            for condition in CONDITIONS:
                curve = part.loc[part.condition.eq(condition)].sort_values("x")
                ax.fill_between(curve.x, curve["mean"] - curve["sem"], curve["mean"] + curve["sem"],
                                color=COLORS[condition], alpha=.13, lw=0)
                ax.plot(curve.x, curve["mean"], color=COLORS[condition], lw=.85)
            ax.axhline(0, color="#CCCCCC", lw=.4, zorder=0)
            if signal == "Chosen":
                ax.axhline(1, color=INK, lw=.55, ls=":", zorder=0)
                ax.set_ylim(-.25, 1.17)
                ax.set_yticks([0, .5, 1])
            else:
                ax.set_ylim(other_min, other_max)
            ax.set_xlim(0, 18)
            ax.set_xticks([0, 6, 12, 18])
            if r == 0:
                label(ax, f"{monkey} · {'Chosen' if signal == 'Chosen' else 'Others'}")
            if r == len(row_keys) - 1:
                ax.set_xlabel("Decision intervals", labelpad=1.5)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(source + "\n" + MODEL_NAMES[model] + "\nEvidence / B",
                              fontsize=5.8, labelpad=2)
            if r == 0 and c == 1:
                legend(ax, condition_handles(), loc="upper right", ncol=3, fontsize=4.7)


def drift_rates(fig, rect, data):
    axes = grid(fig, rect, 1, 4, left=.045, gap_x=.065, bottom=.28, top=.09)
    table = data["drift"]
    for c, (monkey, signal) in enumerate((m, s) for m in GROUPS for s in ("Chosen", "Unchosen")):
        ax = axes[0, c]
        for mi, model in enumerate(VARIANTS):
            for si, source in enumerate(("Inferred", "Simulated")):
                part = table.loc[table.model.eq(model) & table.monkey.eq(monkey)
                                 & table.signal.eq(signal) & table.source.eq(source)]
                part = part.set_index("condition").loc[list(CONDITIONS)]
                x = np.arange(5) + ((mi * 2 + si) - 1.5) * .105
                color = INK if si == 0 else "#999999"
                style = "-" if mi == 0 else "--"
                ax.plot(x, part["mean"], color=color, ls=style, lw=.65,
                        marker=MONKEY_MARKERS[monkey], ms=2.4,
                        mfc=color if mi == 0 else "white", mew=.6)
                for xx, (_, row) in zip(x, part.iterrows()):
                    ax.vlines(xx, row.ci_low, row.ci_high, color=color, lw=.6)
        view = table.loc[table.monkey.eq(monkey)]
        low = min(0, view.ci_low.min())
        high = view.ci_high.max()
        ax.set_ylim(low - .06 * (high - low), high + .42 * (high - low))
        ax.axhline(0, color="#CCCCCC", lw=.4)
        ax.set_xlim(-.4, 4.4)
        ax.set_xticks(range(5), LABELS, rotation=30, ha="right", rotation_mode="anchor", fontsize=5.5)
        ax.set_xlabel("Contrast", labelpad=1.5)
        label(ax, f"{monkey} · {'Chosen' if signal == 'Chosen' else 'Others'}")
        if c == 0:
            ax.set_ylabel("Mean drift")
            legend(ax, [Line2D([], [], color=INK, lw=.8, label="Inferred"),
                        Line2D([], [], color="#999999", lw=.8, label="Simulated")],
                   loc="upper left", fontsize=4.7)
        if c == 1:
            legend(ax, model_handles(), loc="upper left", fontsize=4.6)


def length_trajectories(fig, rect, data, *, complete=False):
    columns = [(m, s) for m in GROUPS for s in (("Inferred", "Simulated") if complete else ("Inferred",))]
    axes = grid(fig, rect, 2, len(columns), left=.045, gap_x=.085 if complete else .10,
                bottom=.15, top=.07, gap_y=.23)
    table = data["length_curves"]
    for r, model in enumerate(VARIANTS):
        for c, (monkey, source) in enumerate(columns):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.monkey.eq(monkey)
                             & table.source.eq(source) & table.selected_length]
            handles = []
            for color, length in zip(LENGTH_COLORS, sorted(part.length.unique())):
                curve = part.loc[part.length.eq(length) & part.x.le(length + 1.5)].sort_values("x")
                ax.fill_between(curve.x, curve.q10, curve.q90, color=color, alpha=.13, lw=0)
                ax.plot(curve.x, curve["mean"], color=color, lw=.85)
                tasks = int(curve.tasks.iloc[0])
                text = f"T={length}" if complete else f"T={length}, n={tasks}"
                handles.append(Line2D([], [], color=color, lw=1, label=text))
            boundary(ax)
            ax.set_xlim(0, part.length.max() + 1.5)
            ax.set_ylim(-.95, 1.18)
            ax.set_yticks([-.5, 0, .5, 1])
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            if r == 0:
                label(ax, f"{monkey} · {source}" if complete else monkey)
            if r == 1:
                ax.set_xlabel("Decision intervals", labelpad=1.5)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(MODEL_NAMES[model] + "\nChosen evidence / B", fontsize=5.8, labelpad=2)
            legend(ax, handles, loc="lower right", ncol=3, fontsize=4.7)


def reward_drift(fig, rect, data):
    axes = grid(fig, rect, 1, 4, left=.045, gap_x=.075, bottom=.23, top=.12)
    table = data["reward_drift"].loc[data["reward_drift"].metric.eq("drift")]
    low, high = table.lower.min(), table.upper.max()
    columns = [(monkey, model) for monkey in GROUPS for model in VARIANTS]
    for c, (monkey, model) in enumerate(columns):
        ax = axes[0, c]
        for condition in CONDITIONS:
            curve = table.loc[table.model.eq(model) & table.monkey.eq(monkey)
                              & table.condition.eq(condition)].sort_values("reward")
            ax.fill_between(curve.reward, curve.lower, curve.upper, color=COLORS[condition], alpha=.08, lw=0)
            ax.plot(curve.reward, curve["mean"], color=COLORS[condition], lw=.8,
                    marker=MONKEY_MARKERS[monkey], ms=2, mew=.5)
        ax.axhline(0, color="#BBBBBB", lw=.4)
        ax.set_xlim(.7, 6.3)
        ax.set_xticks(range(1, 7))
        ax.set_ylim(low - .07 * (high - low), high + .07 * (high - low))
        label(ax, f"{monkey} · {MODEL_NAMES[model]}")
        ax.set_xlabel("Observed node reward", fontsize=5.8, labelpad=1)
        if c == 0:
            ax.set_ylabel("Drift (in − out)", fontsize=5.8, labelpad=1)


def competition(fig, rect, data):
    axes = grid(fig, rect, 2, 4, left=.045, gap_x=.09, bottom=.17, top=.065, gap_y=.24)
    table = data["competition"]
    columns = [(monkey, metric) for monkey in GROUPS for metric in ("stopping", "choice")]
    for r, model in enumerate(VARIANTS):
        for c, (monkey, metric) in enumerate(columns):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.monkey.eq(monkey) & table.metric.eq(metric)]
            for condition in CONDITIONS:
                rows = part.loc[part.condition.eq(condition) & part.n.ge(20)]
                real = rows.loc[rows.source.eq("Observed")].sort_values("bin")
                simulated = rows.loc[rows.source.eq("Simulated")].sort_values("bin")
                color = COLORS[condition]
                ax.vlines(real.x, real.lower.clip(0, 1), real.upper.clip(0, 1), color=color, lw=.5)
                ax.plot(real.x, real["mean"], ls="none", marker=MONKEY_MARKERS[monkey],
                        ms=2.6, mew=.4, color=color)
                ax.fill_between(simulated.x, simulated.lower.clip(0, 1), simulated.upper.clip(0, 1),
                                color=color, alpha=.07, lw=0)
                ax.plot(simulated.x, simulated["mean"], color=color, lw=.8)
            ax.set_ylim(-.025, 1.025)
            ax.set_yticks([0, .5, 1])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(3))
            if r == 0:
                label(ax, monkey)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Leading evidence / B" if metric == "stopping" else "Leader gap / B",
                              fontsize=5.8, labelpad=1)
            metric_label = "P(stop)" if metric == "stopping" else "P(leader chosen)"
            ax.set_ylabel((MODEL_NAMES[model] + "\n" if c == 0 else "") + metric_label,
                          fontsize=5.8, labelpad=1)
            if r == 0 and c == 0:
                legend(ax, [Line2D([], [], color=INK, marker="o", ls="none", ms=2.5, label="Observed"),
                            Line2D([], [], color=INK, lw=.8, label="Simulated")],
                       loc="upper left", fontsize=4.7)


def leadership(fig, rect, data):
    axes = grid(fig, rect, 2, 2, left=.065, gap_x=.14, bottom=.16, top=.065, gap_y=.23)
    table = data["leader_switches"]
    for r, model in enumerate(VARIANTS):
        for c, monkey in enumerate(GROUPS):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.monkey.eq(monkey)]
            for condition in CONDITIONS:
                rows = part.loc[part.condition.eq(condition) & part.n.ge(20)]
                real = rows.loc[rows.source.eq("Observed")].sort_values("step")
                simulated = rows.loc[rows.source.eq("Simulated")].sort_values("step")
                ax.vlines(real.step, real.lower.clip(0, 1), real.upper.clip(0, 1), color=COLORS[condition], lw=.45)
                ax.plot(real.step, real["mean"], ls="none", marker=MONKEY_MARKERS[monkey],
                        ms=2.4, mew=.4, color=COLORS[condition])
                ax.plot(simulated.step, simulated["mean"], color=COLORS[condition], lw=.8)
            ax.set_ylim(-.025, 1.025)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
            ax.set_xlim(1.7, 15.3)
            ax.set_xticks([2, 5, 10, 15])
            if r == 0:
                label(ax, monkey)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Completed visits")
            if c == 0:
                ax.set_ylabel(MODEL_NAMES[model] + "\nLeader switches")
            if r == c == 0:
                legend(ax, condition_handles(), loc="upper right", ncol=2, fontsize=5)
            if r == 0 and c == 1:
                legend(ax, [Line2D([], [], color=INK, marker="o", ls="none", ms=2.5, label="Observed"),
                            Line2D([], [], color=INK, lw=.8, label="Simulated")], loc="upper left", fontsize=5)


PANELS = [("a", average_evidence), ("b", reward_drift), ("c", competition), ("d", drift_rates)]
LAYOUT = [(.06, .61, .90, .355), (.06, .395, .90, .175),
          (.06, .18, .90, .175), (.06, .025, .90, .12)]


def archive_previous():
    """The former Figure 5 is now Figure 4 material; retain it as historical output."""
    old_panels = ("a_count_distributions", "b_count_quantiles", "b_distribution_statistics",
                  "c_behavioral_effects", "d_generated_choice_quality")
    paths = [*OUT.glob("figure5_closed_loop_behavior.*")]
    for name in old_panels:
        paths.extend((OUT / "panels").glob(f"{name}.*"))
    for path in paths:
        if path.is_file():
            destination = OUT / "supplementary/historical_generative" / path.relative_to(OUT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)
    caption = OUT / "figure5_caption.md"
    destination = OUT / "supplementary/historical_generative/figure5_caption.md"
    if caption.exists() and not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        caption.rename(destination)
    manifest = OUT / "figure_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["panels"].get("b") == "contrast_trajectories":
        old = OUT / "supplementary/previous_average_trajectories"
        old.mkdir(parents=True, exist_ok=True)
        for path in [*OUT.glob("figure5_evidence_accumulation.*"), *OUT.glob("panels/*"),
                     OUT / "figure5_caption.md", manifest]:
            destination = old / path.relative_to(OUT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.rename(destination)


CAPTION = """# Fig.5 | Eight-path evidence accumulation and commitment

**a.** Condition-average evidence for the eventually chosen path and the mean
of the other seven paths. Columns: Xixi chosen/others, Yaya chosen/others.
Rows: inferred no forgetting, inferred forgetting, simulated no forgetting,
simulated forgetting. Five colors identify No mask and the four contrasts.
X is time from exploration onset in model decision intervals; Y is E/B.
Every condition/source has a fixed completed cohort. After each trial stops,
its chosen evidence is held at B and other evidences at their terminal values,
so changing trial composition cannot create the average trajectory. No time
warping is applied. Lines: means; bands: pointwise task-cluster ±1 SEM,
with three simulation seeds nested in task. These are not trial-spread or full
diffusion-noise bands. Inferred trajectories condition on observed visits,
terminal interval and choice; simulations use the saved freely generated
histories. Censored simulated runs are excluded and reported. Arrival at B
is imposed by the stopping/posterior condition, not independent validation.
The slope of this stopped population mean is not the instantaneous drift.

**b.** Relative evidence-growth rate after first visits. For a newly visited
node j, use the actual next-interval drift v_t=s_t-rho*s_(t-1), average over
paths containing j and over paths not containing j, and subtract the latter
from the former. Positive values mean that the containing paths have higher
drift, not necessarily positive absolute drift. X is the displayed reward
1–6. Within every reward/condition, nodes supported at all six levels receive
equal weight, removing differences in node sampling frequency. Lines are
node-standardized means; bands are session-cluster influence t95% intervals
(task clusters for a one-session dataset), with within-node residuals accounting
for reestimated weights. Four columns: Xixi no forgetting, Xixi forgetting,
Yaya no forgetting, Yaya forgetting. Only observed
histories are replayed; neither final choice nor future visits enter the drift.
The plotted quantity is the deterministic rate entering the diffusion process,
not a score update or an accumulated evidence level. History subtraction,
peripheral belief updates and both mean/entropy changes are retained, so this
is not an isolated causal reward effect or a measured neural response. Model
time is a unit decision interval, not seconds; the diffusion scale is fixed at 1.

**c.** Forward path competition and subsequent behavior. For both observed and
simulated histories, filter eight accumulator distributions using only the
prefix and survival to the current interval. No final choice, terminal length,
or future visit conditions these states. Left plot per monkey: empirical next-
interval STOP rate versus the maximum of the eight filtered mean evidences E/B.
Right: frequency of the eventual choice matching the CURRENT leading path,
versus its mean-evidence gap over the second-ranked path, divided by B. Each
condition/model uses six bins determined from observed TRAIN prefixes; the
same edges are used for observed/simulated histories. Points and whiskers:
observed; lines/bands: simulations. Intervals are session/task-cluster influence
t95%; rate intervals are intersected with [0,1] for display. Initial tied states
and censored terminal states are excluded; censored runs supply no eventual-
choice label at any prefix. Cells require 20 tasks. Variation
in time/drift/history composition across bins is not removed, so the curves
are descriptive associations, not isolated causal gap effects or calibration
plots. The fitted stopping rule remains the absolute fixed boundary, not a
gap threshold. Supplemental leader switches are defined only at visit boundaries.

**d.** Time-averaged drift for each trial and path, before averaging trials:

\\[
\\bar v_{i,p}=\\frac{\\sum_{t<T_i}v_{i,t,p}+u_i v_{i,T_i,p}}{T_i+u_i},
\\qquad v_{i,t,p}=s_{i,t,p}-\\rho s_{i,t-1,p}.
\\]

The inferred quantity averages this ratio over posterior terminal durations;
the simulated quantity uses the saved duration. Chosen and the mean of other
paths are separated. Dark/light lines: inferred/simulated. Solid filled/dashed
open: no forgetting/forgetting. Circles/squares: Xixi/Yaya. Error bars are the
existing 1,000-task-cluster bootstrap percentile 95% intervals, with seeds nested
within task. The fitted diffusion scale is one; drift is in model interval units.
No monotonic contrast effect is imposed or selected after inspection.

**Supplement.** Eight-path single-trial examples from both memory models;
and chosen evidence at c=0.0625, grouped by exact observed T nearest the 25th,
50th and 75th percentiles. The same three T values are used for both memory
models and data sources, but each source is grouped by its own generated or
observed count. Both sources are shown in the supplement. Each group has a fixed
cohort and is shown through T+1.5, holding at B after STOP. Lines are means;
bands are pointwise 10–90% quantiles of trial conditional means, not mean CIs or
the complete diffusion distribution. Simulated quantiles pool completed runs;
Counts in the source table refer to distinct tasks, not three times that many
independent observations; all source/group counts are retained in the CSV.

All panels describe 50,262 legal tasks, including TRAIN, not an additional held-
out test. The mean trajectories and global drift summary (a/d) remain outcome-
conditioned retrospective analyses; b/c do not condition their states on final
outcomes. No evidence here is a direct neural measurement. Arrival at B in a
is a stopping/posterior condition, not independent validation. Model time is
decision intervals, not seconds. Original model weights and simulations are
unchanged. Sources and counts are in
evidence_sources.json/evidence_dynamics_sources.json.

Method inspirations (adaptations to this task, not identical analyses):
[Krajbich & Rangel 2011](https://www.rnl.caltech.edu/publications/pdf/krajbich2011.pdf);
[Bollimunta et al. 2012](https://www.jneurosci.org/content/jneuro/32/37/12684.full.pdf).
"""


def run():
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    archive_previous()
    data = read_tables()
    fig = plt.figure(figsize=(183 / 25.4, 280 / 25.4))
    for (letter, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, "")
        function(fig, rect, data)
    save(fig, OUT / "figure5_evidence_accumulation")
    for letter, function in PANELS:
        height = {"a": 200, "b": 70, "c": 140, "d": 70}[letter]
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (.06, .07, .90, .86)
        heading(fig, rect, letter, "")
        function(fig, rect, data)
        if letter == "b":
            legend(fig.axes[-1], condition_handles(), loc="upper left", fontsize=5)
        if letter == "c":
            legend(fig.axes[2], condition_handles(), loc="upper left", fontsize=5, ncol=2)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    for name, function, height in (("example_competition", examples, 115),
                                    ("length_evidence", length_trajectories, 125)):
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        function(fig, (.06, .06, .90, .90), data, complete=True)
        save(fig, OUT / "supplementary" / name)
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    leadership(fig, (.06, .06, .90, .90), data)
    save(fig, OUT / "supplementary/leader_switches")
    (OUT / "figure5_caption.md").write_text(CAPTION)
    manifest = dict(figure="figure5_evidence_accumulation", models=list(VARIANTS),
        panels={letter: function.__name__ for letter, function in PANELS},
        main_sources=dict(a="Condition-average chosen/other E/B, both models and inferred/simulated histories",
                          b="Actual post-visit relative drift, both models, observed histories",
                          c="Forward-only evidence and subsequent behavior, both models/sources",
                          d="Retrospective inferred/simulated time-average drift, both models"),
        sources=str(DATA / "figure5/evidence_sources.json"),
        forward_sources=str(DATA / "figure5/evidence_dynamics_sources.json"),
        visual_encoding=dict(contrast_colors=COLORS, monkey_markers=MONKEY_MARKERS,
                             length_colors=LENGTH_COLORS, legends="inside axes"),
        width_mm=183, height_mm=280, formats=["png", "pdf", "svg"], png_dpi=450)
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
