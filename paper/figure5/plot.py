#!/usr/bin/env python
"""Figure 5: path competition, contrast trajectories, drift and search length."""

import argparse
import hashlib
import json
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figure1.plot import heading, set_style
from paper.figures2_6.common import DATA, FIGURES
from paper.figures2_6.plot_common import grid, save
from paper.style import COLORS, INK, LABELS, MONKEY_MARKERS, condition_handles, legend

OUT = FIGURES / "figure5"
VARIANTS = ("forgetting",)
LENGTH_COLORS = ("#222222", "#727272", "#AAAAAA")


def read_tables():
    data = {
        key: pd.read_csv(DATA / "figure5" / f"evidence_{key}.csv")
        for key in (
            "drift",
            "length_curves",
            "examples",
            "length_selection",
            "reward_drift",
            "competition",
            "leader_switches",
        )
    }
    data["population"] = pd.read_csv(DATA / "figure5/evidence_population_active.csv")
    data["example_info"] = json.loads((DATA / "figure5/evidence_examples.json").read_text())
    for key in (
        "drift",
        "length_curves",
        "examples",
        "reward_drift",
        "competition",
        "leader_switches",
        "population",
    ):
        data[key] = data[key].loc[data[key].model.isin(VARIANTS)]
    return data


def label(ax, text):
    ax.set_title(text, loc="left", fontsize=6, pad=2)


def boundary(ax):
    ax.axhline(1, color=INK, lw=0.55, ls=":", zorder=0)
    ax.axhline(0, color="#CCCCCC", lw=0.4, zorder=0)


def examples(fig, rect, data, *, complete=False):
    models = VARIANTS
    axes = grid(
        fig,
        rect,
        len(models),
        4,
        left=0.045,
        gap_x=0.08,
        bottom=0.21 if not complete else 0.15,
        top=0.085,
        gap_y=0.30 if complete else 0,
    )
    table = data["examples"]
    y_min = min(-0.5, np.floor(table.evidence.min() * 2) / 2)
    for r, model in enumerate(models):
        for c, (monkey, source) in enumerate((m, s) for m in GROUPS for s in ("Inferred", "Simulated")):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.monkey.eq(monkey) & table.source.eq(source)]
            info = next(
                row
                for row in data["example_info"]
                if row["model"] == model and row["monkey"] == monkey and row["source"] == source
            )
            for _, curve in part.loc[~part.chosen].groupby("path"):
                ax.plot(curve.time, curve.evidence, color="#AAAAAA", lw=0.55, alpha=0.85)
            curve = part.loc[part.chosen]
            ax.plot(curve.time, curve.evidence, color=COLORS["c0.0625"], lw=1.1)
            boundary(ax)
            # Visits occur at interval boundaries; labels are external node IDs 1..14.
            for step, node in enumerate(info["fixation_seq"], start=1):
                ax.plot([step, step], [1.08, 1.13], color=INK, lw=0.4)
                ax.text(step, 1.16, str(node), fontsize=4.5, ha="center", va="bottom")
            ax.set_xlim(0, info["end"] + 0.25)
            ax.set_ylim(y_min, 1.45)
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.set_xlabel("Decision intervals", labelpad=1.5)
            if r == 0:
                label(ax, f"{monkey} · {source}")
            if c == 0:
                ax.set_ylabel("Evidence / B")
            if r == c == 0:
                legend(
                    ax,
                    [
                        Line2D([], [], color=COLORS["c0.0625"], lw=1, label="Chosen"),
                        Line2D([], [], color="#999999", lw=0.6, label="Other paths"),
                    ],
                    loc="lower left",
                    fontsize=4.9,
                )


def raw_population(table):
    """B is fixed within each curve, so means and SEM scale identically."""
    return table.assign(mean=table["mean"] * table.boundary, sem=table["sem"] * table.boundary)


def average_evidence(fig, rect, data, *, raw=False):
    row_keys = [(model, source) for source in ("Inferred", "Simulated") for model in VARIANTS]
    axes = grid(fig, rect, len(row_keys), 4, left=0.055, gap_x=0.08, bottom=0.075, top=0.055, gap_y=0.095)
    columns = [(monkey, signal) for monkey in GROUPS for signal in ("Chosen", "Unchosen")]
    table = data["population"].loc[data["population"].model.isin(VARIANTS)]
    if raw:
        table = raw_population(table)
    table = table.copy()
    # Summing three seed weights of 1/3 can put exactly20 just below20.
    supported = table.tasks.ge(20) & table.expected_tasks.round(8).ge(20)
    table.loc[~supported, ["mean", "sem"]] = np.nan
    chosen = table.loc[table.signal.eq("Chosen") & table.x.le(18)]
    if raw:
        low = min(0.0, (chosen["mean"] - chosen["sem"]).min())
        high = max(table.boundary.max(), (chosen["mean"] + chosen["sem"]).max())
        chosen_limits = (low - 0.04 * (high - low), high + 0.10 * (high - low))
    other = table.loc[table.signal.eq("Unchosen") & table.x.le(18)]
    other_min = min(-0.25, np.floor((other["mean"] - other["sem"]).min() * 4) / 4)
    other_max = max(0.15, np.ceil((other["mean"] + other["sem"]).max() * 4) / 4)
    for r, (model, source) in enumerate(row_keys):
        for c, (monkey, signal) in enumerate(columns):
            ax = axes[r, c]
            part = table.loc[
                table.model.eq(model)
                & table.source.eq(source)
                & table.monkey.eq(monkey)
                & table.signal.eq(signal)
                & table.x.le(18)
            ]
            for condition in CONDITIONS:
                curve = part.loc[part.condition.eq(condition)].sort_values("x")
                ax.fill_between(
                    curve.x,
                    curve["mean"] - curve["sem"],
                    curve["mean"] + curve["sem"],
                    color=COLORS[condition],
                    alpha=0.13,
                    lw=0,
                )
                ax.plot(curve.x, curve["mean"], color=COLORS[condition], lw=0.85)
            ax.axhline(0, color="#CCCCCC", lw=0.4, zorder=0)
            if signal == "Chosen":
                bound = float(part.boundary.iloc[0]) if raw else 1.0
                ax.axhline(bound, color=INK, lw=0.55, ls=":", zorder=0)
                if raw:
                    ax.set_ylim(*chosen_limits)
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                    ax.annotate(
                        f"B={bound:.2f}",
                        (0.98, bound),
                        xycoords=ax.get_yaxis_transform(),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha="right",
                        va="bottom",
                        fontsize=4.7,
                    )
                else:
                    low = min(-0.25, np.floor((chosen["mean"] - chosen["sem"]).min() * 4) / 4)
                    high = max(1.17, (chosen["mean"] + chosen["sem"]).max())
                    ax.set_ylim(low, high)
                    ax.set_yticks([0, 0.5, 1])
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
                unit = "Evidence" if raw else "Evidence / B"
                ax.set_ylabel(source + "\n" + unit, fontsize=5.8, labelpad=2)
            if r == 0 and c == 1:
                legend(ax, condition_handles(), loc="upper right", ncol=3, fontsize=4.7)


def raw_evidence():
    """Add a raw-unit version of panel a without touching the normalized output."""
    source = DATA / "figure5/evidence_population_active.csv"
    table = pd.read_csv(source)
    raw_population(table).to_csv(DATA / "figure5/evidence_population_raw.csv", index=False)
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    average_evidence(fig, (0.06, 0.07, 0.90, 0.86), {"population": table}, raw=True)
    save(fig, OUT / "supplementary/average_evidence_raw")
    (OUT / "supplementary/average_evidence_raw_caption.md").write_text(
        """# Supplement | Active-trial mean evidence in raw diffusion units

Same Figure5a active-trial selection and onset alignment, using E
instead of E/B. Two rows: inferred and simulated DDM. The DDM includes its fitted belief
retention parameter; no separate memory-model comparison is displayed. Columns: Xixi chosen,
Xixi others, Yaya chosen and Yaya others. Colors retain the five conditions.
Within each trial the others are averaged over seven paths; then trials
are averaged. Inferred trajectories are retrospective posterior means
conditioned on real visits, terminal interval and choice; they are not
direct observations. Simulated histories are freely generated by the agent.

Each curve has a single fitted positive boundary B, shared across all its
trials; the joint fit also shares B across five conditions. Multiplying the
normalized mean and SEM by this B exactly recovers raw mean and SEM. Bands
remain task-cluster mean +/-1 SEM; three seeds are nested within task.
This unit conversion needs no additional replay or simulation. A trial/run
contributes only through its stopping time; no terminal value is carried
forward. Real terminal times are uncertain: each of64 posterior draws exits
at its own STOP, giving a per-task survival weight at each time. Simulation
seeds are treated likewise, not as independent tasks. Means are ratios of
summed evidence numerators to summed survival weights. Task counts and
effective task equivalents decrease over time and are saved in the source
CSV; cells below20 tasks or20 equivalents are blank. Truncation exclusions
are unchanged.

X is decision intervals0-18, not seconds. Chosen axes share one raw scale;
other axes share another raw scale. Dotted lines on chosen axes show that
model's actual B, labeled numerically. Population curves need not reach B.
Their slopes mix evidence evolution and changing survivor composition,
and are not interpreted as instantaneous drift. All legal tasks, including
TRAIN, contribute; this is descriptive, not held-out validation.

Source: data/paper/figure5/evidence_population_raw.csv; active normalized
source and hashes are recorded in evidence_population_raw_sources.json.
Previous fixed-cohort figures are archived separately. Parameters, original
trajectory caches and simulations are unchanged.
"""
    )
    boundaries = table[["monkey", "model", "boundary"]].drop_duplicates().to_dict("records")
    provenance = dict(
        source=str(source),
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        transform="raw_mean=mean(E/B)*B; raw_SEM=SEM(E/B)*B; one fixed B per curve.",
        boundaries=boundaries,
        alignment="Active trials only; each posterior draw/run exits after its own STOP.",
        error="Pointwise task-cluster +/-1 SEM; three seeds nested in task.",
        refitting=False,
        new_simulation=False,
    )
    (DATA / "figure5/evidence_population_raw_sources.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


def drift_rates(fig, rect, data):
    axes = grid(fig, rect, 1, 4, left=0.045, gap_x=0.065, bottom=0.28, top=0.09)
    table = data["drift"].loc[data["drift"].model.eq("forgetting")]
    for c, (monkey, signal) in enumerate((m, s) for m in GROUPS for s in ("Chosen", "Unchosen")):
        ax = axes[0, c]
        for si, source in enumerate(("Inferred", "Simulated")):
            part = table.loc[table.monkey.eq(monkey) & table.signal.eq(signal) & table.source.eq(source)]
            part = part.set_index("condition").loc[list(CONDITIONS)]
            x = np.arange(5) + (si - 0.5) * 0.105
            color = INK if si == 0 else "#999999"
            ax.plot(
                x,
                part["mean"],
                color=color,
                ls="--",
                lw=0.65,
                marker=MONKEY_MARKERS[monkey],
                ms=2.4,
                mfc="white",
                mew=0.6,
            )
            for xx, (_, row) in zip(x, part.iterrows()):
                ax.vlines(xx, row.ci_low, row.ci_high, color=color, lw=0.6)
        view = table.loc[table.monkey.eq(monkey)]
        low, high = min(0, view.ci_low.min()), view.ci_high.max()
        ax.set_ylim(low - 0.06 * (high - low), high + 0.42 * (high - low))
        ax.axhline(0, color="#CCCCCC", lw=0.4)
        ax.set_xlim(-0.4, 4.4)
        ax.set_xticks(range(5), LABELS, rotation=30, ha="right", rotation_mode="anchor", fontsize=5.5)
        ax.set_xlabel("Contrast", labelpad=1.5)
        label(ax, f"{monkey} · {'Chosen' if signal == 'Chosen' else 'Others'}")
        if c == 0:
            ax.set_ylabel("Mean drift")
            legend(
                ax,
                [
                    Line2D([], [], color=INK, lw=0.8, label="Inferred"),
                    Line2D([], [], color="#999999", lw=0.8, label="Simulated"),
                ],
                loc="upper left",
                fontsize=4.7,
            )


def length_trajectories(fig, rect, data, *, complete=False):
    columns = [(m, s) for m in GROUPS for s in (("Inferred", "Simulated") if complete else ("Inferred",))]
    axes = grid(
        fig,
        rect,
        len(VARIANTS),
        len(columns),
        left=0.045,
        gap_x=0.085 if complete else 0.10,
        bottom=0.15,
        top=0.07,
        gap_y=0.23,
    )
    table = data["length_curves"]
    for r, model in enumerate(VARIANTS):
        for c, (monkey, source) in enumerate(columns):
            ax = axes[r, c]
            part = table.loc[
                table.model.eq(model)
                & table.monkey.eq(monkey)
                & table.source.eq(source)
                & table.selected_length
            ]
            handles = []
            for color, length in zip(LENGTH_COLORS, sorted(part.length.unique())):
                curve = part.loc[part.length.eq(length) & part.x.le(length + 1.5)].sort_values("x")
                ax.fill_between(curve.x, curve.q10, curve.q90, color=color, alpha=0.13, lw=0)
                ax.plot(curve.x, curve["mean"], color=color, lw=0.85)
                tasks = int(curve.tasks.iloc[0])
                text = f"T={length}" if complete else f"T={length}, n={tasks}"
                handles.append(Line2D([], [], color=color, lw=1, label=text))
            boundary(ax)
            ax.set_xlim(0, part.length.max() + 1.5)
            ax.set_ylim(-0.95, 1.18)
            ax.set_yticks([-0.5, 0, 0.5, 1])
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            if r == 0:
                label(ax, f"{monkey} · {source}" if complete else monkey)
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("Decision intervals", labelpad=1.5)
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel("Chosen evidence / B", fontsize=5.8, labelpad=2)
            legend(ax, handles, loc="lower right", ncol=3, fontsize=4.7)


def reward_drift(fig, rect, data):
    axes = grid(fig, rect, 1, 2, left=0.065, gap_x=0.14, bottom=0.23, top=0.12)
    table = data["reward_drift"].loc[data["reward_drift"].metric.eq("drift")]
    low, high = table.lower.min(), table.upper.max()
    columns = [(monkey, model) for monkey in GROUPS for model in VARIANTS]
    for c, (monkey, model) in enumerate(columns):
        ax = axes[0, c]
        for condition in CONDITIONS:
            curve = table.loc[
                table.model.eq(model) & table.monkey.eq(monkey) & table.condition.eq(condition)
            ].sort_values("reward")
            ax.fill_between(
                curve.reward, curve.lower, curve.upper, color=COLORS[condition], alpha=0.08, lw=0
            )
            ax.plot(
                curve.reward,
                curve["mean"],
                color=COLORS[condition],
                lw=0.8,
                marker=MONKEY_MARKERS[monkey],
                ms=2,
                mew=0.5,
            )
        ax.axhline(0, color="#BBBBBB", lw=0.4)
        ax.set_xlim(0.7, 6.3)
        ax.set_xticks(range(1, 7))
        ax.set_ylim(low - 0.07 * (high - low), high + 0.07 * (high - low))
        label(ax, monkey)
        ax.set_xlabel("Observed node reward", fontsize=5.8, labelpad=1)
        if c == 0:
            ax.set_ylabel("Drift (in − out)", fontsize=5.8, labelpad=1)


def competition(fig, rect, data, *, bin_edges=None):
    axes = grid(fig, rect, len(VARIANTS), 4, left=0.045, gap_x=0.09, bottom=0.17, top=0.065, gap_y=0.24)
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
                if bin_edges is not None:
                    # Leave gaps where an equal-width bin has insufficient tasks.
                    bins = range(len(bin_edges[metric]) - 1)
                    real = real.set_index("bin").reindex(bins)
                    simulated = simulated.set_index("bin").reindex(bins)
                color = COLORS[condition]
                ax.vlines(real.x, real.lower.clip(0, 1), real.upper.clip(0, 1), color=color, lw=0.5)
                ax.plot(
                    real.x,
                    real["mean"],
                    ls="none",
                    marker=MONKEY_MARKERS[monkey],
                    ms=2.6,
                    mew=0.4,
                    color=color,
                )
                ax.fill_between(
                    simulated.x,
                    simulated.lower.clip(0, 1),
                    simulated.upper.clip(0, 1),
                    color=color,
                    alpha=0.07,
                    lw=0,
                )
                ax.plot(simulated.x, simulated["mean"], color=color, lw=0.8)
            ax.set_ylim(-0.025, 1.025)
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(3))
            if bin_edges is not None:
                ax.set_xlim(bin_edges[metric][0], bin_edges[metric][-1])
                ax.set_xticks([-1, 0, 1] if metric == "stopping" else [0, 0.5, 1, 1.5])
                ax.set_xticks(bin_edges[metric], minor=True)
            label(ax, monkey)
            ax.set_xlabel(
                "Leading evidence / B" if metric == "stopping" else "Leader gap / B",
                fontsize=5.8,
                labelpad=1,
            )
            metric_label = "P(stop)" if metric == "stopping" else "P(leader chosen)"
            ax.set_ylabel(metric_label, fontsize=5.8, labelpad=1)
            if r == 0 and c == 0:
                legend(
                    ax,
                    [
                        Line2D([], [], color=INK, marker="o", ls="none", ms=2.5, label="Observed"),
                        Line2D([], [], color=INK, lw=0.8, label="Simulated"),
                    ],
                    loc="upper left",
                    fontsize=4.7,
                )
    return axes


def leadership(fig, rect, data):
    axes = grid(fig, rect, len(VARIANTS), 2, left=0.065, gap_x=0.14, bottom=0.16, top=0.065, gap_y=0.23)
    table = data["leader_switches"]
    for r, model in enumerate(VARIANTS):
        for c, monkey in enumerate(GROUPS):
            ax = axes[r, c]
            part = table.loc[table.model.eq(model) & table.monkey.eq(monkey)]
            for condition in CONDITIONS:
                rows = part.loc[part.condition.eq(condition) & part.n.ge(20)]
                real = rows.loc[rows.source.eq("Observed")].sort_values("step")
                simulated = rows.loc[rows.source.eq("Simulated")].sort_values("step")
                ax.vlines(
                    real.step,
                    real.lower.clip(0, 1),
                    real.upper.clip(0, 1),
                    color=COLORS[condition],
                    lw=0.45,
                )
                ax.plot(
                    real.step,
                    real["mean"],
                    ls="none",
                    marker=MONKEY_MARKERS[monkey],
                    ms=2.4,
                    mew=0.4,
                    color=COLORS[condition],
                )
                ax.plot(simulated.step, simulated["mean"], color=COLORS[condition], lw=0.8)
            ax.set_ylim(-0.025, 1.025)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
            ax.set_xlim(1.7, 15.3)
            ax.set_xticks([2, 5, 10, 15])
            label(ax, monkey)
            ax.set_xlabel("Completed visits")
            if c == 0:
                ax.set_ylabel("Leader switches")
            if r == c == 0:
                legend(ax, condition_handles(), loc="upper right", ncol=2, fontsize=5)
            if r == 0 and c == 1:
                legend(
                    ax,
                    [
                        Line2D([], [], color=INK, marker="o", ls="none", ms=2.5, label="Observed"),
                        Line2D([], [], color=INK, lw=0.8, label="Simulated"),
                    ],
                    loc="upper left",
                    fontsize=5,
                )


PANELS = [("a", average_evidence), ("b", reward_drift), ("c", competition), ("d", drift_rates)]
LAYOUT = [
    (0.06, 0.565, 0.90, 0.40),
    (0.06, 0.38, 0.90, 0.14),
    (0.06, 0.185, 0.90, 0.15),
    (0.06, 0.025, 0.90, 0.12),
]


def archive_previous():
    """The former Figure 5 is now Figure 4 material; retain it as historical output."""
    old_panels = (
        "a_count_distributions",
        "b_count_quantiles",
        "b_distribution_statistics",
        "c_behavioral_effects",
        "d_generated_choice_quality",
    )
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
        for path in [
            *OUT.glob("figure5_evidence_accumulation.*"),
            *OUT.glob("panels/*"),
            OUT / "figure5_caption.md",
            manifest,
        ]:
            destination = old / path.relative_to(OUT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                path.rename(destination)


CAPTION = """# Fig.5 | Eight-path evidence accumulation and commitment

**a.** Condition-average evidence for the eventually chosen path and the mean
of the other seven paths. Columns: Xixi chosen/others, Yaya chosen/others.
Rows: inferred DDM and simulated DDM. Five colors identify No mask and the four contrasts.
X is time from exploration onset in model decision intervals; Y is E/B.
At each time only trials/runs that have not yet stopped contribute. Each
posterior draw or simulation run exits after its own STOP; neither chosen
nor other terminal evidence is carried forward. Real STOP time inside the
terminal interval is integrated over64 posterior draws, yielding per-task
survival weights. Means are sums of evidence numerators divided by sums of
survival weights. No time warping is applied. Lines: means; bands: pointwise task-cluster ±1 SEM,
with three simulation seeds nested in task. These are not trial-spread or full
diffusion-noise bands. Inferred trajectories condition on observed visits,
terminal interval and choice; simulations use the saved freely generated
histories. Censored simulated runs are excluded and reported. Sample sizes
decrease over time; counts and effective task equivalents are saved at every
time point. Cells below20 contributing tasks or20 effective task equivalents
are blank. Curves need not reach B. Their slopes mix within-trial dynamics
and changing survivor composition, not the instantaneous drift alone.

**b.** Relative evidence-growth rate after first visits. For a newly visited
node j, use the actual next-interval drift v_t=s_t-rho*s_(t-1), average over
paths containing j and over paths not containing j, and subtract the latter
from the former. Positive values mean that the containing paths have higher
drift, not necessarily positive absolute drift. X is the displayed reward
1–6. Within every reward/condition, nodes supported at all six levels receive
equal weight, removing differences in node sampling frequency. Lines are
node-standardized means; bands are session-cluster influence t95% intervals
(task clusters for a one-session dataset), with within-node residuals accounting
for reestimated weights. Two columns: Xixi and Yaya. Only observed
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
paths are separated. Dark/light lines: inferred/simulated. Only the fitted DDM with learned belief retention is displayed. Circles/squares: Xixi/Yaya. Error bars are the
existing 1,000-task-cluster bootstrap percentile 95% intervals, with seeds nested
within task. The fitted diffusion scale is one; drift is in model interval units.
No monotonic contrast effect is imposed or selected after inspection.

**Supplement.** Eight-path single-trial examples from the DDM;
and chosen evidence at c=0.0625, grouped by exact observed T nearest the 25th,
50th and 75th percentiles. The same three T values are used for both data sources, but each source is grouped by its own generated or
observed count. Both sources are shown in the supplement. Each group has a fixed
cohort and is shown through T+1.5, holding at B after STOP. Lines are means;
bands are pointwise 10–90% quantiles of trial conditional means, not mean CIs or
the complete diffusion distribution. Simulated quantiles pool completed runs;
Counts in the source table refer to distinct tasks, not three times that many
independent observations; all source/group counts are retained in the CSV.

All panels describe 50,262 legal tasks, including TRAIN, not an additional held-
out test. The DDM always includes its learned belief-retention parameter r;
there is no fixed no-forgetting alternative in the displayed figures. The mean trajectories and global drift summary (a/d) remain outcome-
conditioned retrospective analyses; b/c do not condition their states on final
outcomes. No evidence here is a direct neural measurement. Individual hits
at B are stopping/posterior conditions, not independent validation. Model time is
decision intervals, not seconds. Original model weights and simulations are
unchanged. Sources and counts are in
evidence_population_active_sources.json (panel a) and
evidence_sources.json/evidence_dynamics_sources.json (other panels).

Method inspirations (adaptations to this task, not identical analyses):
[Krajbich & Rangel 2011](https://www.rnl.caltech.edu/publications/pdf/krajbich2011.pdf);
[Bollimunta et al. 2012](https://www.jneurosci.org/content/jneuro/32/37/12684.full.pdf).
"""


def main_figure(data):
    fig = plt.figure(figsize=(183 / 25.4, 215 / 25.4))
    for (letter, function), rect in zip(PANELS, LAYOUT):
        heading(fig, rect, letter, "")
        function(fig, rect, data)
    save(fig, OUT / "figure5_evidence_accumulation")


def archive_stopped_population():
    manifest = json.loads((OUT / "figure_manifest.json").read_text())
    if manifest.get("population_mode") == "active":
        return
    destination = OUT / "supplementary/previous_stopped_population"
    paths = [
        *OUT.glob("figure5_evidence_accumulation.*"),
        *(OUT / "panels").glob("a_average_evidence.*"),
        *(OUT / "supplementary").glob("average_evidence_raw*"),
        OUT / "figure5_caption.md",
        OUT / "figure_manifest.json",
    ]
    for path in paths:
        target = destination / path.relative_to(OUT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    old_data = DATA / "figure5/previous_stopped_population"
    old_data.mkdir(exist_ok=True)
    for path in (DATA / "figure5").glob("evidence_population_raw*"):
        shutil.copy2(path, old_data / path.name)


def population_figures():
    """Update panel a and the full layout; leave panels b-d and other supplements intact."""
    archive_stopped_population()
    set_style()
    data = read_tables()
    main_figure(data)
    fig = plt.figure(figsize=(183 / 25.4, 120 / 25.4))
    rect = (0.06, 0.07, 0.90, 0.86)
    heading(fig, rect, "a", "")
    average_evidence(fig, rect, data)
    save(fig, OUT / "panels/a_average_evidence")
    raw_evidence()
    (OUT / "figure5_caption.md").write_text(CAPTION)
    path = OUT / "figure_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(
        population_mode="active",
        population_sources=str(DATA / "figure5/evidence_population_active_sources.json"),
    )
    manifest["main_sources"][
        "a"
    ] = "Active-trial chosen/other E/B; stopped trials removed, sample size varies with time."
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def run():
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    archive_previous()
    archive_stopped_population()
    data = read_tables()
    main_figure(data)
    for letter, function in PANELS:
        height = {"a": 120, "b": 70, "c": 85, "d": 70}[letter]
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        rect = (0.06, 0.07, 0.90, 0.86)
        heading(fig, rect, letter, "")
        function(fig, rect, data)
        if letter == "b":
            legend(fig.axes[-1], condition_handles(), loc="upper left", fontsize=5)
        if letter == "c":
            legend(fig.axes[2], condition_handles(), loc="upper left", fontsize=5, ncol=2)
        save(fig, OUT / "panels" / f"{letter}_{function.__name__}")
    for name, function, height in (
        ("example_competition", examples, 75),
        ("length_evidence", length_trajectories, 85),
    ):
        fig = plt.figure(figsize=(183 / 25.4, height / 25.4))
        function(fig, (0.06, 0.06, 0.90, 0.90), data, complete=True)
        save(fig, OUT / "supplementary" / name)
    fig = plt.figure(figsize=(183 / 25.4, 75 / 25.4))
    leadership(fig, (0.06, 0.06, 0.90, 0.90), data)
    save(fig, OUT / "supplementary/leader_switches")
    raw_evidence()
    (OUT / "figure5_caption.md").write_text(CAPTION)
    manifest = dict(
        figure="figure5_evidence_accumulation",
        models=list(VARIANTS),
        panels={letter: function.__name__ for letter, function in PANELS},
        population_mode="active",
        population_sources=str(DATA / "figure5/evidence_population_active_sources.json"),
        main_sources=dict(
            a="Active-trial chosen/other E/B; stopped trials removed, sample size varies with time.",
            b="Actual post-visit relative drift, the DDM, observed histories",
            c="Forward-only evidence and subsequent behavior, the DDM/sources",
            d="Retrospective inferred/simulated time-average drift, the DDM",
        ),
        sources=str(DATA / "figure5/evidence_sources.json"),
        forward_sources=str(DATA / "figure5/evidence_dynamics_sources.json"),
        visual_encoding=dict(
            contrast_colors=COLORS,
            monkey_markers=MONKEY_MARKERS,
            length_colors=LENGTH_COLORS,
            legends="inside axes",
        ),
        width_mm=183,
        height_mm=215,
        formats=["png", "pdf", "svg"],
        png_dpi=450,
    )
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-evidence-only", action="store_true", help="Add only the raw-unit Figure5a supplement."
    )
    parser.add_argument(
        "--population-only",
        action="store_true",
        help="Update only the full layout, panel a and its raw-unit supplement.",
    )
    args = parser.parse_args()
    if args.raw_evidence_only:
        raw_evidence()
    elif args.population_only:
        population_figures()
    else:
        run()
