#!/usr/bin/env python
"""Figure5c supplement: six shared equal-width bins in actual evidence units."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figure1.plot import set_style
from paper.figure5.dynamics import cluster_mean
from paper.figure5.plot import OUT as FIGURES
from paper.figure5.plot import competition
from paper.figures2_6.common import DATA, SEEDS, VARIANTS
from paper.figures2_6.plot_common import save
from paper.style import condition_handles, legend

OUT = DATA / "figure5"
BIN_EDGES = {"stopping": np.linspace(-1.0, 1.0, 7), "choice": np.linspace(0.0, 1.5, 7)}


def summarize(states):
    """Keep original state eligibility and inference; replace quantile edges only."""
    states = states.copy()
    states["censored_run"] = states.groupby(["source", "seed", "trial_uid"]).censored.transform("any")
    usable = states.loc[states.step.gt(0) & states.gap.gt(1e-9) & ~states.censored]
    curves, support = [], []
    for metric, feature, outcome in (("stopping", "maximum", "stop"), ("choice", "gap", "leader_chosen")):
        part = usable if metric == "stopping" else usable.loc[~usable.censored_run]
        edges = BIN_EDGES[metric]
        part = part.assign(bin=pd.cut(part[feature], edges, labels=False, include_lowest=True))
        for source, group in part.groupby("source"):
            missing = group.bin.isna()
            support.append(
                dict(
                    metric=metric,
                    source=source,
                    events=len(group),
                    tasks=group.trial_uid.nunique(),
                    outside_events=int(missing.sum()),
                    outside_tasks=group.loc[missing, "trial_uid"].nunique(),
                )
            )
            for k, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                cell = group.loc[group.bin.eq(k)]
                if cell.empty:
                    estimate = dict(
                        mean=np.nan, lower=np.nan, upper=np.nan, se=np.nan, n=0, events=0, clusters=0
                    )
                else:
                    weights = None if source == "Observed" else np.full(len(cell), 1 / len(SEEDS))
                    estimate = cluster_mean(cell, outcome, weights)
                curves.append(
                    dict(
                        metric=metric,
                        source=source,
                        bin=k,
                        left=left,
                        right=right,
                        x=(left + right) / 2,
                        x_mean=cell[feature].mean(),
                        **estimate,
                    )
                )
    return pd.DataFrame(curves), pd.DataFrame(support)


CAPTION = """# Supplement | Forward competition with shared equal-width evidence bins

Four panels retain Figure5c: columns are Xixi STOP/choice and Yaya
STOP/choice, using only the DDM with learned belief retention. Five colors identify No mask
and four contrasts. Observed circles/squares with whiskers and simulated
lines/bands use the same cached forward-filtered interval-start states.

Every monkey, condition, model and source uses six identical equal-width
intervals within each metric. STOP: [-1,1], width1/3, on max_p E_hat[p]/B.
Choice: [0,1.5], width0.25, on (largest-second-largest E_hat)/B. These are
evidence values, not quantile ranks. X is the interval midpoint; the source
table also retains the mean feature value, boundaries, tasks and events.
Intervals are right-closed, with the lowest endpoint included. Empty or
fewer-than20-task cells are blank, and lines never bridge missing bins.
There are no open-ended catch-all bins or clipped input values. Counts of
out-of-range states are saved separately, and such states are not plotted.

Eligibility matches Figure5c: step>0, gap>1e-9, no censored terminal state;
choice excludes all prefixes of censored runs. STOP outcome is termination
in the subsequent interval; choice outcome is eventual choice of the current
leader. Neither terminal label conditions the forward evidence. Rates are
state-weighted, with session/task-cluster influence t95% intervals; seeds
remain nested in task. Displayed intervals intersect[0,1]. At least20 unique
tasks per cell. State composition across bins is not matched; this is a
descriptive association including TRAIN, not a held-out or causal test.

Original quantile Figure5c, model parameters, simulations and caches are
unchanged. Source: evidence_competition_equal_width.csv and its support CSV;
input hashes and fixed edges are in evidence_competition_equal_width_sources.json.
"""


def run():
    pieces, supports, sources = [], [], {}
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            for model in VARIANTS:
                path = OUT / "dynamics" / f"{dataset}_{model}.joblib"
                sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                saved = joblib.load(path)
                curves, support = summarize(saved["states"])
                meta = dict(monkey=monkey, condition=condition, dataset=dataset, model=model)
                pieces.append(curves.assign(**meta))
                supports.append(support.assign(**meta))
    curves, support = pd.concat(pieces, ignore_index=True), pd.concat(supports, ignore_index=True)
    curves.to_csv(OUT / "evidence_competition_equal_width.csv", index=False)
    support.to_csv(OUT / "evidence_competition_equal_width_support.csv", index=False)
    for path, digest in sources.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    manifest = dict(
        bins={key: edges.tolist() for key, edges in BIN_EDGES.items()},
        x="Interval midpoint; within-bin feature mean also saved as x_mean.",
        eligibility="Identical to original Figure5c; no clipping or open-ended bins.",
        uncertainty="Original session/task-cluster influence t95% CI; minimum20 tasks.",
        scope="All legal tasks, includes TRAIN; descriptive analysis, no refitting or new simulations.",
        outside_events=int(support.outside_events.sum()),
        sources=sources,
        sources_verified_unchanged=True,
    )
    (OUT / "evidence_competition_equal_width_sources.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    plot(curves)
    print(
        f"{len(curves)} cells; {(curves.n >= 20).sum()} supported; {support.outside_events.sum()} out-of-range states."
    )


def plot(curves):
    """Redraw existing estimates without changing bins or inference."""
    set_style()
    fig = plt.figure(figsize=(183 / 25.4, 85 / 25.4))
    axes = competition(fig, (0.06, 0.12, 0.90, 0.80), {"competition": curves}, bin_edges=BIN_EDGES)
    legend(axes[0, 2], condition_handles(), loc="upper left", fontsize=5, ncol=2)
    save(fig, FIGURES / "supplementary/competition_equal_width")
    (FIGURES / "supplementary/competition_equal_width_caption.md").write_text(CAPTION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot-only", action="store_true", help="Redraw the saved equal-width estimates only."
    )
    args = parser.parse_args()
    if args.plot_only:
        plot(pd.read_csv(OUT / "evidence_competition_equal_width.csv"))
    else:
        run()
