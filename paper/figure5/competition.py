"""Summaries of leader changes at discrete fixation boundaries, not neural switches."""

import joblib
import numpy as np
import pandas as pd

from paper.figure1.analyze import CONDITIONS, GROUPS
from paper.figure5.dynamics import cluster_mean
from paper.figures2_6.common import DATA, VARIANTS


def leader_switches(states):
    part = states.loc[states.step.gt(0)].copy()
    previous = part.groupby(["source", "seed", "trial_uid"])[["leader", "gap"]].shift()
    part["switch"] = part.leader.ne(previous.leader).astype(float)
    part = part.loc[previous.gap.gt(1e-9) & part.gap.gt(1e-9) & ~part.censored]
    output = []
    for (source, step), group in part.loc[part.step.le(15)].groupby(["source", "step"]):
        weights = np.ones(len(group)) if source == "Observed" else np.full(len(group), 1 / 3)
        output.append(dict(source=source, step=int(step), **cluster_mean(group, "switch", weights)))
    return pd.DataFrame(output)


def run():
    tables = []
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            for model in VARIANTS:
                saved = joblib.load(DATA / "figure5/dynamics" / f"{dataset}_{model}.joblib")
                tables.append(
                    leader_switches(saved["states"]).assign(
                        monkey=monkey, condition=condition, dataset=dataset, model=model
                    )
                )
    pd.concat(tables, ignore_index=True).to_csv(DATA / "figure5/evidence_leader_switches.csv", index=False)
