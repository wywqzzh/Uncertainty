"""Figure 1e. Compare local reward congruence at the first two choices."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.analysis.shared.bootstrap import remaining_conditions
from scripts.paper import CONDITIONS
from scripts.paper import SUBJECTS as MONKEYS
from uncertainty.data.datasets import DATASET_PATHS, SUBJECTS, frozen_split, group_datasets
from uncertainty.task import make_geometry

from .step1_behavior_performance import N_BOOT, TABLES

STEM = "e_branch_levels"

GROUPS = ("Congruent", "Incongruent")


def observations(dataset, layer=1):
    split = frozen_split(dataset)
    trials = (
        joblib.load(DATASET_PATHS[dataset])
        .set_index("trial_uid")
        .loc[split["train"] + split["validation"] + split["test"]]
    )
    paths = make_geometry(1).paths - 1
    values = np.stack(trials.node_values)
    if layer == 2:
        chosen = np.stack(trials.chosen_path) - 1
        return second_branch(values, chosen, paths, trials.session_id.astype(str).to_numpy())
    scores = values[:, paths].sum(axis=2)
    immediate = values[:, np.unique(paths[:, 0])]
    if (immediate[:, 0] == immediate[:, 1]).any() or (
        (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) != 1
    ).any():
        raise ValueError(f"Ambiguous first branch or tied optimal paths in {dataset}")
    best = paths[scores.argmax(axis=1), 0]
    higher = np.unique(paths[:, 0])[immediate.argmax(axis=1)]
    chosen = np.stack(trials.chosen_path)[:, 0] - 1
    return pd.DataFrame(
        dict(
            session=trials.session_id.astype(str).to_numpy(),
            group=np.where(best == higher, *GROUPS),
            correct=chosen == best,
        )
    )


def second_branch(values, chosen, paths, sessions):
    """Evaluate the two remaining branches under the monkey's actual first choice."""
    rewards = np.empty((len(values), 2))
    best = np.empty_like(rewards)
    selected = np.empty(len(values), dtype=int)
    for root in np.unique(paths[:, 0]):
        rows = chosen[:, 0] == root
        subtree = paths[paths[:, 0] == root]
        nodes = np.unique(subtree[:, 1])
        selected[rows] = chosen[rows, 1] == nodes[1]
        for k, node in enumerate(nodes):
            children = subtree[subtree[:, 1] == node, 2]
            rewards[rows, k] = values[rows, node]
            best[rows, k] = values[rows, node] + values[rows][:, children].max(axis=1)
    dr = rewards[:, 1] - rewards[:, 0]
    dv = best[:, 1] - best[:, 0]
    group = np.select(
        [dv == 0, dr == 0, dr * dv > 0],
        ["Value tie", "Immediate tie", GROUPS[0]],
        default=GROUPS[1],
    )
    return pd.DataFrame(dict(session=sessions, group=group, correct=selected == (dv > 0)))


def summarise(seed, layer=1):
    """Use the same sampled days for both groups and all Mask contrasts."""
    rng = np.random.default_rng(seed)
    rows = []
    for monkey in MONKEYS:
        datasets = group_datasets(SUBJECTS[monkey.lower()])
        draws = None
        for condition, dataset in zip(CONDITIONS, datasets, strict=True):
            if monkey == "Xixi" and condition == CONDITIONS[1]:
                rng = remaining_conditions(str(layer), seed)
            obs = observations(dataset, layer)
            days = sorted(obs.session.unique())
            if condition in CONDITIONS[:2]:
                block_days = days
                if len(days) > 1:
                    draws = rng.integers(len(days), size=(N_BOOT, len(days)))
            if days != block_days:
                raise ValueError(f"Unpaired Mask recording days in {dataset}")
            for group in GROUPS if layer == 1 else (*GROUPS, "Immediate tie"):
                subset = obs.loc[obs.group == group]
                n = len(subset)
                correct = int(subset.correct.sum())
                if len(days) == 1:
                    # For a binary outcome the within-group trial bootstrap is binomial.
                    rates = rng.binomial(n, correct / n, N_BOOT) / n
                else:
                    daily = subset.groupby("session").correct.agg(["sum", "size"])
                    totals = daily.reindex(days, fill_value=0).to_numpy()[draws].sum(axis=1)
                    rates = totals[:, 0] / totals[:, 1]
                low, high = np.quantile(rates, [0.025, 0.975])
                rows.append(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        group=group,
                        trials=n,
                        correct=correct,
                        rate=correct / n,
                        low=low,
                        high=high,
                        sessions=len(days),
                        unit="trial" if len(days) == 1 else "session",
                        bootstrap=N_BOOT,
                        seed=seed,
                    )
                )
            if layer == 2:
                rows.append(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        group="Value tie",
                        trials=int((obs.group == "Value tie").sum()),
                        sessions=len(days),
                    )
                )
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    table = pd.concat(
        [summarise(args.seed, layer).assign(layer=layer) for layer in (1, 2)], ignore_index=True
    )
    args.table_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table_dir / f"{STEM}.csv", index=False)


if __name__ == "__main__":
    main()
