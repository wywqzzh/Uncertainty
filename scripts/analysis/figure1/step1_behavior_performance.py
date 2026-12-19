"""Summarise observed choices and exploratory fixations for Figure 1c,d."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.analysis.shared.bootstrap import remaining_conditions
from scripts.paper import CONDITIONS, PAPER_DATA
from scripts.paper import SUBJECTS as MONKEYS
from uncertainty.data.datasets import DATASET_PATHS, SUBJECTS, frozen_split, group_datasets
from uncertainty.task import make_geometry

TABLES = PAPER_DATA / "figure1"
METRICS = ("optimal", "top2", "fixations")
N_BOOT = 10000


def observations(monkey):
    paths = make_geometry(1).paths - 1
    parts = []
    for condition, name in zip(CONDITIONS, group_datasets(SUBJECTS[monkey.lower()]), strict=True):
        split = frozen_split(name)
        ids = split["train"] + split["validation"] + split["test"]
        frame = joblib.load(DATASET_PATHS[name]).set_index("trial_uid").loc[ids]
        values = np.stack(frame.node_values)
        scores = values[:, paths].sum(axis=2)
        chosen = np.take_along_axis(values, np.stack(frame.chosen_path) - 1, axis=1).sum(axis=1)
        best = scores.max(axis=1)
        second = np.partition(scores, -2, axis=1)[:, -2]
        parts.append(
            pd.DataFrame(
                dict(
                    monkey=monkey,
                    condition=condition,
                    session=frame.session_id.astype(str).to_numpy(),
                    optimal=(chosen == best).astype(int),
                    top2=(chosen >= second).astype(int),
                    top2_chance=(scores >= second[:, None]).mean(axis=1),
                    fixations=frame.fixation_seq.map(len).to_numpy(),
                    chance=(scores == best[:, None]).mean(axis=1),
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def summarise(seed=1234):
    """Trial-weighted means and percentile intervals from resampled recording days."""
    rng = np.random.default_rng(seed)
    results, sessions = [], []
    for monkey in MONKEYS:
        data = observations(monkey)
        for conditions in (CONDITIONS[:1], CONDITIONS[1:]):
            if monkey == "Xixi" and conditions[0] == CONDITIONS[1]:
                rng = remaining_conditions("cd", seed)
            block = data.loc[data.condition.isin(conditions)]
            days = sorted(block.session.unique())
            # Use the same resampled days for all masked conditions and outcomes.
            if len(days) > 1:
                draws = rng.integers(len(days), size=(N_BOOT, len(days)))
            for condition in conditions:
                trials = block.loc[block.condition == condition]
                grouped = trials.groupby("session")
                totals = grouped[list(METRICS)].sum().reindex(days)
                totals["n"] = grouped.size()
                if totals.isna().any().any():
                    raise ValueError(f"Unpaired recording days for {monkey} {condition}")
                daily = totals[list(METRICS)].div(totals.n, axis=0)
                sessions.append(
                    daily.assign(monkey=monkey, condition=condition, n=totals.n).reset_index()
                )
                if len(days) > 1:
                    sample = totals.to_numpy()[draws].sum(axis=1)
                    means = sample[:, :-1] / sample[:, -1:]
                    unit = "session"
                else:
                    # Fallback for data without distinct recording days.
                    obs = trials[list(METRICS)].to_numpy()
                    means = np.empty((N_BOOT, len(METRICS)))
                    for i in range(0, N_BOOT, 200):
                        chunk = means[i : i + 200]
                        idx = rng.integers(len(obs), size=(len(chunk), len(obs)))
                        chunk[:] = obs[idx].mean(axis=1)
                    unit = "trial"
                row = dict(
                    monkey=monkey,
                    condition=condition,
                    trials=len(trials),
                    sessions=len(days),
                    unit=unit,
                    chance=trials.chance.mean(),
                    optimal_trials=trials.optimal.sum(),
                    top2_trials=trials.top2.sum(),
                    top2_chance=trials.top2_chance.mean(),
                    fixation_total=trials.fixations.sum(),
                    bootstrap=N_BOOT,
                    seed=seed,
                )
                for i, key in enumerate(METRICS):
                    row[key] = trials[key].mean()
                    row[key + "_low"], row[key + "_high"] = np.quantile(means[:, i], [0.025, 0.975])
                results.append(row)
    return pd.DataFrame(results), pd.concat(sessions, ignore_index=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    summary, sessions = summarise(args.seed)
    args.table_dir.mkdir(exist_ok=True, parents=True)
    summary.to_csv(args.table_dir / "cd_behavior_summary.csv", index=False)
    sessions.to_csv(args.table_dir / "cd_session_means.csv", index=False)


if __name__ == "__main__":
    main()
