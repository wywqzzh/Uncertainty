"""Count local reward comparisons along optimal and chosen paths in the Figure 1 cohort."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from uncertainty.data.datasets import (
    CONTRASTS,
    DATASET_PATHS,
    SUBJECTS,
    frozen_split,
    group_datasets,
)
from uncertainty.paths import ROOT
from uncertainty.task import make_geometry

TABLE_DIR = ROOT / "data/paper/figure1/supp/choice_confusion"


def compare_paths(values, paths):
    """Return one code per trial and path. All node indices here are zero-based."""
    siblings = np.empty(values.shape[1], dtype=int)
    for depth in range(3):
        for prefix in np.unique(paths[:, :depth], axis=0):
            children = np.unique(paths[(paths[:, :depth] == prefix).all(axis=1), depth])
            left, right = children
            siblings[[left, right]] = [right, left]
    local = values[:, paths]
    other = values[:, siblings[paths]]
    letters = np.where(local > other, "c", np.where(local < other, "i", "t"))
    return np.char.add(
        np.char.add(letters[:, :, 0], letters[:, :, 1]), letters[:, :, 2]
    )


def trial_patterns(dataset):
    """Keep all eight path codes and the paired optimal and observed choices."""
    ids = frozen_split(dataset)
    trials = (
        joblib.load(DATASET_PATHS[dataset])
        .set_index("trial_uid")
        .loc[ids["train"] + ids["validation"] + ids["test"]]
    )
    paths = make_geometry(1).paths - 1
    values = np.stack(trials.node_values)
    chosen = np.stack(trials.chosen_path) - 1
    matches = (chosen[:, None, :] == paths).all(axis=2)
    scores = values[:, paths].sum(axis=2)
    optimal = scores == scores.max(axis=1, keepdims=True)
    if not (matches.sum(axis=1) == 1).all() or not (optimal.sum(axis=1) == 1).all():
        raise ValueError(
            f"{dataset} requires a unique optimal path and one valid choice per trial."
        )
    codes = compare_paths(values, paths)
    return codes, codes[optimal], codes[matches]


def count_patterns(dataset):
    codes, optimal, chosen = trial_patterns(dataset)
    return (
        pd.DataFrame(
            {
                "optimal_n": pd.Series(optimal).value_counts(),
                "chosen_n": pd.Series(chosen).value_counts(),
                "available_n": pd.Series(codes.ravel()).value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
        .rename_axis("pattern")
        .reset_index()
    )


def summarise():
    parts = []
    for monkey, group in SUBJECTS.items():
        for condition, dataset in zip(
            ("No mask", *CONTRASTS), group_datasets(group), strict=True
        ):
            parts.append(
                count_patterns(dataset).assign(
                    monkey=monkey.title(), condition=condition
                )
            )
    data = pd.concat(parts, ignore_index=True)
    tables = []
    for keys in (["monkey", "condition"], ["monkey"], []):
        grouped = data.groupby([*keys, "pattern"], sort=False, as_index=False).sum(
            numeric_only=True
        )
        if "monkey" not in keys:
            grouped["monkey"] = "All"
        if "condition" not in keys:
            grouped["condition"] = "All"
        tables.append(grouped)
    out = pd.concat(tables, ignore_index=True)
    out["trials"] = out.groupby(["monkey", "condition"]).chosen_n.transform("sum")
    for source in ("optimal", "chosen"):
        out[source + "_fraction"] = out[source + "_n"] / out.trials
    return out[
        [
            "monkey",
            "condition",
            "pattern",
            "trials",
            "optimal_n",
            "optimal_fraction",
            "chosen_n",
            "chosen_fraction",
            "available_n",
        ]
    ]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TABLE_DIR / "path_patterns.csv")
    args = parser.parse_args()
    table = summarise()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(
        table.loc[table.condition.eq("All") & table.monkey.eq("All")].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
