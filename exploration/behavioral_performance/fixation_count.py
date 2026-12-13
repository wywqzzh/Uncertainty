"""Compare fixation counts and reward-guided transitions before and after deduplication."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

from scripts.data.process_dataset import deduplicate_fixations
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from scripts.paper.figure1.analyze import CONDITIONS, GROUPS

from analyze import PATHS, write_tables
from continuation_policy import CHILDREN as NODE_CHILDREN
from plot import HERE, plot_fixation_counts


CHILDREN = (tuple(np.unique(PATHS[:, 0])), *NODE_CHILDREN[1:])


def unvisited_child_events(sequence, rewards):
    """Yield eligible parent, target and higher-reward child, including center departures."""
    seen = set()
    parent = 0
    for target in sequence:
        children = CHILDREN[parent]
        if target in children and seen.isdisjoint(children):
            a, b = children
            a_reward, b_reward = rewards[a - 1], rewards[b - 1]
            higher = None if a_reward == b_reward else a if a_reward > b_reward else b
            yield parent, target, higher
        seen.add(target)
        parent = target


def load_counts():
    trials = []
    child_summary = []
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            dedup_path = DATASET_PATHS[dataset]
            raw_path = dedup_path.with_name(f"{dedup_path.stem.removesuffix('_dedup')}.joblib")
            before, after = (
                select_trials(joblib.load(path), dataset, yaya_reveal_radius=2.4)
                .set_index("trial_uid", verify_integrity=True).sort_index()
                for path in (raw_path, dedup_path)
            )
            pd.testing.assert_index_equal(before.index, after.index)
            pd.testing.assert_series_equal(before.session_id, after.session_id)
            np.testing.assert_array_equal(np.stack(before.node_values), np.stack(after.node_values))
            collapsed = deduplicate_fixations(before).fixation_seq.map(tuple)
            pd.testing.assert_series_equal(collapsed, after.fixation_seq.map(tuple))
            child_looks = higher_looks = ties = first_looks = 0
            for uid, raw, dedup, rewards in zip(
                before.index, before.fixation_seq, after.fixation_seq, before.node_values
            ):
                events = tuple(unvisited_child_events(raw, rewards))
                if events != tuple(unvisited_child_events(dedup, rewards)):
                    raise ValueError(f"Eligible child transitions differ after deduplication: {dataset}, trial {uid}.")
                for parent, target, higher in events:
                    if higher is None:
                        ties += 1
                    else:
                        child_looks += 1
                        higher_looks += target == higher
                        first_looks += parent == 0
            child_summary.append(dict(
                monkey=monkey, condition=condition, dataset=dataset, eligible_events=child_looks,
                higher_reward_looks=higher_looks, tied_events=ties, center_events=first_looks,
                proportion=higher_looks / child_looks if child_looks else np.nan,
            ))
            trials.append(pd.DataFrame({
                "monkey": monkey, "condition": condition, "dataset": dataset,
                "trial_uid": before.index, "session_id": before.session_id.to_numpy(),
                "deduplicated": after.fixation_seq.map(len).to_numpy(),
                "before_deduplication": before.fixation_seq.map(len).to_numpy(),
            }))
    return pd.concat(trials, ignore_index=True), pd.DataFrame(child_summary)


def summarize(trials):
    counts = trials.melt(
        id_vars=["monkey", "condition", "dataset", "trial_uid", "session_id"],
        value_vars=["deduplicated", "before_deduplication"],
        var_name="count_type", value_name="fixations",
    )
    summary = counts.groupby(
        ["monkey", "count_type", "condition", "dataset"], sort=False,
    ).agg(trials=("fixations", "size"), mean=("fixations", "mean"), sd=("fixations", "std"),
          minimum=("fixations", "min"), maximum=("fixations", "max")).reset_index()
    return counts, summary


def pairwise_tests(counts):
    rows = []
    for (monkey, count_type), panel in counts.groupby(["monkey", "count_type"], sort=False):
        groups = {c: panel.loc[panel.condition.eq(c), "fixations"].to_numpy() for c in CONDITIONS}
        tests = []
        for a, b in combinations(CONDITIONS, 2):
            x, y = groups[a], groups[b]
            result = ttest_ind(x, y, equal_var=False)
            tests.append(dict(monkey=monkey, count_type=count_type, condition_a=a, condition_b=b,
                              trials_a=len(x), trials_b=len(y), difference_b_minus_a=y.mean() - x.mean(),
                              statistic_a_minus_b=result.statistic, df=result.df, p_value=result.pvalue))
        tests = pd.DataFrame(tests)
        tests["p_holm"] = multipletests(tests.p_value, method="holm")[1]
        tests["stars"] = np.select(
            [tests.p_holm.lt(.001), tests.p_holm.lt(.01), tests.p_holm.lt(.05)],
            ["***", "**", "*"], default="",
        )
        rows.append(tests)
    return pd.concat(rows, ignore_index=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--seed", type=int, default=1234, help="Scatter subsampling and jitter seed.")
    args = parser.parse_args()
    trials, child_summary = load_counts()
    counts, summary = summarize(trials)
    tests = pairwise_tests(counts)
    write_tables(args.output_dir / "tables", fixation_count_trials=trials,
                 fixation_count_summary=summary, fixation_count_tests=tests,
                 higher_reward_child=child_summary)
    plot_fixation_counts(trials, summary, tests, child_summary, args.output_dir / "figures", seed=args.seed)


if __name__ == "__main__":
    main()
