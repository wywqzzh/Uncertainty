"""Mean exploration fixations per node at each tree depth."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from analyze import GROUPS, PATHS, ROOT, cluster_index, write_tables
from plot import TABLE_DIR


DEPTHS = np.arange(1, PATHS.shape[1] + 1)
NODES_BY_DEPTH = [np.unique(nodes) for nodes in PATHS.T]
NODE_COUNTS = np.array([len(nodes) for nodes in NODES_BY_DEPTH])
NODE_DEPTH = {node: depth for depth, nodes in zip(DEPTHS, NODES_BY_DEPTH) for node in nodes}


def read_fixations(trials, states_path):
    states = pd.read_csv(states_path, usecols=["source", "trial_uid", "step", "last_node"])
    states = states.loc[states.source.eq("real")]
    if set(states.trial_uid) != set(trials.trial_uid) or states.duplicated(["trial_uid", "step"]).any():
        raise ValueError(f"Real states do not match Figure 1 trials in {states_path}.")
    fixations = states.loc[states.step.gt(0), ["trial_uid", "step", "last_node"]]
    if not fixations.last_node.isin(NODE_DEPTH).all():
        raise ValueError(f"Invalid fixation node in {states_path}.")
    steps = fixations.groupby("trial_uid").step.agg(["size", "max"])
    steps = steps.reindex(trials.trial_uid, fill_value=0)
    np.testing.assert_array_equal(steps.to_numpy(), np.repeat(trials.length.to_numpy()[:, None], 2, axis=1))
    return fixations


def exploration_groups():
    trials = pd.read_csv(ROOT / "data/paper/figure1/trials.csv", usecols=[
        "trial_uid", "session_id", "length", "monkey", "condition", "dataset"], dtype={"session_id": str})
    for (monkey, condition, dataset), part in trials.groupby(["monkey", "condition", "dataset"], sort=False):
        group = GROUPS[monkey][0]
        states = ROOT / "exploration/bayesian_dynamic_decision_race_joint" / group / "forgetting/data" / dataset / "observable/states.csv"
        yield dict(monkey=monkey, condition=condition, dataset=dataset), part, read_fixations(part, states)


def fixation_counts(trials, fixations):
    depth = fixations.last_node.map(NODE_DEPTH)
    counts = pd.crosstab(fixations.trial_uid, depth).reindex(index=trials.trial_uid, columns=DEPTHS, fill_value=0)
    return counts.to_numpy()


def summarize(trials, counts, samples, rng):
    codes, n_clusters, unit = cluster_index(trials.session_id)
    totals = np.zeros((n_clusters, len(DEPTHS) + 1), dtype=np.int64)
    np.add.at(totals, codes, np.column_stack([counts, np.ones(len(trials), dtype=np.int64)]))
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=samples)
    draws = weights @ totals
    depth_draws = draws[:, :-1] / (draws[:, -1:] * NODE_COUNTS)
    uniform_draws = draws[:, :-1].sum(axis=1) / (draws[:, -1] * NODE_COUNTS.sum())
    lower, upper = np.quantile(depth_draws, [.025, .975], axis=0)
    diff_lower, diff_upper = np.quantile(depth_draws - uniform_draws[:, None], [.025, .975], axis=0)
    by_depth = counts.sum(axis=0)
    per_node = by_depth / (len(trials) * NODE_COUNTS)
    uniform = by_depth.sum() / (len(trials) * NODE_COUNTS.sum())
    return pd.DataFrame(dict(
        depth=DEPTHS, nodes=NODE_COUNTS, trials=len(trials), sessions=trials.session_id.nunique(),
        interval_unit=unit, zero_fixation_trials=int(trials.length.eq(0).sum()), fixations=by_depth,
        fixations_per_node=per_node, lower=lower, upper=upper, uniform_per_node=uniform,
        above_uniform=per_node - uniform, above_uniform_lower=diff_lower, above_uniform_upper=diff_upper,
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    rng = np.random.default_rng(args.seed)
    rows = []
    for tags, part, fixations in exploration_groups():
        counts = fixation_counts(part, fixations)
        rows.append(summarize(part, counts, args.bootstrap_samples, rng).assign(**tags))
    table = pd.concat(rows, ignore_index=True)
    write_tables(TABLE_DIR, keys=("monkey", "condition", "dataset"), fixation_depth=table)


if __name__ == "__main__":
    main()
