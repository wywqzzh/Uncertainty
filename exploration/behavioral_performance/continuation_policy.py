"""Conditional choice between the two direct children of the last fixation."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from analyze import GROUPS, load_choices, write_tables
from fixation_transitions import CATEGORY, TYPES
from plot import TABLE_DIR
from scripts.paper.style import CONDITION_NAMES


CONDITIONS = ("reference", "c0.125", "c0.0625")
MEAN_REWARD = 3.5
CHILDREN = tuple(tuple(np.flatnonzero(row == TYPES.index("child"))) for row in CATEGORY)
BIN_EDGES = np.linspace(-10., 10., 8)


def child_events(trials, all_known):
    rows = []
    for trial in trials.itertuples(index=False):
        rewards = np.r_[0., np.asarray(trial.node_values, dtype=float) - MEAN_REWARD]
        known = rewards.copy() if all_known else np.zeros_like(rewards)
        seen = np.zeros(len(rewards), dtype=bool)
        for current, target in zip(trial.fixation_seq, trial.fixation_seq[1:]):
            seen[current] = True
            known[current] = rewards[current]
            if target not in CHILDREN[current]:
                continue
            a, b = CHILDREN[current]
            reward_delta = known[a] - known[b]
            future_a = max((known[node] for node in CHILDREN[a]), default=0.)
            future_b = max((known[node] for node in CHILDREN[b]), default=0.)
            rows.append((trial.trial_uid, trial.session_id, current, int(target == a),
                         reward_delta, future_a - future_b, int(seen[a]) - int(seen[b])))
    events = pd.DataFrame(rows, columns=["trial_uid", "session_id", "source_node", "look_a",
                                        "reward_delta", "future_delta", "seen_delta"])
    events["value_delta"] = events.reward_delta + events.future_delta
    return events


def summarize(events, clusters, rng, n_draws):
    n_clusters = int(clusters.max()) + 1
    n_bins = len(BIN_EDGES) - 1
    bins = np.searchsorted(BIN_EDGES, events.value_delta, side="right") - 1
    bins = np.clip(bins, 0, n_bins - 1)
    counts = np.zeros((n_clusters, n_bins), dtype=int)
    selected = np.zeros_like(counts)
    np.add.at(counts, (clusters, bins), 1)
    np.add.at(selected, (clusters, bins), events.look_a.to_numpy())
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_draws)
    denominators = weights @ counts
    draws = np.divide(weights @ selected, denominators, out=np.full(denominators.shape, np.nan), where=denominators > 0)
    rows = []
    for j, n in enumerate(counts.sum(axis=0)):
        part = events.loc[bins == j]
        n_groups = np.count_nonzero(counts[:, j])
        lower, upper = np.nanquantile(draws[:, j], [.025, .975]) if n_groups > 1 else (np.nan, np.nan)
        rows.append(dict(bin_low=BIN_EDGES[j], bin_high=BIN_EDGES[j + 1],
                         mean_value_delta=part.value_delta.mean(), probability_a=part.look_a.mean(),
                         lower=lower, upper=upper, events=int(n), trials=part.trial_uid.nunique(),
                         clusters=n_groups, plotted=bool(n >= 10 and n_groups > 1)))
    return pd.DataFrame(rows)


def reward_regression(events, clusters, adjust_seen=False):
    features = ["reward_delta", "future_delta"]
    if adjust_seen:
        features.append("seen_delta")
    node = pd.get_dummies(events.source_node, prefix="node", drop_first=True, dtype=float)
    design = sm.add_constant(pd.concat([events[features], node], axis=1), has_constant="add")
    fit = sm.GLM(events.look_a, design, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": clusters}, use_t=True)
    if not fit.converged:
        raise RuntimeError("Child-value regression did not converge.")
    ci = fit.conf_int()
    return pd.DataFrame([
        dict(term=feature, coefficient=fit.params[feature], se=fit.bse[feature],
             lower=ci.loc[feature].iloc[0], upper=ci.loc[feature].iloc[1], p_value=fit.pvalues[feature],
             nonzero_events=int(events[feature].ne(0).sum()),
             nonzero_trials=events.loc[events[feature].ne(0), "trial_uid"].nunique())
        for feature in features
    ])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--all-node-rewards", action="store_true",
                        help="Use centered true rewards for every node in all conditions.")
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    rng = np.random.default_rng(args.seed)
    points, regression = [], []
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            no_mask = condition == "reference"
            all_known = no_mask or args.all_node_rewards
            dataset = reference if no_mask else f"{prefix}-{condition}_dedup"
            trials = pd.concat(load_choices(dataset), ignore_index=True)
            events = child_events(trials, all_known=all_known)
            unit = "session" if events.session_id.nunique() > 1 else "trial (single stored session)"
            clusters = pd.factorize(events.session_id if unit == "session" else events.trial_uid, sort=True)[0]
            tags = dict(monkey=monkey, condition=condition, dataset=dataset,
                        reward_rule="all_nodes" if all_known else "directly_fixated", interval_unit=unit)
            points.append(summarize(events, clusters, rng, args.bootstrap_samples).assign(**tags))
            sizes = dict(events=len(events), trials=events.trial_uid.nunique(),
                         nonzero_value_events=int(events.value_delta.ne(0).sum()))
            regression.append(reward_regression(events, clusters).assign(**tags, **sizes, model="reward"))
            if not no_mask:
                regression.append(reward_regression(events, clusters, adjust_seen=True).assign(**tags, **sizes, model="reward_seen"))
            print(f"{monkey} {CONDITION_NAMES[condition]}: {len(events):,} child looks, "
                  f"{sizes['nonzero_value_events']:,} with different values", flush=True)
    points, regression = pd.concat(points, ignore_index=True), pd.concat(regression, ignore_index=True)
    regression["p_holm"] = regression.groupby("model").p_value.transform(lambda p: multipletests(p, method="holm")[1])
    suffix = "_all_nodes" if args.all_node_rewards else ""
    tables = {f"child_value_points{suffix}": points, f"child_value_regression{suffix}": regression}
    write_tables(TABLE_DIR, keys=("monkey", "condition", "dataset"), **tables)


if __name__ == "__main__":
    main()
