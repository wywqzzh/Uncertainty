"""Tree relationships between consecutive exploration fixations."""

from argparse import ArgumentParser
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from analyze import PATHS, cluster_index, write_tables
from fixation_depth import exploration_groups
from plot import FIGURE_DIR, TABLE_DIR, plot_transitions


TYPES = ("child", "grandchild", "parent", "grandparent", "sibling", "within_side_switch", "cross_side_switch")
SAME_SIDE_TYPES = {(0, 1): "child", (0, 2): "grandchild", (1, 0): "parent", (2, 0): "grandparent", (1, 1): "sibling"}


def transition_geometry(paths):
    prefixes = {node: tuple(path[:i+1]) for path in paths for i, node in enumerate(path)}
    size = max(prefixes) + 1
    category = np.full((size, size), -1, dtype=int)
    up = np.zeros_like(category)
    down = np.zeros_like(category)
    for first, second in permutations(prefixes, 2):
        a, b = prefixes[first], prefixes[second]
        # Paths on the same side cannot rejoin after they diverge.
        common = sum(i == j for i, j in zip(a, b))
        steps = len(a) - common, len(b) - common
        up[first, second], down[first, second] = steps
        name = "cross_side_switch" if common == 0 else SAME_SIDE_TYPES.get(steps, "within_side_switch")
        category[first, second] = TYPES.index(name)
    return category, up, down


CATEGORY, UP, DOWN = transition_geometry(PATHS)
TARGET_COUNTS = np.stack([(CATEGORY == j).sum(axis=1) for j in range(len(TYPES))], axis=1)
N_TARGETS = len(np.unique(PATHS)) - 1


def transition_events(fixations):
    ordered = fixations.sort_values(["trial_uid", "step"])
    previous = ordered.groupby("trial_uid", sort=False).last_node.shift()
    new_target = ~ordered.duplicated(["trial_uid", "last_node"])
    mask = previous.notna()
    first, second = previous.loc[mask].to_numpy(int), ordered.loc[mask, "last_node"].to_numpy(int)
    category = CATEGORY[first, second]
    if (category < 0).any():
        raise ValueError("Deduplicated exploration sequences must move between distinct nodes.")
    return pd.DataFrame(dict(
        trial_uid=ordered.loc[mask, "trial_uid"].to_numpy(), target_step=ordered.loc[mask, "step"].to_numpy(),
        source_node=first, target_node=second, category=category, up_steps=UP[first, second],
        down_steps=DOWN[first, second], first_visit=new_target.loc[mask].to_numpy(),
    ))


def summarize(trials, events, samples, rng):
    codes, n_clusters, unit = cluster_index(trials.session_id)
    event_groups = pd.Series(codes, index=trials.trial_uid).loc[events.trial_uid].to_numpy()
    actual = np.zeros((n_clusters, len(TYPES)), dtype=np.int64)
    opportunities = np.zeros_like(actual)
    np.add.at(actual, (event_groups, events.category.to_numpy()), 1)
    np.add.at(opportunities, event_groups, TARGET_COUNTS[events.source_node.to_numpy()])
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=samples)
    draws_actual, draws_opportunities = weights @ actual, weights @ opportunities
    totals = draws_actual.sum(axis=1, keepdims=True)
    draws_observed = draws_actual / totals
    draws_uniform = draws_opportunities / (totals * N_TARGETS)
    lower, upper = np.quantile(draws_observed, [.025, .975], axis=0)
    diff_lower, diff_upper = np.quantile(draws_observed - draws_uniform, [.025, .975], axis=0)
    counts = actual.sum(axis=0)
    observed = counts / len(events)
    uniform = opportunities.sum(axis=0) / (len(events) * N_TARGETS)
    difference = observed - uniform
    # Test the transition-weighted mean residual against zero with cluster-robust SEs.
    cluster_sizes = actual.sum(axis=1)
    active = cluster_sizes > 0
    n_active = int(active.sum())
    residual = actual[active] - opportunities[active] / N_TARGETS
    scores = residual - cluster_sizes[active, None] * difference
    se = np.sqrt(n_active / (n_active - 1) * (scores**2).sum(axis=0)) / len(events)
    p_value = 2 * t.sf(np.abs(difference / se), df=n_active - 1)
    novel = np.bincount(events.loc[events.first_visit, "category"], minlength=len(TYPES))
    return pd.DataFrame(dict(
        transition_type=TYPES, trials=len(trials), trials_with_transitions=events.trial_uid.nunique(),
        sessions=trials.session_id.nunique(), interval_unit=unit, transitions_total=len(events),
        transitions=counts, observed=observed, lower=lower, upper=upper, uniform=uniform,
        above_uniform=difference, above_uniform_lower=diff_lower, above_uniform_upper=diff_upper,
        difference_se=se, inference_clusters=n_active, p_value=p_value,
        first_visit_transitions=novel,
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    rng = np.random.default_rng(args.seed)
    rows, details = [], []
    for tags, trials, fixations in exploration_groups():
        events = transition_events(fixations)
        np.testing.assert_equal(len(events), (trials.length - 1).clip(lower=0).sum())
        rows.append(summarize(trials, events, args.bootstrap_samples, rng).assign(**tags))
        detail = events.groupby(["category", "up_steps", "down_steps", "first_visit"], sort=True).size().rename("transitions").reset_index()
        detail["transition_type"] = detail.pop("category").map(dict(enumerate(TYPES)))
        details.append(detail.assign(**tags))
    table = pd.concat(rows, ignore_index=True)
    table["p_holm"] = multipletests(table.p_value, method="holm")[1]
    table["significance_direction"] = np.where(
        table.p_holm < .05, np.where(table.above_uniform > 0, "above", "below"), "none")
    write_tables(TABLE_DIR, keys=("monkey", "condition", "dataset", "transition_type"),
                 fixation_transitions=table, fixation_transition_detail=pd.concat(details, ignore_index=True))
    plot_transitions(table, FIGURE_DIR)


if __name__ == "__main__":
    main()
