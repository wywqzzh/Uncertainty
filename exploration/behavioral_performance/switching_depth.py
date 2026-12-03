"""Depth distribution of actual non-child targets, by direct fixation history."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from analyze import write_tables
from child_fixation_history import proportion
from fixation_depth import DEPTHS, NODE_DEPTH, exploration_groups
from fixation_transitions import TYPES, transition_events
from plot import FIGURE_DIR, TABLE_DIR, plot_depth_shares


def summarize(trials, fixations, rng, samples):
    events = transition_events(fixations)
    switches = events.loc[events.category.ne(TYPES.index("child"))].copy()
    switches["depth"] = switches.target_node.map(NODE_DEPTH)
    switches["session_id"] = switches.trial_uid.map(trials.set_index("trial_uid").session_id)
    unit = "session" if switches.session_id.nunique() > 1 else "trial (single stored session)"
    key = switches.session_id if unit == "session" else switches.trial_uid
    codes, clusters = pd.factorize(key, sort=True)
    switches["cluster"] = codes
    n_clusters = len(clusters)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=samples)
    rows = []
    for first_visit, group in ((True, "first_visit"), (False, "revisit")):
        part = switches.loc[switches.first_visit.eq(first_visit)]
        for depth in DEPTHS:
            at_depth = part.depth.eq(depth)
            rows.append(dict(history=group, depth=depth, target_count=int(at_depth.sum()),
                             **proportion(part, at_depth, weights)))
    return pd.DataFrame(rows).assign(switches_total=len(switches), interval_unit=unit)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    rng = np.random.default_rng(args.seed)
    rows = [summarize(trials, fixations, rng, args.bootstrap_samples).assign(**tags)
            for tags, trials, fixations in exploration_groups()]
    table = pd.concat(rows, ignore_index=True)
    write_tables(TABLE_DIR, keys=("monkey", "condition", "dataset", "history", "depth"),
                 switching_target_depth=table)
    plot_depth_shares(table, FIGURE_DIR)


if __name__ == "__main__":
    main()
