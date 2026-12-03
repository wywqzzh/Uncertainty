"""Figure 4B/C: next-child choice from observed fixation history alone."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from analyze import write_tables
from continuation_policy import CHILDREN
from fixation_depth import exploration_groups
from plot import FIGURE_DIR, TABLE_DIR, plot_history
from scripts.paper.style import CONDITION_NAMES


MAX_SHOWN_DIFFERENCE = 4
MIN_EVENTS_PER_POINT = 10


def history_events(trials, fixations):
    rows = []
    ordered = fixations.sort_values(["trial_uid", "step"])
    for uid, visits in ordered.groupby("trial_uid", sort=False).last_node:
        sequence = visits.to_numpy()
        counts = np.zeros(len(CHILDREN), dtype=int)
        for current, target in zip(sequence, sequence[1:]):
            counts[current] += 1
            if target in CHILDREN[current]:
                a, b = CHILDREN[current]  # A is the child with the lower node ID.
                rows.append((uid, target == a, counts[a], counts[b]))
    events = pd.DataFrame(rows, columns=["trial_uid", "look_a", "n_a", "n_b"])
    events["difference"] = events.n_a - events.n_b
    saw_a, saw_b = events.n_a.gt(0), events.n_b.gt(0)
    events["history"] = np.select([saw_a & saw_b, saw_a, saw_b], ["both", "a_only", "b_only"], default="neither")
    events["session_id"] = events.trial_uid.map(trials.set_index("trial_uid").session_id)
    return events


def proportion(part, chosen, weights):
    n_clusters = weights.shape[1]
    counts = np.bincount(part.cluster, minlength=n_clusters)
    hits = np.bincount(part.cluster, weights=chosen, minlength=n_clusters)
    mean = float(chosen.mean()) if len(part) else np.nan
    lower, upper = np.nan, np.nan
    active = np.count_nonzero(counts)
    if active >= 2:
        totals = weights @ counts
        valid = totals > 0
        lower, upper = np.quantile((weights @ hits)[valid] / totals[valid], [.025, .975])
    return dict(proportion=mean, lower=lower, upper=upper, events=len(part), trials=part.trial_uid.nunique(), clusters=active)


def analyze(events, rng, samples):
    unit = "session" if events.session_id.nunique() > 1 else "trial (single stored session)"
    key = events.session_id if unit == "session" else events.trial_uid
    codes, clusters = pd.factorize(key, sort=True)
    events = events.assign(cluster=codes)
    n_clusters = len(clusters)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=samples)
    points = []
    for history, frame in [("all", events), *events.loc[events.history.ne("neither")].groupby("history")]:
        for difference, part in frame.groupby("difference"):
            stats = proportion(part, part.look_a, weights)
            points.append(dict(panel="4B" if history == "all" else "4C", history=history, difference=difference,
                               plotted=abs(difference) <= MAX_SHOWN_DIFFERENCE and stats["events"] >= MIN_EVENTS_PER_POINT
                               and stats["clusters"] >= 2, **stats))

    one = events.loc[events.history.isin(["a_only", "b_only"])]
    both = events.loc[events.history.eq("both")]
    unequal = both.loc[both.difference.ne(0)]
    summary = []
    for comparison, part, want_a in (("unvisited_when_one_seen", one, one.n_a.eq(0)),
                                     ("less_visited_when_both_seen", unequal, unequal.difference.lt(0))):
        summary.append(dict(comparison=comparison, **proportion(part, part.look_a.eq(want_a), weights)))
    counts = dict(total_child_events=len(events), neither_seen=int(events.history.eq("neither").sum()),
                  one_seen=len(one), both_seen=len(both), both_seen_unequal=len(unequal), interval_unit=unit)
    return pd.DataFrame(points).assign(**counts), pd.DataFrame(summary).assign(**counts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    rng = np.random.default_rng(args.seed)
    points, summaries = [], []
    for tags, trials, fixations in exploration_groups():
        events = history_events(trials, fixations)
        cell_points, cell_summary = analyze(events, rng, args.bootstrap_samples)
        points.append(cell_points.assign(**tags))
        summaries.append(cell_summary.assign(**tags))
        print(f"{tags['monkey']} {CONDITION_NAMES[tags['condition']]}: {len(events):,} child looks", flush=True)
    points, summaries = pd.concat(points, ignore_index=True), pd.concat(summaries, ignore_index=True)
    write_tables(TABLE_DIR, keys=("monkey", "condition", "dataset"),
                 child_fixation_points=points, child_fixation_summary=summaries)
    plot_history(points, FIGURE_DIR)


if __name__ == "__main__":
    main()
