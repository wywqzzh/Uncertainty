"""Figure 6-style association between exploration fixations and path membership."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from analyze import CONDITIONS, GROUPS, cluster_index, load_choices, write_tables
from child_fixation_history import MIN_EVENTS_PER_POINT, proportion
from fixation_depth import NODE_DEPTH
from plot import FIGURE_DIR, TABLE_DIR, plot_fixation_choice
from scripts.paper.style import CONDITION_NAMES


MAX_PLOTTED_COUNT = 3


def node_records(trials):
    nodes = np.arange(1, len(NODE_DEPTH) + 1)
    rewards = np.stack(trials.node_values.to_numpy())
    paths = np.stack(trials.chosen_path.to_numpy())
    chosen = (paths[:, :, None] == nodes).any(axis=1)
    counts = np.stack([np.bincount(np.asarray(sequence, dtype=int), minlength=len(nodes) + 1)[1:]
                       for sequence in trials.fixation_seq])
    codes, n_clusters, unit = cluster_index(trials.session_id)
    return pd.DataFrame(dict(
        trial_uid=np.repeat(trials.trial_uid.to_numpy(), len(nodes)),
        cluster=np.repeat(codes, len(nodes)),
        depth=np.tile([NODE_DEPTH[j] for j in nodes], len(trials)),
        reward=rewards.ravel(), fixation_count=counts.ravel(), chosen=chosen.ravel(),
    )), n_clusters, unit


def summarize(trials, rng, samples):
    records, n_clusters, unit = node_records(trials)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=samples).astype(float)
    rows = []
    for depth, frame in [(0, records), *records.groupby("depth")]:
        for (reward, count), part in frame.groupby(["reward", "fixation_count"]):
            stats = proportion(part, part.chosen, weights)
            plotted = (count <= MAX_PLOTTED_COUNT and stats["events"] >= MIN_EVENTS_PER_POINT
                       and stats["clusters"] >= 2)
            rows.append(dict(depth=depth, reward=reward, fixation_count=count, chosen_nodes=int(part.chosen.sum()),
                             plotted=plotted, **stats))
    return pd.DataFrame(rows).assign(dataset_trials=len(trials), interval_unit=unit)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    rng = np.random.default_rng(args.seed)
    rows = []
    for monkey, (_, prefix, reference) in GROUPS.items():
        for condition in CONDITIONS:
            dataset = reference if condition == "reference" else f"{prefix}-{condition}_dedup"
            trials = pd.concat(load_choices(dataset), ignore_index=True)
            rows.append(summarize(trials, rng, args.bootstrap_samples).assign(
                monkey=monkey, condition=condition, dataset=dataset))
            print(f"{monkey} {CONDITION_NAMES[condition]}: {len(trials):,} trials", flush=True)
    table = pd.concat(rows, ignore_index=True)
    write_tables(TABLE_DIR, keys=("monkey", "condition", "dataset", "depth", "reward", "fixation_count"),
                 fixations_and_choice=table)
    for depth in sorted(table.depth.unique()):
        plot_fixation_choice(table, FIGURE_DIR, depth)


if __name__ == "__main__":
    main()
