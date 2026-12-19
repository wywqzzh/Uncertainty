"""Top-k event counts and paired bootstrap intervals for the prediction panels."""

import numpy as np

from uncertainty.models.tree_search import build_choices
from uncertainty.training.tree import sequences


def event_counts(trials, cache, *, policy="belief_search"):
    """Rank the observed next node among 13 legal targets and the actual choice among 8 paths."""
    np.testing.assert_array_equal(trials.trial_ids, cache["trial_ids"])
    np.testing.assert_array_equal(trials.lengths, cache["lengths"])
    n = trials.trial_count
    events = build_choices(sequences(trials))
    rows = cache["fixation_log_probabilities"][events.trial, events.step - 1]
    main = np.take_along_axis(rows, events.targets - 1, axis=1)
    transitions = np.maximum(trials.lengths - 1, 0)
    counts = {}
    ranked = np.argsort(-main, axis=1, kind="stable")
    for k in (1, 2):
        hit = (ranked[:, :k] == events.choice[:, None]).any(1)
        counts[f"{policy}_transition_top{k}"] = (
            np.bincount(events.trial[hit], minlength=n),
            transitions,
        )

    ones = np.ones(n, dtype=int)
    ranked = np.argsort(-cache["choice_log_probabilities"], axis=1, kind="stable")
    for k in (1, 2):
        hit = (ranked[:, :k] == cache["choice"][:, None]).any(1)
        counts[f"{policy}_choice_top{k}"] = hit, ones
    return counts


def intervals(hits, totals, sessions, seed=1234, repeats=10_000):
    """Resample days in pairs across metrics, or trials for the single-day Xixi reference."""
    labels, ids = np.unique(sessions, return_inverse=True)
    unit = "session"
    if len(labels) == 1:
        unit = "trial"
        ids = np.arange(len(hits))
    weights = np.zeros((ids.max() + 1, 2, hits.shape[1]), dtype=np.int64)
    np.add.at(weights, ids, np.stack([hits, totals], axis=1))
    rng = np.random.default_rng(seed)
    rates = np.empty((repeats, hits.shape[1]))
    for start in range(0, repeats, 250):
        batch = rates[start : start + 250]
        draw = rng.integers(len(weights), size=(len(batch), len(weights)))
        sums = weights[draw].sum(1)
        batch[:] = sums[:, 0] / sums[:, 1]
    return unit, np.quantile(rates, (0.025, 0.975), axis=0)
