"""Resolve shared fixations by the next gaze or the path chosen at an immediate stop."""

import numpy as np

from .competitive_path import NODES, PATHS

LABELS = ("Confirmation", "Alternative", "Shared", "Other")
PATH_LABELS = {tuple(path): f"P{i}" for i, path in enumerate(PATHS, 1)}


def node_masks(reference, alternatives):
    """Partition the 14 nodes identically for recorded and random gaze."""
    if len(set(alternatives)) != 2 or reference in alternatives:
        raise ValueError("Expected two distinct non-reference paths")
    current = np.isin(NODES, PATHS[reference])
    other = np.isin(NODES, PATHS[list(alternatives)])
    return np.array([current & ~other, other & ~current, current & other, ~(current | other)])


def random_gaze(reference, alternatives, *, stop_after_next, chose_target):
    """Exact category probabilities given the observed horizon and terminal choice."""
    c, a, shared, _ = node_masks(reference, alternatives).mean(axis=1)
    # A shared draw is resolved by choice at STOP, otherwise by one independent draw.
    if stop_after_next:
        return c + shared * chose_target, a
    return c + shared * c, a + shared * a


def classify(reference, alternatives, gaze, step):
    """Step is the one-based position of the threshold event before deduplication."""
    masks = node_masks(reference, alternatives)
    categories = np.array(LABELS)[masks.argmax(axis=0)]
    first = categories[gaze[step] - 1]
    further = None
    outcome = first
    if first == "Shared":
        further = categories[gaze[step + 1] - 1] if step + 1 < len(gaze) else "Stop"
        if further in ("Confirmation", "Alternative"):
            outcome = further
    return first, further, outcome


def with_choice(further, outcome, target, chosen):
    """Only consult the full path choice if exploration ended on the shared node."""
    if further == "Stop" and chosen == target:
        return "Confirmation"
    return outcome
