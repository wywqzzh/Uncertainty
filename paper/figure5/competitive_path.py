"""Rank competing paths by Choice score or, for comparison, strict win probability."""

import numpy as np

from uncertainty.task import make_geometry

PATHS = make_geometry(1, layout="bhv").paths
NODES = np.arange(1, 15)


def improvement(belief, current, alternative):
    """Strict win probability. Only nodes after the fork contribute to the difference."""
    different = alternative != current
    incumbent = candidate = np.ones(1)
    for a, b in zip(current[different], alternative[different], strict=True):
        incumbent = np.convolve(incumbent, belief[a - 1])
        candidate = np.convolve(candidate, belief[b - 1])
    return candidate[1:] @ incumbent.cumsum()[:-1]


def probabilities(belief, incumbent):
    """Exclude the incumbent before ranking. The next fixation plays no role here."""
    others = np.flatnonzero(np.arange(len(PATHS)) != incumbent)
    pi = np.full(len(PATHS), np.nan)
    for j in others:
        pi[j] = improvement(belief, PATHS[incumbent], PATHS[j])
    return pi


def top_two(pi, incumbent):
    """Return the two highest-ranked non-reference paths for the supplied scores."""
    others = np.flatnonzero(np.arange(len(PATHS)) != incumbent)
    ordered = others[np.argsort(-pi[others])]
    if np.isclose(pi[ordered[1]], pi[ordered[2]], rtol=1e-10, atol=0):
        raise ValueError("A tie at rank two leaves the competitor set ambiguous")
    return ordered[:2]
