"""Rank competing paths by the fitted Choice probabilities at discovery."""

import numpy as np

from uncertainty.task import make_geometry

PATHS = make_geometry(1, layout="bhv").paths
NODES = np.arange(1, 15)


def top_two(pi, incumbent):
    """Return the two highest-ranked non-reference paths for the supplied scores."""
    others = np.flatnonzero(np.arange(len(PATHS)) != incumbent)
    ordered = others[np.argsort(-pi[others])]
    if np.isclose(pi[ordered[1]], pi[ordered[2]], rtol=1e-10, atol=0):
        raise ValueError("A tie at rank two leaves the competitor set ambiguous")
    return ordered[:2]
