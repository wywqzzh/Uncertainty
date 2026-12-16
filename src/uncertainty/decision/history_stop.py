"""Discrete-time stopping hazard determined entirely by the observed gaze prefix."""

import numpy as np
from scipy.special import log_expit

TERMS = ("bias", "t", "K", "L", "M", "LR")


def design(fixations, lengths, geometry):
    """One row per valid decision, including the initial state and the final fixation."""
    n, width = fixations.shape
    visits = np.zeros((n, geometry.node_count + 1), dtype=int)
    x = np.zeros((n, width + 1, len(TERMS)), dtype=float)
    x[:, 0, 0] = 1
    for t in range(1, width + 1):
        i = np.flatnonzero(lengths >= t)
        nodes = fixations[i, t - 1]
        if np.any((nodes < 1) | (nodes > geometry.node_count)):
            raise ValueError("Invalid node in fixation prefix")
        revisit = visits[i, nodes] > 0
        first = nodes <= 2
        visits[i, nodes] += 1
        seen = visits[i] > 0
        complete = seen[:, geometry.paths].all(axis=2).sum(axis=1)
        # M persists across visits to new nodes. LR describes only this fixation.
        features = (complete, first, visits[i].max(axis=1) - 1, first & revisit)
        x[i, t] = np.column_stack((np.ones(len(i)), np.full(len(i), t), *features))
    return x


def log_probabilities(x, coefficients):
    """Return log P(continue), log P(stop). Padding has zero logits and is never scored."""
    z = x @ coefficients
    return np.stack((log_expit(-z), log_expit(z)), axis=-1)
