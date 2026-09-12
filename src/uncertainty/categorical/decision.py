"""Terminal path readout from the same belief used for exploration."""

import numpy as np
from numba import njit
from scipy.special import logsumexp


@njit(cache=True)
def path_features(means, uncertainties, paths):
    """Return (8, 2) summed node means and mean normalized node entropy.

    Paths use external node IDs, 1..14, in TaskGeometry order. These
    features do not depend on the exploration policy's normalization.
    """
    if means.shape != (14,) or uncertainties.shape != (14,) or paths.shape != (8, 3):
        raise ValueError("expected 14 node statistics and eight three-node paths.")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(uncertainties)):
        raise ValueError("node statistics must be finite.")
    features = np.zeros((8, 2), dtype=np.float64)
    for path in range(8):
        for index in range(3):
            node = paths[path, index]
            if node < 1 or node > 14 or int(node) != node:
                raise ValueError("paths must use integer node IDs 1..14.")
            features[path, 0] += means[int(node) - 1]
            features[path, 1] += uncertainties[int(node) - 1] / 3.0
    return features


def choice_log_probabilities(features, coefficients):
    """Stable log probabilities for (..., 8, 2) terminal path features."""
    features = np.asarray(features, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if features.ndim < 2 or features.shape[-2:] != (8, 2):
        raise ValueError("terminal features must have shape (..., 8, 2).")
    if coefficients.shape != (2,):
        raise ValueError("choice coefficients must have shape (2,).")
    if not np.all(np.isfinite(features)) or not np.all(np.isfinite(coefficients)):
        raise ValueError("terminal features and choice coefficients must be finite.")
    logits = features @ coefficients
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def _choice_statistics(features, targets, coefficients):
    features = np.asarray(features, dtype=np.float64)
    log_probabilities = choice_log_probabilities(features, coefficients)
    targets = np.asarray(targets)
    if (log_probabilities.ndim != 2 or targets.shape != (log_probabilities.shape[0],)
            or not np.issubdtype(targets.dtype, np.integer)
            or np.any(targets < 0) or np.any(targets >= 8)):
        raise ValueError("choice targets must be integer indices 0..7, one per trial.")
    rows = np.arange(targets.size)
    nll = -float(log_probabilities[rows, targets].sum())
    probabilities = np.exp(log_probabilities)
    residual = probabilities.copy()
    residual[rows, targets] -= 1.0
    gradient = np.sum(residual[..., None] * features, axis=(0, 1))
    return nll, probabilities, gradient, log_probabilities


def choice_score_gradient(features, targets, coefficients):
    """Summed terminal NLL and its two coefficient derivatives for frozen readout fits."""
    nll, _, gradient, _ = _choice_statistics(features, targets, coefficients)
    return nll, gradient
