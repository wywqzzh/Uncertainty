"""Path readout and causal attention filtering, with forward sensitivities."""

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


@njit(cache=True)
def _log_softmax(logits):
    maximum = np.max(logits)
    return (logits - maximum) - np.log(np.exp(logits - maximum).sum())


@njit(cache=True)
def attention_readout(features, coefficients, coefficient_indices, dimension):
    logs = _log_softmax(features @ coefficients)
    probabilities = np.exp(logs)
    derivative = np.zeros((8, dimension))
    for column in range(2):
        if dimension:
            mean = np.sum(probabilities * features[:, column])
            derivative[:, coefficient_indices[column]] = probabilities * (features[:, column] - mean)
    return logs, derivative


@njit(cache=True)
def attention_prior(features, coefficients, rho, previous, previous_derivative,
                    first, coefficient_indices, retention_index):
    """Log prior and probability sensitivities; no current fixation is an input."""
    logs, derivative = attention_readout(
        features, coefficients, coefficient_indices, previous_derivative.shape[1])
    if first:
        return logs, derivative
    if rho == 0.0:
        prior = logs.copy()
    elif rho == 1.0:
        prior = previous.copy()
    else:
        prior = np.logaddexp(np.log(rho) + previous, np.log1p(-rho) + logs)
    derivative = rho * previous_derivative + (1.0 - rho) * derivative
    if derivative.shape[1]:
        derivative[:, retention_index] += np.exp(previous) - np.exp(logs)
    return prior, derivative


@njit(cache=True)
def attention_mixture(base_logits, base_derivative, log_weights, weight_derivative,
                      bias, mask, bias_index):
    """Shared node/terminal emission mixture and derivatives of log marginals.

    State weights stay in log space. Probability sensitivities avoid division
    by tiny state weights, including at rho=0/1. Emission-to-mixture ratios
    remain bounded by the shared additive attention bias.
    """
    states, outcomes = mask.shape
    dimension = base_derivative.shape[1]
    emissions = np.empty((states, outcomes))
    emission_derivative = np.empty((states, outcomes, dimension))
    for state in range(states):
        emissions[state] = _log_softmax(base_logits + bias * mask[state])
        probabilities = np.exp(emissions[state]) if dimension else np.empty(0)
        for parameter in range(dimension):
            average = 0.0
            for outcome in range(outcomes):
                feature = base_derivative[outcome, parameter]
                if parameter == bias_index:
                    feature += mask[state, outcome]
                average += probabilities[outcome] * feature
            for outcome in range(outcomes):
                feature = base_derivative[outcome, parameter]
                if parameter == bias_index:
                    feature += mask[state, outcome]
                emission_derivative[state, outcome, parameter] = feature - average
    logs = np.empty(outcomes)
    derivative = np.zeros((outcomes, dimension))
    for outcome in range(outcomes):
        joint = log_weights + emissions[:, outcome]
        maximum = np.max(joint)
        logs[outcome] = maximum + np.log(np.exp(joint - maximum).sum())
        if dimension:
            for state in range(states):
                responsibility = np.exp(joint[state] - logs[outcome])
                ratio = np.exp(emissions[state, outcome] - logs[outcome])
                for parameter in range(dimension):
                    derivative[outcome, parameter] += (
                        ratio * weight_derivative[state, parameter]
                        + responsibility * emission_derivative[state, outcome, parameter])
    return logs, derivative, emissions, emission_derivative


@njit(cache=True)
def filter_path_attention(log_prior, prior_derivative, logs, log_derivative,
                          emissions, emission_derivative, target):
    """Update only after scoring/sampling the actual fixation (zero-based)."""
    posterior = log_prior + emissions[:, target] - logs[target]
    derivative = np.empty_like(prior_derivative)
    if derivative.shape[1]:
        for state in range(8):
            ratio = np.exp(emissions[state, target] - logs[target])
            derivative[state] = (
                ratio * prior_derivative[state]
                + np.exp(posterior[state]) * (emission_derivative[state, target] - log_derivative[target]))
    return posterior, derivative


@njit(cache=True)
def attention_path_mask(paths):
    mask = np.zeros((8, 14))
    for state in range(8):
        for node in paths[state]:
            mask[state, node - 1] = 1.0
    return mask


@njit(cache=True)
def attention_choice(features, coefficients, delta, posterior, derivative,
                     coefficient_indices, bias_index):
    dimension = derivative.shape[1]
    jacobian = np.zeros((8, dimension))
    if dimension:
        for column in range(2):
            jacobian[:, coefficient_indices[column]] = features[:, column]
    logs, gradient, _, _ = attention_mixture(
        features @ coefficients, jacobian, posterior, derivative, delta, np.eye(8), bias_index)
    return logs, gradient


@njit(cache=True)
def choice_nll_from_logs(logs, targets):
    """Trial-major accumulation, identical to the cached attention scorer."""
    loss = 0.0
    for trial in range(targets.size):
        loss -= logs[trial, targets[trial]]
    return loss
