"""Conditional logit for a tree search policy based on observed visits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from scipy.stats import f as f_distribution
from scipy.stats import t as t_distribution

from uncertainty.task import make_geometry

HISTORY_TERMS = ("unvisited", "frontier", "recency", "coverage_switch")
GEOMETRY = make_geometry(1.0)
NODES = np.arange(1, GEOMETRY.node_count + 1)
TARGETS = np.array([NODES[NODES != node] for node in NODES])
N_ALTERNATIVES = TARGETS.shape[1]
FREE_PER_ROW = N_ALTERNATIVES - 1
N_STATIC = len(NODES) * FREE_PER_ROW
PARENT = np.zeros(len(NODES) + 1, dtype=np.int64)
for level in range(1, GEOMETRY.paths.shape[1]):
    PARENT[GEOMETRY.paths[:, level]] = GEOMETRY.paths[:, level - 1]
OPPOSITE = GEOMETRY.side[NODES[:, None]] != GEOMETRY.side[TARGETS]


@dataclass(frozen=True)
class Choices:
    features: np.ndarray
    choice: np.ndarray
    current: np.ndarray
    targets: np.ndarray
    trial: np.ndarray
    step: np.ndarray


def history_features(i, last_visit, time):
    """Features after visiting node i at zero-based time, before the next fixation."""
    j = TARGETS[i - 1]
    last_j = np.take_along_axis(last_visit, j, axis=1)
    new = last_j < 0
    parent_seen = np.take_along_axis(last_visit, PARENT[j], axis=1) >= 0
    recent = np.divide(1.0, time[:, None] - last_j, where=~new, out=np.zeros(j.shape))
    same_side = GEOMETRY.side[i, None] == GEOMETRY.side[NODES]
    coverage = np.sum(same_side & (last_visit[:, 1:] >= 0), axis=1) / (len(NODES) / 2)
    return np.stack((new, new & parent_seen, recent, OPPOSITE[i - 1] * coverage[:, None]), axis=-1)


def build_choices(sequences) -> Choices:
    """One event per observed transition, with all 13 alternatives in the same set."""
    sequences = [np.asarray(sequence, dtype=np.int64) for sequence in sequences]
    counts = np.maximum([len(seq) - 1 for seq in sequences], 0).astype(int)
    n_events = counts.sum()
    current = np.empty(n_events, dtype=int)
    observed = np.empty(n_events, dtype=int)
    step = np.empty(n_events, dtype=int)
    history = np.empty((n_events, len(NODES) - 1, len(HISTORY_TERMS)))
    offset = 0
    for seq, count in zip(sequences, counts):
        if np.any((seq < 1) | (seq > len(NODES))) or np.any(seq[1:] == seq[:-1]):
            raise ValueError("Expected deduplicated sequences of nodes 1–14.")
        if count == 0:
            continue
        where = slice(offset, offset + count)
        i = seq[:-1]
        time = np.arange(count)
        # Node 0 is never marked visited. It was not a reward node in the sequence.
        visits = np.where(i[:, None] == np.arange(len(NODES) + 1), time[:, None], -1)
        last_visit = np.maximum.accumulate(visits, axis=0)
        history[where] = history_features(i, last_visit, time)
        current[where], observed[where], step[where] = i, seq[1:], time + 2
        offset += count
    targets = TARGETS[current - 1]
    choice = (targets == observed[:, None]).argmax(axis=1)
    return Choices(history, choice, current, targets, np.repeat(np.arange(len(counts)), counts), step)


def transition_counts(choices, event_weights=None):
    linear_index = (choices.current - 1) * N_ALTERNATIVES + choices.choice
    return np.bincount(linear_index, weights=event_weights, minlength=TARGETS.size).reshape(
        TARGETS.shape
    )


def baseline_logits(free):
    """Set the largest available target's logit to zero in each row."""
    return np.column_stack((free.reshape(len(NODES), FREE_PER_ROW), np.zeros(len(NODES))))


def fit_static(counts, pseudocount):
    """Optimize each row's multinomial likelihood from zero logits."""
    weights = np.empty((len(NODES), FREE_PER_ROW))
    max_gradient = 0.0
    for i, row in enumerate(counts):
        augmented = row + pseudocount

        def objective(free):
            logp = log_softmax(np.r_[free, 0.0])
            return (-np.dot(augmented, logp), (augmented.sum() * np.exp(logp) - augmented)[:-1])

        def information(free):
            p = np.exp(log_softmax(np.r_[free, 0.0]))[:-1]
            return augmented.sum() * (np.diag(p) - np.outer(p, p))

        result = minimize(
            objective,
            np.zeros(FREE_PER_ROW),
            jac=True,
            hess=information,
            method="trust-exact",
            options={"gtol": 1e-9},
        )
        gradient = np.max(np.abs(result.jac)) / augmented.sum()
        if not np.isfinite(result.x).all() or gradient > 5e-9:
            raise RuntimeError(f"Static row {i + 1} did not converge: {result.message}")
        # Refine with the score once the likelihood itself stops changing in float64.
        weights[i] = result.x - np.linalg.solve(information(result.x), result.jac)
        gradient = np.max(np.abs(objective(weights[i])[1])) / augmented.sum()
        max_gradient = max(max_gradient, gradient)
    return baseline_logits(weights), float(max_gradient)


def history_logp(choices, baseline, weights):
    return next_logp(choices.current, choices.features, baseline, weights)


def next_logp(current, features, baseline, weights):
    return log_softmax(baseline[current - 1] + features @ weights, axis=1)


def fit_history(choices, static, pseudocount, event_weights=None):
    """Jointly optimize B and the history slopes, starting from the static fit."""
    source = choices.current - 1
    event = np.arange(len(source))
    n_history = len(HISTORY_TERMS)
    norm = (len(source) if event_weights is None else event_weights.sum()) + pseudocount * TARGETS.size
    row_cell = (source[:, None] * N_ALTERNATIVES + np.arange(N_ALTERNATIVES)).ravel()

    def objective(parameters):
        baseline = baseline_logits(parameters[:N_STATIC])
        logp = history_logp(choices, baseline, parameters[N_STATIC:])
        static_logp = log_softmax(baseline, axis=1)
        observed = logp[event, choices.choice]
        difference = np.exp(logp)
        difference[event, choices.choice] -= 1.0
        if event_weights is not None:
            observed *= event_weights
            difference *= event_weights[:, None]
        loss = -observed.sum() - pseudocount * static_logp.sum()
        grad_b = np.bincount(row_cell, weights=difference.ravel(), minlength=TARGETS.size)
        grad_b = grad_b.reshape(TARGETS.shape) + pseudocount * (N_ALTERNATIVES * np.exp(static_logp) - 1)
        grad_h = np.einsum("na,nah->h", difference, choices.features)
        return loss / norm, np.r_[grad_b[:, :-1].ravel(), grad_h] / norm

    initial = np.r_[static[:, :-1].ravel(), np.zeros(n_history)]
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 1800},
    )
    max_gradient = float(np.max(np.abs(result.jac)))
    if not result.success or max_gradient > 1e-6:
        raise RuntimeError(f"History fit failed: {result.message}, max gradient {max_gradient:.3g}")
    return baseline_logits(result.x[:N_STATIC]), result.x[N_STATIC:], max_gradient


def clustered_covariance(choices, baseline, weights, clusters, pseudocount, event_weights=None):
    """Clustered sandwich for all fitted parameters, reported for history slopes."""
    probabilities = np.exp(history_logp(choices, baseline, weights))
    n_history = len(weights)
    history_idx = N_STATIC + np.arange(n_history)
    n_params = N_STATIC + n_history
    hessian = np.zeros((n_params, n_params))
    n_clusters = int(clusters.max()) + 1
    if n_clusters < 2:
        raise ValueError("Inference requires at least two contributing clusters.")
    grouped = np.zeros((n_clusters, n_params))
    indicator = np.eye(N_ALTERNATIVES)[:, :-1]
    for i, static_p in enumerate(np.exp(log_softmax(baseline, axis=1))):
        indices = np.r_[i * FREE_PER_ROW + np.arange(FREE_PER_ROW), history_idx]
        selected = choices.current == i + 1
        history = choices.features[selected]
        features = np.concatenate(
            (np.broadcast_to(indicator, (*history.shape[:2], FREE_PER_ROW)), history), axis=2
        )
        p = probabilities[selected]
        expected = np.einsum("na,nap->np", p, features)
        centered = features - expected[:, None, :]
        curvature = p if event_weights is None else p * event_weights[selected, None]
        weighted = (centered * np.sqrt(curvature[..., None])).reshape(-1, len(indices))
        info = weighted.T @ weighted
        q = static_p[:-1]
        # Pseudocounts contribute curvature but are not independent observations.
        info[:FREE_PER_ROW, :FREE_PER_ROW] += (
            pseudocount * N_ALTERNATIVES * (np.diag(q) - np.outer(q, q))
        )
        hessian[np.ix_(indices, indices)] += info
        scores = features[np.arange(len(history)), choices.choice[selected]] - expected
        if event_weights is not None:
            scores *= event_weights[selected, None]
        local = np.zeros((n_clusters, len(indices)))
        np.add.at(local, clusters[selected], scores)
        grouped[:, indices] += local
    if np.linalg.matrix_rank(hessian) != n_params:
        raise ValueError("The fitted logit has singular information.")
    influence = np.linalg.solve(hessian, grouped.T).T
    influence = influence[:, history_idx]
    return n_clusters / (n_clusters - 1) * (influence.T @ influence), n_clusters - 1


def coefficient_inference(coefficients, covariance, df):
    se = np.sqrt(np.diag(covariance))
    if np.any(se <= 0) or not np.isfinite(se).all():
        raise ValueError("Invalid clustered standard errors.")
    statistic = coefficients / se
    radius = t_distribution.ppf(0.975, df) * se
    return (
        se,
        statistic,
        coefficients - radius,
        coefficients + radius,
        2 * t_distribution.sf(abs(statistic), df),
    )


def wald_test(coefficients, covariance, indices, df):
    values = coefficients[indices]
    block = covariance[np.ix_(indices, indices)]
    df_num = len(indices)
    if np.linalg.matrix_rank(block) != df_num:
        raise ValueError("Insufficient independent cluster variation for the joint Wald test.")
    statistic = float(values @ np.linalg.solve(block, values) / df_num)
    return statistic, df_num, float(f_distribution.sf(statistic, df_num, df))
