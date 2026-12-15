"""Descriptive temporal reward weights, with a common estimator for all sources."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import t as student_t

from paper.figures2_6.common import GEOMETRY, clusters

LAGS = 5
RIDGE = 1.0


def choice_design(frame):
    """Path logits from five recent visits and an older-history control.

    Reward features include only first visits and displayed reward minus 3.5.
    Separate membership features control which paths were visited, including
    revisits. Earlier visits are pooled into an additional nuisance term.
    No unvisited reward or chosen-path label enters a feature.
    """
    size = LAGS + 1
    features = np.zeros((len(frame), 8, 7 + 2 * size))
    features[:, :7, :7] = np.eye(7)
    choices = np.empty(len(frame), dtype=int)
    paths = GEOMETRY.paths
    for i, row in enumerate(frame.itertuples(index=False)):
        sequence = np.asarray(row.fixation_seq, dtype=int)
        seen = set()
        for step, node in enumerate(sequence):
            lag = min(len(sequence) - step - 1, LAGS)
            member = (paths == node).any(-1)
            features[i, :, 7 + size + lag] += member
            if node not in seen:
                features[i, :, 7 + lag] += member * (row.node_values[node - 1] - 3.5)
            seen.add(node)
        choices[i] = np.flatnonzero((paths == np.asarray(row.chosen_path)).all(-1))[0]
    return features, choices


def fit_weights(frame, weights=None):
    """Penalized conditional multinomial regression, task/session-cluster CI.

    Ridge strength is fixed before inspecting outcomes. Sandwich intervals are
    descriptive, conditional on the observed endogenous sampling histories.
    Repeated simulation seeds retain their original task/session identities.
    """
    features, choices = choice_design(frame)
    weights = np.ones(len(frame)) if weights is None else np.asarray(weights)
    rows = np.arange(len(frame))

    def objective(parameters):
        logits = features @ parameters
        normalizer = logsumexp(logits, axis=1)
        probability = np.exp(logits - normalizer[:, None])
        residual = probability.copy()
        residual[rows, choices] -= 1
        value = np.dot(weights, normalizer - logits[rows, choices]) + 0.5 * RIDGE * parameters @ parameters
        gradient = np.einsum("n,na,nap->p", weights, residual, features) + RIDGE * parameters
        return value, gradient

    fitted = minimize(
        objective,
        np.zeros(features.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=500, ftol=1e-12, gtol=1e-6),
    )
    logits = features @ fitted.x
    probability = np.exp(logits - logsumexp(logits, axis=1)[:, None])
    expected = np.einsum("na,nap->np", probability, features)
    hessian = np.einsum("n,na,nap,naq->pq", weights, probability, features, features)
    hessian -= np.einsum("n,np,nq->pq", weights, expected, expected)
    hessian += RIDGE * np.eye(len(fitted.x))
    scores = weights[:, None] * (features[rows, choices] - expected)
    codes, names = pd.factorize(clusters(frame), sort=True)
    grouped = np.zeros((len(names), len(fitted.x)))
    np.add.at(grouped, codes, scores)
    inverse = np.linalg.inv(hessian)
    covariance = inverse @ (grouped.T @ grouped) @ inverse
    covariance *= len(names) / (len(names) - 1)
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    critical = student_t.ppf(0.975, len(names) - 1)
    output = []
    for lag in range(LAGS):
        j = 7 + lag
        n = frame.loc[(features[:, :, j] != 0).any(-1), "trial_uid"].nunique()
        output.append(
            dict(
                lag=lag,
                mean=fitted.x[j],
                se=se[j],
                lower=fitted.x[j] - critical * se[j],
                upper=fitted.x[j] + critical * se[j],
                n=n,
                clusters=len(names),
            )
        )
    audit = dict(
        converged=bool(fitted.success),
        message=str(fitted.message),
        iterations=int(fitted.nit),
        gradient_max=float(np.abs(objective(fitted.x)[1]).max()),
        trials=int(frame.trial_uid.nunique()),
        runs=len(frame),
        ridge=RIDGE,
        parameters=fitted.x.tolist(),
        covariance=covariance.tolist(),
    )
    return pd.DataFrame(output), audit
