"""Cluster-robust coefficient inference for the sibling regressions."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t


def fit_clustered(model, design, sessions):
    """Return MLE and session contributions to its finite-sample-corrected sandwich."""
    fit = model.fit(disp=False, maxiter=80, cov_type="cluster", cov_kwds={"groups": sessions})
    if not fit.mle_retvals["converged"] or not np.isfinite(fit.bse).all():
        raise ValueError("Regression did not converge or has unidentified terms")
    n, k = design.shape
    codes, ids = pd.factorize(sessions, sort=True)
    g = len(ids)
    score = model.score_obs(fit.params)
    summed = np.stack([np.bincount(codes, weights=col, minlength=g) for col in score.T], axis=1)
    influence = (
        summed @ fit.normalized_cov_params.to_numpy() * np.sqrt(g / (g - 1) * (n - 1) / (n - k))
    )
    np.testing.assert_allclose(np.linalg.norm(influence, axis=0), fit.bse, rtol=1e-6, atol=1e-9)
    return fit.params, pd.DataFrame(influence, index=ids, columns=design.columns)


def interval(estimate, influence):
    se = np.linalg.norm(influence)
    df = len(influence) - 1
    margin = t.ppf(0.975, df) * se
    return dict(
        estimate=estimate,
        se=se,
        low=estimate - margin,
        high=estimate + margin,
        p=2 * t.sf(abs(estimate / se), df),
        sessions=df + 1,
    )


def leaf_gap(values, left, right):
    """Best leaf reward under each L2 sibling. Leaf pairs have no further successors."""
    if left > 6:
        return 0
    return int(max(values[2 * left : 2 * left + 2])) - int(max(values[2 * right : 2 * right + 2]))


def contrast(params, infl, key, phase):
    change = "change_" + key
    if phase == "Difference":
        return interval(params[change], infl[change])
    if phase == "Choice":
        return interval(params[key] + params[change], infl[key] + infl[change])
    return interval(params[key], infl[key])


FEATURES = ["gap", "less_visited", "downstream"]


def observed_scale(data):
    """Use the same monkey's pooled Mask behavior, across both phases and all contrasts."""
    observed = data.loc[data.source == "Monkey", FEATURES]
    return observed.mean(), observed.std(ddof=0)


def design_matrix(frame, mean, sd):
    """Allow every slope and fork-by-condition intercept to change at choice."""
    z = (frame[FEATURES] - mean) / sd
    intercepts = pd.get_dummies(frame.dataset + "_" + frame.parent.astype(str), dtype=float)
    base = pd.concat([z, intercepts], axis=1)
    change = base.mul(frame.phase.eq("Choice"), axis=0).add_prefix("change_")
    design = pd.concat([base, change], axis=1)
    return design


def fit_stages(frame, mean, sd):
    design = design_matrix(frame, mean, sd)
    return fit_clustered(sm.Logit(frame.picked_left, design), design, frame.session)
