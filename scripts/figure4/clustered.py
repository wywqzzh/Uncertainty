"""Cluster-robust coefficient inference for the sibling regressions."""

import numpy as np
import pandas as pd
from scipy.stats import t


def fit_clustered(model, design, sessions):
    """Return MLE and session contributions to its finite-sample-corrected sandwich."""
    fit = model.fit(
        disp=False, maxiter=80, cov_type="cluster", cov_kwds={"groups": sessions}
    )
    if not fit.mle_retvals["converged"] or not np.isfinite(fit.bse).all():
        raise ValueError("Regression did not converge or has unidentified terms")
    n, k = design.shape
    codes, ids = pd.factorize(sessions, sort=True)
    g = len(ids)
    score = model.score_obs(fit.params)
    summed = np.stack(
        [np.bincount(codes, weights=col, minlength=g) for col in score.T], axis=1
    )
    influence = (
        summed
        @ fit.normalized_cov_params.to_numpy()
        * np.sqrt(g / (g - 1) * (n - 1) / (n - k))
    )
    np.testing.assert_allclose(
        np.linalg.norm(influence, axis=0), fit.bse, rtol=1e-6, atol=1e-9
    )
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
