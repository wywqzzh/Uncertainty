"""Paired STOP discrimination for Figures 2d and 3b–c."""

import numpy as np

from uncertainty.evaluation.metrics import score_stop as metrics
from uncertainty.evaluation.metrics import stop_auc_pairs

AUC_STYLES = (("roc_auc", "ROC-AUC", "-"), ("id_auc", "I/D AUC", "--"))


def pair_counts(logp, lengths, groups):
    """Count concordant and eligible pairs by resampling unit for pooled and I/D AUC."""
    trial, step = np.nonzero(np.arange(logp.shape[1]) <= lengths[:, None])
    score = logp[trial, step, 1] - logp[trial, step, 0]
    stop = step == lengths[trial]
    unit = groups[trial]
    n = groups.max() + 1
    counts = np.zeros((2, 2, n, n), dtype=float)
    # Each I/D comparison uses the two trials' predictions at the earlier stopping step.
    for s in [None, *np.unique(step[stop])]:
        select = slice(None) if s is None else step == s
        y, u = stop[select], unit[select]
        if not y.any() or y.all():
            continue
        wins, total = counts[0 if s is None else 1]
        wins += stop_auc_pairs(score[select], y, u, n)
        total += np.outer(np.bincount(u[y], minlength=n), np.bincount(u[~y], minlength=n))
    return counts


def auc_rows(val, cache, *, seed=1234, repeats=10_000):
    """Resample whole sessions (trials for single-session data) with identical draws across models."""
    trials = val["trials"]
    np.testing.assert_array_equal(trials.trial_ids, cache["trial_ids"])
    np.testing.assert_array_equal(trials.lengths, cache["lengths"])
    logp = cache["stop_log_probabilities"]
    labels, groups = np.unique(val["sessions"], return_inverse=True)
    unit = "session" if len(labels) > 1 else "trial"
    if unit == "trial":
        groups = np.arange(len(trials.lengths))
    counts = pair_counts(logp, trials.lengths, groups)
    wins, total = counts.sum(axis=(2, 3)).T
    estimates = wins / total
    ref = metrics(logp, trials.lengths)
    np.testing.assert_allclose(estimates, [ref["auc"], ref["same_step_auc"]], atol=1e-12, rtol=0)
    n = counts.shape[-1]
    rng = np.random.default_rng(seed)
    rates = np.full((repeats, 2), np.nan)
    for start in range(0, repeats, 250):
        batch = rates[start:start + 250]
        draw = rng.integers(n, size=(len(batch), n))
        w = np.zeros((len(batch), n))
        np.add.at(w, (np.arange(len(batch))[:, None], draw), 1)
        # Resampling a unit multiplies both its STOP and its Continue observations.
        for i, (num, den) in enumerate(counts):
            a = ((w @ num) * w).sum(1)
            b = ((w @ den) * w).sum(1)
            np.divide(a, b, out=batch[:, i], where=b > 0)
    low, high = np.nanquantile(rates, [.025, .975], axis=0)
    return [
        dict(metric=metric, concordant=wins[i], pairs=int(total[i]), rate=estimates[i],
             chance=.5, low=low[i], high=high[i], unit=unit)
        for i, (metric, _, _) in enumerate(AUC_STYLES)
    ]
