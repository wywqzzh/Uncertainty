"""Fit history-only stopping hazards separately for each formal condition."""

import joblib
import numpy as np
import torch
from scipy.optimize import linprog, minimize
from scipy.special import expit
from scipy.stats import rankdata

from uncertainty.config import default_config
from uncertainty.data.datasets import frozen_split, load_dataset
from uncertainty.data.splits import input_hashes
from uncertainty.decision.history_stop import TERMS, design, log_probabilities
from uncertainty.evaluation.validation import stop_metrics
from uncertainty.experiments.artifacts import save_result
from uncertainty.experiments.integrity import state_digest
from uncertainty.experiments.registry import ensure_writable_destination
from uncertainty.paths import FITS

ROOT = FITS / "history_stop"
SCHEMA = "history-stop-max-revisits-v1"
NONNEGATIVE = ("t", "K", "M")
L2 = 1e-4


def separating_direction(x, lengths):
    """Find a direction improving some training logits without worsening any others."""
    trial, t = np.nonzero(np.arange(x.shape[1]) <= lengths[:, None])
    sign = np.where(t == lengths[trial], 1, -1)
    margins = np.unique(x[trial, t] * sign[:, None], axis=0)
    result = linprog(-margins.sum(0), A_ub=-margins, b_ub=np.zeros(len(margins)),
                     bounds=(-1., 1.), method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x if result.fun < -1e-8 else None


def optimize(x, lengths):
    """L2 on raw slopes, never the intercept. Rescale only the optimizer coordinates."""
    trial, step = np.nonzero(np.arange(x.shape[1]) <= lengths[:, None])
    rows = x[trial, step]
    y = (step == lengths[trial]).astype(float)
    n = len(lengths)
    scale = np.sqrt(np.mean(rows**2, axis=0))
    scale[scale == 0] = 1.
    constrained = np.isin(TERMS, NONNEGATIVE)
    bounds = [(0. if active else None, None) for active in constrained]

    def objective(theta):
        beta = theta / scale
        z = rows @ beta
        nll = np.logaddexp(0., (1 - 2*y) * z).sum() / n
        grad = rows.T @ (expit(z) - y) / n
        grad[1:] += L2 * beta[1:]
        return nll + .5 * L2 * (beta[1:] @ beta[1:]), grad / scale

    result = minimize(objective, np.zeros(len(TERMS)), method="L-BFGS-B", bounds=bounds,
                      jac=True, options=dict(gtol=1e-10, ftol=1e-15, maxiter=500, maxls=50))
    beta = result.x / scale
    grad = result.jac * scale
    # At a lower bound only a negative derivative offers descent.
    grad[constrained & (beta == 0.) & (grad > 0.)] = 0.
    residual = np.max(np.abs(grad))
    if not result.success or not np.isfinite(result.fun) or not residual < 1e-6:
        raise RuntimeError(f"History STOP: {result.message}, projected gradient={residual}")
    return dict(state_dict={"coefficients": beta}, iterations=result.nit,
                train_nll=result.fun - .5 * L2 * (beta[1:] @ beta[1:]),
                penalized_loss=result.fun, max_projected_gradient=residual)


def auc_pairs(scores, stopped):
    """Number of concordant pairs (ties count half), and number of eligible pairs."""
    n = int(stopped.sum())
    pairs = n * (len(stopped) - n)
    if not pairs:
        return 0., 0
    return rankdata(scores)[stopped].sum() - n * (n + 1) / 2, pairs


def metrics(logp, lengths):
    np.testing.assert_allclose(np.logaddexp(logp[..., 0], logp[..., 1]), 0., atol=1e-10)
    scores = stop_metrics(torch.as_tensor(logp), torch.tensor(lengths))
    trial, t = np.nonzero(np.arange(logp.shape[1]) <= lengths[:, None])
    stopped = t == lengths[trial]
    score = logp[trial, t, 1] - logp[trial, t, 0]
    wins, total = auc_pairs(score, stopped)
    by_step = [auc_pairs(score[t == s], stopped[t == s]) for s in np.unique(t)]
    local_wins, local_total = np.sum(by_step, axis=0)
    scores["auc"] = wins / total if total else np.nan
    scores["same_step_auc"] = local_wins / local_total if local_total else np.nan
    return scores


def load_condition(name, *, root=ROOT):
    """Read a frozen six-parameter fit and check its identity and constraints."""
    path = root / name / "fit.joblib"
    record = joblib.load(path)
    expected = dict(schema_version=SCHEMA, dataset=name, terms=TERMS,
                    nonnegative=NONNEGATIVE, l2_slopes=L2)
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{path}: changed {key}")
    if state_digest(record["state_dict"]) != record["state_sha256"]:
        raise ValueError(f"{path}: changed weights")
    beta = record["state_dict"]["coefficients"]
    if np.any(beta[np.isin(TERMS, NONNEGATIVE)] < 0):
        raise ValueError(f"{path}: violated coefficient bounds")
    return record


def fit_condition(name, *, root=ROOT, verify_only=False):
    path = root / name / "fit.joblib"
    ensure_writable_destination(path)
    if verify_only and not path.is_file():
        raise FileNotFoundError(path)
    config = default_config()
    ids = frozen_split(name)
    split = {s: ids[s] for s in ("train", "validation")}
    data = load_dataset(name, config, split=split)
    meta = dict(schema_version=SCHEMA, dataset=name, split=split,
                input_sha256=input_hashes({name: data})[name], seed=config["seed"],
                task=config["task"], data=config["data"], terms=TERMS,
                optimizer="L-BFGS-B", nonnegative=NONNEGATIVE, l2_slopes=L2,
                loss="unweighted_stopping_time_nll_per_trial",
                evaluation_stage="validation_only")
    train, val = (data["subsets"][s] for s in split)
    tr, va = train["trials"], val["trials"]
    x = design(tr.fixations, tr.lengths, data["geometry"])
    cached = path.exists()
    if cached:
        record = load_condition(name, root=root)
        for key, value in meta.items():
            if record[key] != value:
                raise ValueError(f"{path}: changed {key}")
    else:
        record = {**meta, **optimize(x, tr.lengths)}
        record["state_sha256"] = state_digest(record["state_dict"])
    beta = record["state_dict"]["coefficients"]
    check = stop_metrics(torch.from_numpy(log_probabilities(x, beta)), torch.tensor(tr.lengths))
    np.testing.assert_allclose(check["stopping_time_nll"], record["train_nll"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(record["penalized_loss"], record["train_nll"] +
                               .5 * L2 * (beta[1:] @ beta[1:]), rtol=0, atol=1e-11)
    val_x = design(va.fixations, va.lengths, data["geometry"])
    lp = log_probabilities(val_x, beta)
    pred = dict(trial_ids=va.trial_ids, lengths=va.lengths, stop_log_probabilities=lp)
    scores = metrics(lp, va.lengths)
    if cached:
        for key, array in pred.items():
            np.testing.assert_allclose(record["predictions"][key], array, rtol=0, atol=1e-11)
        for key, score in scores.items():
            np.testing.assert_allclose(record["validation"][key], score, rtol=0, atol=1e-11)
    else:
        record.update(predictions=pred, validation=scores)
        save_result(path, record)
    return record, separating_direction(x, tr.lengths)
