"""Fit the two independent history-only controls on their frozen splits."""

import joblib
import numpy as np
import torch
from scipy.optimize import linprog, minimize
from scipy.special import expit

from uncertainty.config import default_config
from uncertainty.data.datasets import (
    contrast_group,
    frozen_split,
    load_dataset,
    path_targets,
)
from uncertainty.data.splits import input_hashes
from uncertainty.evaluation.metrics import score_choice, score_stop, stop_metrics
from uncertainty.models.history import (
    TERMS,
    HistoryChoice,
    stop_features,
    stop_log_probabilities,
)
from uncertainty.paths import FITS, ensure_writable_destination, group_dir
from uncertainty.training.checkpoint import save_result
from uncertainty.training.integrity import state_digest

CHOICE_ROOT = FITS / "history_choice"
STARTS = 8
EPS = 1e-8


def optimize_choice(batches, seed):
    """Average the within-condition trial means. Select starts using training loss only."""

    def objective(theta):
        losses, grads = zip(*(model.loss_gradient(theta, y) for model, y in batches))
        return np.mean(losses), np.mean(grads, axis=0)

    rng = np.random.default_rng(seed)
    starts = [np.r_[np.full(3, r), np.ones(3)] for r in (0.1, 0.5, 0.95)]
    for _ in range(STARTS - len(starts)):
        starts.append(np.r_[rng.uniform(0.05, 0.95, 3), rng.normal(size=3)])
    runs = []
    for initial in starts:
        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            bounds=[(EPS, 1 - EPS)] * 3 + [(None, None)] * 3,
            options=dict(ftol=1e-13, gtol=1e-8, maxiter=500, maxls=50),
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"History choice optimization failed: {result.message}")
        runs.append(
            dict(
                initial=initial,
                theta=result.x,
                loss=result.fun,
                iterations=result.nit,
                gradient=result.jac,
                message=result.message,
            )
        )
    best = min(runs, key=lambda r: r["loss"])["theta"]
    return dict(retention=best[:3], weights=best[3:]), runs


def batch(part, subset):
    trials = part["subsets"][subset]["trials"]
    geometry = part["geometry"]
    return HistoryChoice(trials.fixations, trials.lengths, geometry), path_targets(trials, geometry)


def fit_choice_group(monkey, group, *, root=CHOICE_ROOT, verify_only=False):
    path = group_dir(root, monkey, group) / "fit.joblib"
    ensure_writable_destination(path)
    if verify_only and not path.is_file():
        raise FileNotFoundError(path)
    config = default_config()
    split, data = {}, {}
    for name in contrast_group(monkey, group):
        ids = frozen_split(name)
        split[name] = {s: ids[s] for s in ("train", "validation")}
        data[name] = load_dataset(name, config, split=split[name])
    meta = dict(
        schema_version="history-choice-v1",
        monkey=monkey,
        group=group,
        split=split,
        input_sha256=input_hashes(data),
        seed=config["seed"],
        task=config["task"],
        data=config["data"],
        parameter_count=6,
        retention_bounds=[EPS, 1 - EPS],
        starts=STARTS,
        optimizer="L-BFGS-B",
        weighting="equal_condition_choice_means",
        evaluation_stage="validation_only",
    )
    training = [batch(part, "train") for part in data.values()]
    cached = path.exists()
    if cached:
        record = joblib.load(path)
        for key, value in meta.items():
            if record[key] != value:
                raise ValueError(f"{path}: changed {key}")
        state, runs = record["state_dict"], record["runs"]
        if state_digest(state) != record["state_sha256"]:
            raise ValueError(f"{path}: changed weights")
    else:
        state, runs = optimize_choice(training, meta["seed"])
    train_loss = np.mean(
        [-model.log_probabilities(**state)[np.arange(len(y)), y].mean() for model, y in training]
    )
    np.testing.assert_allclose(train_loss, min(r["loss"] for r in runs), rtol=0, atol=1e-11)
    predictions, validation = {}, {}
    for name, part in data.items():
        model, labels = batch(part, "validation")
        lp = model.log_probabilities(**state)
        predictions[name] = dict(
            trial_ids=part["subsets"]["validation"]["trials"].trial_ids,
            choice=labels,
            choice_log_probabilities=lp,
        )
        validation[name] = score_choice(lp, labels)
        if cached:
            for key, array in predictions[name].items():
                np.testing.assert_array_equal(array, record["predictions"][name][key])
            for key, score in validation[name].items():
                np.testing.assert_allclose(
                    score, record["validation"][name][key], rtol=0, atol=1e-11
                )
    if not cached:
        record = dict(
            **meta,
            state_dict=state,
            state_sha256=state_digest(state),
            runs=runs,
            train_loss=train_loss,
            predictions=predictions,
            validation=validation,
        )
        save_result(path, record)
    return record


STOP_ROOT = FITS / "history_stop"
SCHEMA = "history-stop-max-revisits-v1"
NONNEGATIVE = ("t", "K", "M")
L2 = 1e-4


def separating_direction(x, lengths):
    """Find a direction improving some training logits without worsening any others."""
    trial, t = np.nonzero(np.arange(x.shape[1]) <= lengths[:, None])
    sign = np.where(t == lengths[trial], 1, -1)
    margins = np.unique(x[trial, t] * sign[:, None], axis=0)
    result = linprog(
        -margins.sum(0),
        A_ub=-margins,
        b_ub=np.zeros(len(margins)),
        bounds=(-1.0, 1.0),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x if result.fun < -1e-8 else None


def optimize_stop(x, lengths):
    """L2 on raw slopes, never the intercept. Rescale only the optimizer coordinates."""
    trial, step = np.nonzero(np.arange(x.shape[1]) <= lengths[:, None])
    rows = x[trial, step]
    y = (step == lengths[trial]).astype(float)
    n = len(lengths)
    scale = np.sqrt(np.mean(rows**2, axis=0))
    scale[scale == 0] = 1.0
    constrained = np.isin(TERMS, NONNEGATIVE)
    bounds = [(0.0 if active else None, None) for active in constrained]

    def objective(theta):
        beta = theta / scale
        z = rows @ beta
        nll = np.logaddexp(0.0, (1 - 2 * y) * z).sum() / n
        grad = rows.T @ (expit(z) - y) / n
        grad[1:] += L2 * beta[1:]
        return nll + 0.5 * L2 * (beta[1:] @ beta[1:]), grad / scale

    result = minimize(
        objective,
        np.zeros(len(TERMS)),
        method="L-BFGS-B",
        bounds=bounds,
        jac=True,
        options=dict(gtol=1e-10, ftol=1e-15, maxiter=500, maxls=50),
    )
    beta = result.x / scale
    grad = result.jac * scale
    # At a lower bound only a negative derivative offers descent.
    grad[constrained & (beta == 0.0) & (grad > 0.0)] = 0.0
    residual = np.max(np.abs(grad))
    if not result.success or not np.isfinite(result.fun) or not residual < 1e-6:
        raise RuntimeError(f"History STOP: {result.message}, projected gradient={residual}")
    return dict(
        state_dict={"coefficients": beta},
        iterations=result.nit,
        train_nll=result.fun - 0.5 * L2 * (beta[1:] @ beta[1:]),
        penalized_loss=result.fun,
        max_projected_gradient=residual,
    )


def load_condition(name, *, root=STOP_ROOT):
    """Read a frozen six-parameter fit and check its identity and constraints."""
    path = root / name / "fit.joblib"
    record = joblib.load(path)
    expected = dict(
        schema_version=SCHEMA, dataset=name, terms=TERMS, nonnegative=NONNEGATIVE, l2_slopes=L2
    )
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"{path}: changed {key}")
    if state_digest(record["state_dict"]) != record["state_sha256"]:
        raise ValueError(f"{path}: changed weights")
    beta = record["state_dict"]["coefficients"]
    if np.any(beta[np.isin(TERMS, NONNEGATIVE)] < 0):
        raise ValueError(f"{path}: violated coefficient bounds")
    return record


def fit_stop_condition(name, *, root=STOP_ROOT, verify_only=False):
    path = root / name / "fit.joblib"
    ensure_writable_destination(path)
    if verify_only and not path.is_file():
        raise FileNotFoundError(path)
    config = default_config()
    ids = frozen_split(name)
    split = {s: ids[s] for s in ("train", "validation")}
    data = load_dataset(name, config, split=split)
    meta = dict(
        schema_version=SCHEMA,
        dataset=name,
        split=split,
        input_sha256=input_hashes({name: data})[name],
        seed=config["seed"],
        task=config["task"],
        data=config["data"],
        terms=TERMS,
        optimizer="L-BFGS-B",
        nonnegative=NONNEGATIVE,
        l2_slopes=L2,
        loss="unweighted_stopping_time_nll_per_trial",
        evaluation_stage="validation_only",
    )
    train, val = (data["subsets"][s] for s in split)
    tr, va = train["trials"], val["trials"]
    x = stop_features(tr.fixations, tr.lengths, data["geometry"])
    cached = path.exists()
    if cached:
        record = load_condition(name, root=root)
        for key, value in meta.items():
            if record[key] != value:
                raise ValueError(f"{path}: changed {key}")
    else:
        record = {**meta, **optimize_stop(x, tr.lengths)}
        record["state_sha256"] = state_digest(record["state_dict"])
    beta = record["state_dict"]["coefficients"]
    check = stop_metrics(
        torch.from_numpy(stop_log_probabilities(x, beta)), torch.tensor(tr.lengths)
    )
    np.testing.assert_allclose(check["stopping_time_nll"], record["train_nll"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        record["penalized_loss"],
        record["train_nll"] + 0.5 * L2 * (beta[1:] @ beta[1:]),
        rtol=0,
        atol=1e-11,
    )
    val_x = stop_features(va.fixations, va.lengths, data["geometry"])
    lp = stop_log_probabilities(val_x, beta)
    pred = dict(trial_ids=va.trial_ids, lengths=va.lengths, stop_log_probabilities=lp)
    scores = score_stop(lp, va.lengths)
    if cached:
        for key, array in pred.items():
            np.testing.assert_allclose(record["predictions"][key], array, rtol=0, atol=1e-11)
        for key, score in scores.items():
            np.testing.assert_allclose(record["validation"][key], score, rtol=0, atol=1e-11)
    else:
        record.update(predictions=pred, validation=scores)
        save_result(path, record)
    return record, separating_direction(x, tr.lengths)
