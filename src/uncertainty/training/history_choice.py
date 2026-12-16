"""Six-parameter conditional choice fits, independent of fixation and STOP losses."""

import joblib
import numpy as np
import torch
from scipy.optimize import minimize

from uncertainty.config import default_config
from uncertainty.data.datasets import contrast_group, frozen_split, load_dataset, path_targets
from uncertainty.data.splits import input_hashes
from uncertainty.decision.history_choice import HistoryChoice
from uncertainty.evaluation.validation import choice_metrics
from uncertainty.experiments.artifacts import save_result
from uncertainty.experiments.integrity import state_digest
from uncertainty.experiments.registry import ensure_writable_destination, group_dir
from uncertainty.paths import FITS

ROOT = FITS / "history_choice"
STARTS = 8
EPS = 1e-8


def optimize(batches, seed):
    """Average the within-condition trial means. Select starts using training loss only."""
    def objective(theta):
        losses, grads = zip(*(model.loss_gradient(theta, y) for model, y in batches))
        return np.mean(losses), np.mean(grads, axis=0)

    rng = np.random.default_rng(seed)
    starts = [np.r_[np.full(3, r), np.ones(3)] for r in (.1, .5, .95)]
    for _ in range(STARTS - len(starts)):
        starts.append(np.r_[rng.uniform(.05, .95, 3), rng.normal(size=3)])
    runs = []
    for initial in starts:
        result = minimize(
            objective, initial, method="L-BFGS-B", jac=True,
            bounds=[(EPS, 1 - EPS)] * 3 + [(None, None)] * 3,
            options=dict(ftol=1e-13, gtol=1e-8, maxiter=500, maxls=50),
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"History choice optimization failed: {result.message}")
        runs.append(dict(initial=initial, theta=result.x, loss=result.fun, iterations=result.nit,
                         gradient=result.jac, message=result.message))
    best = min(runs, key=lambda r: r["loss"])["theta"]
    return dict(retention=best[:3], weights=best[3:]), runs


def metrics(logp, labels):
    """Official stable ranking and expected accuracy under uniform tie breaking."""
    scores = choice_metrics(torch.as_tensor(logp), torch.as_tensor(labels))
    chosen = logp[np.arange(len(labels)), labels, None]
    higher = (logp > chosen).sum(1)
    equal = (logp == chosen).sum(1)
    for k in (1, 2):
        scores[f"random_tie_top{k}"] = float(np.clip((k - higher) / equal, 0, 1).mean())
    scores["first_tied"] = float(((logp == logp.max(axis=1, keepdims=True)).sum(1) > 1).mean())
    return scores


def batch(part, subset):
    trials = part["subsets"][subset]["trials"]
    geometry = part["geometry"]
    return HistoryChoice(trials.fixations, trials.lengths, geometry), path_targets(trials, geometry)


def fit_group(monkey, group, *, root=ROOT, verify_only=False):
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
        schema_version="history-choice-v1", monkey=monkey, group=group,
        split=split, input_sha256=input_hashes(data), seed=config["seed"],
        task=config["task"], data=config["data"], parameter_count=6,
        retention_bounds=[EPS, 1 - EPS], starts=STARTS, optimizer="L-BFGS-B",
        weighting="equal_condition_choice_means", evaluation_stage="validation_only",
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
        state, runs = optimize(training, meta["seed"])
    train_loss = np.mean([-model.log_probabilities(**state)[np.arange(len(y)), y].mean()
                          for model, y in training])
    np.testing.assert_allclose(train_loss, min(r["loss"] for r in runs), rtol=0, atol=1e-11)
    predictions, validation = {}, {}
    for name, part in data.items():
        model, labels = batch(part, "validation")
        lp = model.log_probabilities(**state)
        predictions[name] = dict(trial_ids=part["subsets"]["validation"]["trials"].trial_ids,
                                 choice=labels, choice_log_probabilities=lp)
        validation[name] = metrics(lp, labels)
        if cached:
            for key, array in predictions[name].items():
                np.testing.assert_array_equal(array, record["predictions"][name][key])
            for key, score in validation[name].items():
                np.testing.assert_allclose(score, record["validation"][name][key], rtol=0, atol=1e-11)
    if not cached:
        record = dict(**meta, state_dict=state, state_sha256=state_digest(state), runs=runs,
                      train_loss=train_loss, predictions=predictions, validation=validation)
        save_result(path, record)
    return record
