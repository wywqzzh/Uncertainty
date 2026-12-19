"""Prediction, event and per-trial scoring for validation and reports."""

import math
from types import SimpleNamespace

import numpy as np
import torch

from uncertainty.data.datasets import TrialTensors, validation_inputs
from uncertainty.evaluation.metrics import evaluate_prediction, score_predictions
from uncertainty.models import diffusion
from uncertainty.models.diffusion import restore_best


@torch.no_grad()
def predict(model, tensors: TrialTensors, batch_size: int, *, condition=None, save_beliefs=True):
    model.eval()
    n, steps = tensors.fixations.shape
    log_fixation = np.empty((n, steps, 14), dtype=np.float64)
    log_stop = np.empty((n, steps + 1, 2), dtype=np.float64)
    log_choice = np.empty((n, 8), dtype=np.float64)
    beliefs = np.empty((n, steps + 1, 14, 6), dtype=np.float64) if save_beliefs else None
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        batch = tensors.select(slice(start, stop))
        args = () if condition is None else (condition,)
        fixations, stops, choices, belief = model(
            batch.value_indices, batch.fixations, batch.lengths, *args
        )
        log_fixation[start:stop] = fixations.log_softmax(-1).cpu().numpy()
        log_stop[start:stop] = stops.log_softmax(-1).cpu().numpy()
        log_choice[start:stop] = choices.log_softmax(-1).cpu().numpy()
        if save_beliefs:
            beliefs[start:stop] = belief.cpu().numpy()
    return SimpleNamespace(
        fixation_probabilities=np.exp(log_fixation),
        stop_probabilities=np.exp(log_stop),
        choice_probabilities=np.exp(log_choice),
        fixation_log_probabilities=log_fixation,
        stop_log_probabilities=log_stop,
        choice_log_probabilities=log_choice,
        beliefs=beliefs,
    )


def evaluate_model(model, tensors: TrialTensors, part: dict, geometry, batch_size: int) -> dict:
    prediction = predict(model, tensors, batch_size)
    return evaluate_prediction(prediction, part["trials"], geometry, part["sessions"])


@torch.no_grad()
def replay(model, data, condition, seeds, draws):
    """Pool independent histories before conditioning on observed events."""
    device = data.fixations.device
    if model.method == "expected":
        seeds, draws = seeds[:1], 1
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    b, t = data.fixations.shape
    fx = torch.full((b, t, 14), -math.log(14.0), dtype=torch.float64, device=device)
    choice = fx.new_empty(b, 8)
    ess = fx.new_empty(b)
    stop = fx.new_full((b, t + 1, 2), -math.log(2.0))
    if len(seeds) == 1:
        groups = [(torch.arange(b, device=device), t, min(256, 8192 // draws))]
    else:
        groups = [
            (
                torch.where(data.lengths == n)[0],
                n,
                min(256, 300_000 // ((n + 1) * draws), 32768 // draws),
            )
            for n in data.lengths.unique().tolist()
        ]
    for rows, length, chunk in groups:
        if len(seeds) > 1:
            chunk = min(chunk, 65536 // ((length + 1) * draws * len(seeds)))
        for ix in rows.split(max(1, chunk)):
            shape = (len(ix), length + 1, 14, draws)
            u = (
                None
                if model.method == "expected"
                else torch.cat(
                    [
                        torch.rand(shape, device=device, dtype=torch.float64, generator=r)
                        for r in rngs
                    ],
                    -1,
                )
            )
            batch = data.select(ix)
            batch.fixations = batch.fixations[:, :length]
            pred = model.predict(batch, condition, uniforms=u)
            fx[ix, :length], choice[ix], ess[ix], stop[ix, : length + 1] = pred
    active = torch.arange(t, device=device)[None, :] < data.lengths[:, None]
    fx.masked_fill_(~active[..., None], -math.log(14.0))
    stop[:, 1:].masked_fill_(~active[..., None], -math.log(2.0))
    return fx.cpu().numpy(), choice, ess.cpu().numpy(), stop


def evaluate(model, prepared, tensors, record, *, final=False):
    train = record['config']['training']
    rows, predictions = {}, {}
    for j, (name, parts) in enumerate(tensors.items()):
        trials = prepared[name]['subsets']['validation']['trials']
        d = parts['validation']
        seeds = record['replay_seeds'][name] if final else [record['selection_seed'] + j]
        draws = train['final_draws'] if final else train['selection_draws']
        fx, lp, ess, stop = replay(model, d, j, seeds, draws)
        row = score_predictions(fx, lp, stop, trials, d.choices, d.lengths)
        rows[name] = row
        if final:
            predictions[name] = dict(
                trial_ids=trials.trial_ids,
                fixation_log_probabilities=fx,
                choice_log_probabilities=lp.cpu().numpy(),
                choice=d.choices.cpu().numpy(),
                ess=ess,
                stop_log_probabilities=stop.cpu().numpy(),
                lengths=d.lengths.cpu().numpy(),
            )
    mean = {k: float(np.mean([row[k] for row in rows.values()])) for k in next(iter(rows.values()))}
    if not np.isfinite(mean['score']):
        raise FloatingPointError(mean)
    return mean, rows, predictions


def audit(pred, trials, labels, metrics):
    np.testing.assert_array_equal(pred['trial_ids'], trials.trial_ids)
    np.testing.assert_array_equal(pred['lengths'], trials.lengths)
    np.testing.assert_array_equal(pred['choice'], labels)
    for key in ('fixation', 'stop', 'choice'):
        p = pred[key + '_log_probabilities']
        np.testing.assert_allclose(np.exp(p).sum(-1), 1.0, atol=1e-10, rtol=0)
    measured = score_predictions(
        pred['fixation_log_probabilities'],
        torch.as_tensor(pred['choice_log_probabilities']),
        torch.as_tensor(pred['stop_log_probabilities']),
        trials,
        torch.as_tensor(labels),
        torch.tensor(trials.lengths),
    )
    for key, x in measured.items():
        np.testing.assert_allclose(x, metrics[key], atol=1e-10, rtol=0)


def stored_scores(job, record):
    if job.spec['family'] == "paired":
        return record["final_by_condition"]
    if job.spec['family'] == "baseline":
        return {record["dataset"]: record["validation"]}
    return record["validation"]["conditions"]


def condition_view(job, model, cfg, geometry, index):
    if job.spec['family'] == "ddm":
        return diffusion.condition_snapshot(model, cfg, geometry, index), None
    return model, None if job.spec['family'] == "baseline" else index


@torch.no_grad()
def replay_scores(job, model, record, device, limit=None):
    prepared, tensors = validation_inputs(record, device, limit=limit)
    if job.spec['family'] == "paired":
        return evaluate(model, prepared, tensors, record, final=True)[1]
    # The DDM audit can refine its grid after epoch selection. Replay the
    # selection scores on the fitting grid, but keep the audited grid for draws.
    cfg = record.get("fitting_config", record["config"])
    if job.spec['family'] == "ddm" and "fitting_config" in record:
        geometry = next(iter(prepared.values()))["geometry"]
        with torch.random.fork_rng(devices=[]):
            model = diffusion.build_model(cfg, geometry).to(device).eval()
        restore_best(model, record)
    scores = {}
    for index, (name, parts) in enumerate(tensors.items()):
        data = prepared[name]
        view, condition = condition_view(job, model, cfg, data['geometry'], index)
        pred = predict(
            view,
            parts['validation'],
            16 if job.spec['family'] == 'ddm' else 128,
            condition=condition,
            save_beliefs=False,
        )
        part = data['subsets']['validation']
        scores[name] = evaluate_prediction(pred, part['trials'], data['geometry'], part['sessions'])
    return scores
