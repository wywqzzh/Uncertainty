"""Predict from observed fixation histories and replay validation scores."""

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
    """Return the reference models’ saved prediction format, optionally with beliefs."""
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


def evaluate_model(model, tensors: TrialTensors, part: dict, geometry, batch_size: int, *, condition=None) -> dict:
    """Score reference fits without copying full belief sequences to the CPU."""
    prediction = predict(model, tensors, batch_size, condition=condition, save_beliefs=False)
    return evaluate_prediction(prediction, part["trials"], geometry, part["sessions"])


@torch.no_grad()
def replay(model, data, condition, seeds, draws):
    """合并独立感知链后按观测历史预测。四个字段均为输入设备上的张量。"""
    device = data.fixations.device
    if model.method == "expected":
        seeds, draws = seeds[:1], 1
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    b, t = data.fixations.shape
    fx = torch.full((b, t, 14), -math.log(14.0), dtype=torch.float64, device=device)
    choice = fx.new_empty(b, 8)
    ess = fx.new_empty(b)
    stop = fx.new_full((b, t + 1, 2), -math.log(2.0))
    result = {
        "fixation_log_probabilities": fx,
        "choice_log_probabilities": choice,
        "ess": ess,
        "stop_log_probabilities": stop,
    }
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
            fx[ix, :length] = pred["fixation_log_probabilities"]
            choice[ix] = pred["choice_log_probabilities"]
            ess[ix] = pred["ess"]
            stop[ix, : length + 1] = pred["stop_log_probabilities"]
    active = torch.arange(t, device=device)[None, :] < data.lengths[:, None]
    fx.masked_fill_(~active[..., None], -math.log(14.0))
    stop[:, 1:].masked_fill_(~active[..., None], -math.log(2.0))
    return result


def evaluate(model, prepared, tensors, record, *, final=False):
    train = record['config']['training']
    rows, predictions = {}, {}
    for j, (name, parts) in enumerate(tensors.items()):
        trials = prepared[name]['subsets']['validation']['trials']
        d = parts['validation']
        seeds = record['replay_seeds'][name] if final else [record['selection_seed'] + j]
        draws = train['final_draws'] if final else train['selection_draws']
        pred = replay(model, d, j, seeds, draws)
        # 注视使用 NumPy 稳定排序，选择与停止在原设备上归约，保持原始选轮精度。
        fixation = pred["fixation_log_probabilities"].cpu().numpy()
        choice = pred["choice_log_probabilities"]
        stop = pred["stop_log_probabilities"]
        rows[name] = score_predictions(fixation, choice, stop, trials, d.choices, d.lengths)
        if final:
            predictions[name] = dict(
                trial_ids=trials.trial_ids,
                fixation_log_probabilities=fixation,
                choice_log_probabilities=choice.cpu().numpy(),
                choice=d.choices.cpu().numpy(),
                ess=pred["ess"].cpu().numpy(),
                stop_log_probabilities=stop.cpu().numpy(),
                lengths=d.lengths.cpu().numpy(),
            )
    mean = {k: float(np.mean([row[k] for row in rows.values()])) for k in next(iter(rows.values()))}
    if not np.isfinite(mean['score']):
        raise FloatingPointError(mean)
    return mean, rows, predictions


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
        scores[name] = evaluate_model(
            view,
            parts['validation'],
            data['subsets']['validation'],
            data['geometry'],
            16 if job.spec['family'] == 'ddm' else 128,
            condition=condition,
        )
    return scores
