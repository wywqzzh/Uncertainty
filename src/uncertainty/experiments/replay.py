"""Validation-only replay of registered checkpoints with the original inference rules."""

import joblib
import numpy as np
import torch

from uncertainty.data.datasets import validation_inputs
from uncertainty.evaluation.metrics import evaluate_prediction
from uncertainty.evaluation.prediction import predict
from uncertainty.evaluation.validation import evaluate
from uncertainty.models.race_snapshot import restore_best
from uncertainty.paths import FITS
from uncertainty.simulation.bayesian import simulate_batch
from uncertainty.simulation.diffusion import simulate_adaptive_race
from uncertainty.simulation.paired import simulate

from . import diffusion
from .integrity import state_digest
from .jobs import validate_record
from .paired import load_weights


def load_job(job, device="cpu", root=None):
    path = job.archive if root is None else job.path(root)
    record = joblib.load(path)
    limit = None if root is None else record["config"]["training"]["max_epochs"]
    model = validate_record(job, record, epochs=limit, check_data=root is not None or job.spec.root == FITS)
    load_weights(model, record)
    return model.to(device).eval(), record


def stored_scores(job, record):
    if job.spec.family == "paired":
        return record["final_by_condition"]
    if job.spec.family == "baseline":
        return {record["dataset"]: record["validation"]}
    return record["validation"]["conditions"]


def condition_view(job, model, cfg, geometry, index):
    if job.spec.family == "ddm":
        return diffusion.condition_snapshot(model, cfg, geometry, index), None
    return model, None if job.spec.family == "baseline" else index


@torch.no_grad()
def replay_scores(job, model, record, device, limit=None):
    prepared, tensors = validation_inputs(record, device, limit=limit)
    if job.spec.family == "paired":
        return evaluate(model, prepared, tensors, record, final=True)[1]
    # The DDM audit can refine its grid after epoch selection. Replay the
    # selection scores on the fitting grid, but keep the audited grid for draws.
    cfg = record.get("fitting_config", record["config"])
    if job.spec.family == "ddm" and "fitting_config" in record:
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
            16 if job.spec.family == 'ddm' else 128,
            condition=condition,
            save_beliefs=False,
        )
        part = data['subsets']['validation']
        scores[name] = evaluate_prediction(pred, part['trials'], data['geometry'], part['sessions'])
    return scores


def verify_legacy(job, replay, device):
    model, record = load_job(job, device if replay else 'cpu')
    if replay:
        scores = replay_scores(job, model, record, device)
    else:
        prepared, _ = validation_inputs(record, 'cpu')
    count = 0
    for name, saved in stored_scores(job, record).items():
        if replay:
            actual = scores[name]
            for key in (
                'fixation_top1',
                'fixation_top2',
                'stop_top1',
                'terminal_stop_top1',
                'choice_top1',
                'choice_top2',
                'selection_score',
                'trial_fixation_nll',
                'trial_stop_nll',
                'trial_choice_nll',
            ):
                np.testing.assert_allclose(
                    actual[key], saved[key], rtol=1e-9, atol=1e-10, err_msg=f"{name} {key}"
                )
            ids = actual['trial_ids']
        else:
            ids = prepared[name]['subsets']['validation']['trials'].trial_ids
        np.testing.assert_array_equal(ids, saved['trial_ids'])
        count += len(ids)
    return count


@torch.no_grad()
def simulate_validation(job, model, record, device, *, seed, cap, limit=None):
    """One independent simulated trajectory per validation layout, in recorded order."""
    if cap < 1:
        raise ValueError("Expected a positive fixation cap")
    prepared, tensors = validation_inputs(record, device, limit=limit)
    digest = state_digest(record["state_dict"])
    for index, (name, parts) in enumerate(tensors.items()):
        item = prepared[name]
        view, condition = condition_view(job, model, record["config"], item['geometry'], index)
        values = parts['validation'].value_indices
        if job.spec.family == "paired":
            draw = simulate(view, values, condition, seed, cap)
            result = {k: v.cpu().numpy() for k, v in draw.items()}
        else:
            if job.spec.family == "ddm":
                draw = simulate_adaptive_race(view, values, max_fixations=cap, seed=seed)
            else:
                draw = simulate_batch(view, values, max_fixations=cap, seed=seed, condition=condition)
            result = dict(
                choice=draw.choices,
                lengths=draw.lengths,
                fixations=draw.fixations,
                truncated=draw.truncated,
            )
        yield name, dict(
            result,
            trial_ids=item['subsets']['validation']['trials'].trial_ids,
            seed=seed,
            cap=cap,
            state_sha256=digest,
            model_id=job.number,
        )
