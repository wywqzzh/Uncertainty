"""Condition-balanced optimization for joint diffusion fits."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

from uncertainty.config import settings
from uncertainty.data.datasets import (
    SPLIT_MANIFEST,
    balanced_indices,
    baseline_record,
    prepare_conditions,
)
from uncertainty.data.splits import input_hashes
from uncertainty.evaluation.metrics import METRICS
from uncertainty.evaluation.prediction import evaluate_model
from uncertainty.models.bayesian import joint_loss
from uncertainty.models.diffusion import build_model, condition_snapshot
from uncertainty.paths import ROOT
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import (
    deterministic_fit,
    guard_training,
    load_weights,
    record_best,
    restore_training_state,
    resume_path,
    save_result,
    save_training_state,
)

SCHEMA = 'bayesian-dynamic-decision-joint-contrast-race-v1'


def initial_record(group, forgetting):
    if not forgetting:
        raise ValueError('Only the forgetting DDM is retained.')
    record = baseline_record(group)
    config = record['config']
    config['model']['race_variant'] = 'F8-8-forgetting'
    config['model']['adaptive_race'] = settings('models/diffusion')
    record['schema_version'] = SCHEMA
    return record


def load_model(path, device='cpu'):
    record = joblib.load(path)
    if record['schema_version'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}: {path}')
    geometry = make_geometry(**record['config']['task'])
    model = build_model(record['config'], geometry)
    load_weights(model, record)
    model.to(device)
    return model.eval(), geometry, record


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        data = prepared[dataset]
        snapshot = condition_snapshot(model, config, data['geometry'], condition)
        metrics[dataset] = evaluate_model(
            snapshot,
            tensors[dataset][subset],
            data['subsets'][subset],
            data['geometry'],
            config['training']['batch_size'],
        )
    mean = {key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS}
    return dict(mean=mean, conditions=metrics)


def train_epoch(model, optimizer, batches, mean_lengths, training, rng):
    model.train()
    names = list(batches)
    sizes = [len(batches[name].lengths) for name in names]
    losses, norms = [], []
    for indices in balanced_indices(sizes, training['batch_size'], rng):
        optimizer.zero_grad(set_to_none=True)
        objective = 0.0
        for condition, (dataset, index) in enumerate(zip(names, indices)):
            batch = batches[dataset]
            part = batch.select(torch.as_tensor(index, device=batch.lengths.device))
            outputs = model(part.value_indices, part.fixations, part.lengths, condition)
            loss = joint_loss(model, outputs, part, mean_lengths[dataset]) / len(names)
            loss.backward()  # Free each condition's graph before processing the next.
            objective += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), training['gradient_clip'], error_if_nonfinite=True
        )
        optimizer.step()
        model.belief.project_parameters_()
        losses.append(objective)
        norms.append(float(norm))
    return dict(
        train_objective=float(np.mean(losses)),
        gradient_norm_mean=float(np.mean(norms)),
        optimizer_steps=len(losses),
    )


def _validate_epoch(model, record, prepared, values, row):
    epoch = row["epoch"]
    metrics = evaluate_conditions(model, record['config'], prepared, values, 'validation')
    score = metrics['mean']['selection_score']
    if not np.isfinite(score):
        raise FloatingPointError(f'Nonfinite validation NLL at epoch {epoch}')
    row['validation'] = metrics['mean']
    row['condition_validation'] = {
        name: part['selection_score'] for name, part in metrics['conditions'].items()
    }
    if 'validation' not in record or score < record['validation']['mean']['selection_score']:
        record_best(record, model, epoch, metrics)
    return score


def _report_validation(group, record, row, model):
    print(
        json.dumps(
            dict(
                group=group,
                epoch=row['epoch'],
                best_epoch=record['best_epoch'],
                best_validation=record['validation']['mean']['selection_score'],
                seconds=row['seconds'],
                **row['validation'],
                **model.parameters_summary(),
            )
        ),
        flush=True,
    )


@deterministic_fit
def fit(
    *,
    group,
    device,
    max_epochs,
    patience,
    validation_interval,
    destination,
    resume=False,
    smoke_test=False,
):
    torch.set_num_threads(1)
    destination = Path(destination)
    state_path = resume_path(destination, 'joint')
    if not smoke_test:
        guard_training(destination, state_path, resume=resume)
    record = initial_record(group, True)
    torch.manual_seed(record['fit_seed'])
    config = record['config']
    config['training'].update(
        max_epochs=2 if smoke_test else max_epochs,
        patience=patience,
        validation_interval=1 if smoke_test else validation_interval,
    )
    prepared, values = prepare_conditions(
        record, ('train', 'validation'), device, trial_limit=8 if smoke_test else None
    )
    geometry = next(iter(prepared.values()))['geometry']
    model = build_model(config, geometry).to(device)
    record.update(
        parameter_count=sum(p.numel() for p in model.parameters()),
        device=device,
        torch_version=str(torch.__version__),
    )
    if not smoke_test:
        record["input_sha256"] = input_hashes(prepared)
    if not smoke_test and not resume:
        inputs = [item['path'] for item in prepared.values()]
        inputs.append(SPLIT_MANIFEST)
        record['provenance'] = dict(
            fresh_initialization=True,
            sha256={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
            },
            condition_weight='equal; each optimizer step averages all condition batches',
            selection='Mean condition validation predictive NLL; TEST not evaluated',
        )
    record = _run_epochs(model, record, prepared, values, destination, resume=resume, smoke=smoke_test)
    print(
        json.dumps(
            dict(
                group=group,
                epochs=record["epochs"],
                parameters=record["parameter_count"],
                best_validation=record["validation"]["mean"]["selection_score"],
                smoke=smoke_test,
                stage=record["evaluation_stage"],
            )
        ),
        flush=True,
    )
    return record


def _run_epochs(model, record, prepared, values, destination, *, resume, smoke):
    config = record["config"]
    training = config["training"]
    progress = destination.with_suffix(".progress.joblib")
    state_path = resume_path(destination, "joint")
    rng = np.random.default_rng(record["fit_seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    batches = {name: subsets["train"] for name, subsets in values.items()}
    means = {name: float(batch.lengths.double().mean()) for name, batch in batches.items()}
    record["train_mean_length"] = means
    meaningful, meaningful_epoch = np.inf, 0
    if resume:
        record, meaningful, meaningful_epoch = restore_training_state(
            state_path, record, model, optimizer, rng
        )

    epoch = record.get("epochs", 0)
    elapsed_before = record.get("fit_seconds", 0.0)
    tick = perf_counter()
    reason = 'max_epochs'
    # Each joint update uses 128 trials/condition. Smoke uses eight, without saving artifacts.
    epoch_training = dict(training, batch_size=8) if smoke else training
    while epoch < training['max_epochs'] and epoch - meaningful_epoch < training['patience']:
        epoch += 1
        start = perf_counter()
        row = dict(
            epoch=epoch,
            **train_epoch(model, optimizer, batches, means, epoch_training, rng),
            **model.parameters_summary(),
        )
        evaluate = (
            epoch == 1
            or epoch % training['validation_interval'] == 0
            or epoch == training['max_epochs']
        )
        if evaluate:
            score = _validate_epoch(model, record, prepared, values, row)
            # 选轮接受任何改善，只有相对改善达到阈值才重置早停计数。
            threshold = meaningful - abs(meaningful) * training['relative_improvement']
            if not np.isfinite(meaningful) or score < threshold:
                meaningful, meaningful_epoch = score, epoch
        row['seconds'] = perf_counter() - start
        record['history'].append(row)
        record.update(
            epochs=epoch, fit_seconds=elapsed_before + perf_counter() - tick, stop_reason='running'
        )
        if evaluate:
            _report_validation(record["group"], record, row, model)
            if not smoke:
                save_training_state(
                    state_path, model, optimizer, record, rng, meaningful, meaningful_epoch
                )
                save_result(progress, record)
        if (
            not smoke
            and epoch < training['max_epochs']
            and (destination.parent / 'STOP').exists()
        ):
            reason = 'requested'
            break
    if epoch - meaningful_epoch >= training['patience']:
        reason = 'patience'
    record['stop_reason'] = reason
    if not smoke:
        save_training_state(state_path, model, optimizer, record, rng, meaningful, meaningful_epoch)
        save_result(destination, record)
        progress.unlink(missing_ok=True)
    return record
