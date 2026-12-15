"""Condition-balanced optimization shared by DDM and confirmation models."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from uncertainty.data.datasets import SPLIT_MANIFEST, prepare_conditions
from uncertainty.data.splits import input_hashes
from uncertainty.experiments.artifacts import save_result, state_copy
from uncertainty.experiments.integrity import state_digest
from uncertainty.paths import ROOT
from uncertainty.training.batching import balanced_indices

from .checkpoint import guard_training, restore_training_state, resume_path, save_training_state
from .runtime import deterministic_fit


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
            fixation, stop, choice, _ = model(
                part.value_indices, part.fixations, part.lengths, condition
            )
            loss = model.loss(
                fixation, stop, choice, part.fixations, part.lengths, part.choices, mean_lengths[dataset]
            ) / len(names)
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


@deterministic_fit
def fit(args, *, create_record, model_factory, evaluator, destination):
    torch.set_num_threads(1)
    destination = Path(destination)
    progress = destination.with_suffix('.progress.joblib')
    state_path = resume_path(destination, 'joint')
    if not args.smoke_test:
        guard_training(destination, state_path, resume=args.resume)
    record = create_record(args.group, args.forgetting)
    torch.manual_seed(record['fit_seed'])
    rng = np.random.default_rng(record['fit_seed'])
    config = record['config']
    config['training'].update(
        max_epochs=2 if args.smoke_test else args.max_epochs,
        patience=args.patience,
        validation_interval=1 if args.smoke_test else args.validation_interval,
    )
    training = config['training']
    prepared, values = prepare_conditions(
        record, ('train', 'validation'), args.device, trial_limit=8 if args.smoke_test else None
    )
    geometry = next(iter(prepared.values()))['geometry']
    model = model_factory(config, geometry).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training['learning_rate'])
    batches = {name: subsets['train'] for name, subsets in values.items()}
    means = {name: float(batch.lengths.double().mean()) for name, batch in batches.items()}
    record.update(
        train_mean_length=means,
        parameter_count=sum(p.numel() for p in model.parameters()),
        device=args.device,
        torch_version=str(torch.__version__),
    )
    first, elapsed_before, best, meaningful, meaningful_epoch = 1, 0.0, np.inf, np.inf, 0
    if not args.smoke_test:
        record["input_sha256"] = input_hashes(prepared)
    if args.resume:
        record, meaningful, meaningful_epoch = restore_training_state(
            state_path, record, model, optimizer, rng
        )
        first, elapsed_before = record['epochs'] + 1, record['fit_seconds']
        best = record['validation']['mean']['selection_score']
    elif not args.smoke_test:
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
    tick = perf_counter()
    reason = 'max_epochs'
    if args.resume and first - 1 - meaningful_epoch >= training['patience']:
        reason = 'patience'
    # Each joint update uses 128 trials/condition. Smoke uses eight, without saving artifacts.
    epoch_training = dict(training, batch_size=8) if args.smoke_test else training
    epoch = first - 1
    end = first if reason == 'patience' else training['max_epochs'] + 1
    for epoch in range(first, end):
        start = perf_counter()
        row = dict(
            epoch=epoch,
            **train_epoch(model, optimizer, batches, means, epoch_training, rng),
            **model.parameters_summary(),
        )
        evaluate = (
            epoch == 1 or epoch % training['validation_interval'] == 0 or epoch == training['max_epochs']
        )
        if evaluate:
            metrics = evaluator(model, config, prepared, values, 'validation')
            score = metrics['mean']['selection_score']
            if not np.isfinite(score):
                raise FloatingPointError(f'Nonfinite validation NLL at epoch {epoch}')
            row['validation'] = metrics['mean']
            row['condition_validation'] = {
                name: part['selection_score'] for name, part in metrics['conditions'].items()
            }
            if score < best:
                best = score
                record.update(best_epoch=epoch, state_dict=state_copy(model), validation=metrics)
                record["state_sha256"] = state_digest(record["state_dict"])
            threshold = meaningful - abs(meaningful) * training['relative_improvement']
            if not np.isfinite(meaningful) or score < threshold:
                meaningful, meaningful_epoch = score, epoch
        row['seconds'] = perf_counter() - start
        record['history'].append(row)
        record.update(
            epochs=epoch, fit_seconds=elapsed_before + perf_counter() - tick, stop_reason='running'
        )
        if evaluate:
            print(
                json.dumps(
                    dict(
                        group=args.group,
                        epoch=epoch,
                        best_epoch=record['best_epoch'],
                        best_validation=best,
                        seconds=row['seconds'],
                        **row['validation'],
                        **model.parameters_summary(),
                    )
                ),
                flush=True,
            )
            if not args.smoke_test:
                save_training_state(
                    state_path, model, optimizer, record, rng, meaningful, meaningful_epoch
                )
                save_result(progress, record)
        if epoch - meaningful_epoch >= training['patience']:
            reason = 'patience'
            break
        if (
            not args.smoke_test
            and epoch < training['max_epochs']
            and (destination.parent / 'STOP').exists()
        ):
            reason = 'requested'
            break
    record['stop_reason'] = reason
    if not args.smoke_test:
        save_training_state(state_path, model, optimizer, record, rng, meaningful, meaningful_epoch)
        save_result(destination, record)
        progress.unlink(missing_ok=True)
    print(
        json.dumps(
            dict(
                group=args.group,
                epochs=epoch,
                parameters=record['parameter_count'],
                best_validation=best,
                smoke=args.smoke_test,
                stage=record['evaluation_stage'],
            )
        ),
        flush=True,
    )
    return record
