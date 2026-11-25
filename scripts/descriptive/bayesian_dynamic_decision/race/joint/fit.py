"""Fit one shared F8-8 to five conditions, without evaluating TEST."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, fit_path, save_result
from scripts.descriptive.bayesian_dynamic_decision.race.common import state_copy
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    GROUPS, OUTPUT, build_model, checkpoint_path, evaluate_conditions, initial_record, prepare_conditions,
)


def balanced_indices(sizes, batch_size, rng):
    """Equal condition batches; reshuffle smaller conditions after each pass."""
    steps = math.ceil(max(sizes) / batch_size)
    count = steps * batch_size
    orders = []
    for size in sizes:
        orders.append(np.concatenate([rng.permutation(size) for _ in range(math.ceil(count / size))])[:count])
    for start in range(0, count, batch_size):
        yield [order[start:start + batch_size] for order in orders]


def train_epoch(model, optimizer, batches, mean_lengths, training, rng):
    model.train()
    names = list(batches)
    sizes = [len(batches[name].lengths) for name in names]
    losses, norms = [], []
    for indices in balanced_indices(sizes, training['batch_size'], rng):
        optimizer.zero_grad(set_to_none=True)
        objective = 0.
        for condition, (dataset, index) in enumerate(zip(names, indices)):
            batch = batches[dataset]
            part = batch.select(torch.as_tensor(index, device=batch.lengths.device))
            fixation, stop, choice, _ = model(part.value_indices, part.fixations, part.lengths, condition)
            loss = model.loss(fixation, stop, choice, part.fixations, part.lengths,
                              part.choices, mean_lengths[dataset]) / len(names)
            loss.backward()  # Free each condition's graph before processing the next.
            objective += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        model.belief.project_parameters_()
        losses.append(objective)
        norms.append(float(norm))
    return dict(train_objective=float(np.mean(losses)), gradient_norm_mean=float(np.mean(norms)),
                optimizer_steps=len(losses))


def save_training_state(path, model, optimizer, record, rng, meaningful, meaningful_epoch):
    temporary = path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), result=record,
                    numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    meaningful=meaningful, meaningful_epoch=meaningful_epoch,
                    cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None), temporary)
    temporary.replace(path)


def fit(args, *, create_record=initial_record, model_factory=build_model, evaluator=evaluate_conditions,
        destination=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)
    destination = Path(destination) if destination is not None else checkpoint_path(args.output, args.group, args.forgetting)
    progress = destination.with_suffix('.progress.joblib')
    state_path = destination.parent / 'training_state.pt'
    if (destination.exists() or progress.exists()) and not args.resume and not args.smoke_test:
        raise FileExistsError(f'Existing run: {destination.parent}; use --resume or a new --output.')
    if args.resume and destination.exists():
        if joblib.load(destination)['evaluation_stage'] == 'test_finalized':
            raise ValueError('TEST has been opened; this model cannot re-enter training.')
    resumed = torch.load(state_path, map_location='cpu', weights_only=False) if args.resume else None
    record = resumed['result'] if resumed else create_record(args.group, args.forgetting)
    config = record['config']
    config['training'].update(max_epochs=2 if args.smoke_test else args.max_epochs,
        patience=args.patience, validation_interval=1 if args.smoke_test else args.validation_interval)
    training = config['training']
    prepared, values = prepare_conditions(record, ('train', 'validation'), args.device,
                                          trial_limit=8 if args.smoke_test else None)
    geometry = next(iter(prepared.values()))['geometry']
    model = model_factory(config, geometry).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training['learning_rate'])
    batches = {name: subsets['train'] for name, subsets in values.items()}
    means = {name: float(batch.lengths.double().mean()) for name, batch in batches.items()}
    record.update(train_mean_length=means, parameter_count=sum(p.numel() for p in model.parameters()),
                  device=args.device, torch_version=str(torch.__version__))
    first, elapsed_before, best, meaningful, meaningful_epoch = 1, 0., np.inf, np.inf, 0
    if resumed:
        model.load_state_dict(resumed['model'])
        optimizer.load_state_dict(resumed['optimizer'])
        rng.bit_generator.state = resumed['numpy_rng']
        torch.set_rng_state(resumed['torch_rng'])
        if args.device.startswith('cuda'):
            torch.cuda.set_rng_state_all(resumed['cuda_rng'])
        first, elapsed_before = record['epochs'] + 1, record['fit_seconds']
        best = record['validation']['mean']['selection_score']
        meaningful, meaningful_epoch = resumed['meaningful'], resumed['meaningful_epoch']
    if not args.smoke_test and not resumed:
        inputs = [item['path'] for item in prepared.values()]
        inputs += [fit_path(DATA_DIR, name) for name in prepared]
        record['provenance'] = dict(fresh_initialization=True,
            sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
            condition_weight='equal; each optimizer step averages all condition batches',
            selection='Mean condition validation predictive NLL; TEST not evaluated')
    tick = perf_counter()
    reason = 'max_epochs'
    # Each joint update uses 128 trials/condition. Smoke uses eight, without saving artifacts.
    epoch_training = dict(training, batch_size=8) if args.smoke_test else training
    epoch = first - 1
    for epoch in range(first, training['max_epochs'] + 1):
        start = perf_counter()
        row = dict(epoch=epoch, **train_epoch(model, optimizer, batches, means, epoch_training, rng),
                   **model.parameters_summary())
        evaluate = epoch == 1 or epoch % training['validation_interval'] == 0 or epoch == training['max_epochs']
        if evaluate:
            metrics = evaluator(model, config, prepared, values, 'validation')
            score = metrics['mean']['selection_score']
            if not np.isfinite(score):
                raise FloatingPointError(f'Nonfinite validation NLL at epoch {epoch}')
            row['validation'] = metrics['mean']
            row['condition_validation'] = {name: part['selection_score'] for name, part in metrics['conditions'].items()}
            if score < best:
                best = score
                record.update(best_epoch=epoch, state_dict=state_copy(model), validation=metrics)
            threshold = meaningful - abs(meaningful) * training['relative_improvement']
            if not np.isfinite(meaningful) or score < threshold:
                meaningful, meaningful_epoch = score, epoch
        row['seconds'] = perf_counter() - start
        record['history'].append(row)
        record.update(epochs=epoch, fit_seconds=elapsed_before + perf_counter() - tick, stop_reason='running')
        if evaluate:
            print(json.dumps(dict(group=args.group, epoch=epoch, best_epoch=record['best_epoch'],
                best_validation=best, seconds=row['seconds'], **row['validation'], **model.parameters_summary())), flush=True)
            if not args.smoke_test:
                save_result(progress, record)
                save_training_state(state_path, model, optimizer, record, rng, meaningful, meaningful_epoch)
        if epoch - meaningful_epoch >= training['patience']:
            reason = 'patience'
            break
        if (destination.parent / 'STOP').exists():
            reason = 'requested'
            break
    record['stop_reason'] = reason
    if not args.smoke_test:
        save_training_state(state_path, model, optimizer, record, rng, meaningful, meaningful_epoch)
        save_result(destination, record)
        progress.unlink(missing_ok=True)
    print(json.dumps(dict(group=args.group, epochs=epoch, parameters=record['parameter_count'],
                          best_validation=best, smoke=args.smoke_test, stage=record['evaluation_stage'])), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument('--forgetting', action='store_true', default=True, help='Retained model (always enabled).')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.resume and args.smoke_test:
        parser.error('--resume cannot be used for a smoke test')
    fit(args)


if __name__ == '__main__':
    main()
