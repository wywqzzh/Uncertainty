"""TRAIN/VALIDATION-only fitting of the retained F8-8 fixed-boundary race."""

import argparse
from copy import deepcopy
import hashlib
import json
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

from uncertainty.bayesian_dynamic_decision import BeliefFilter
from uncertainty.bayesian_dynamic_decision.belief import ForgettingBeliefFilter
from uncertainty.bayesian_dynamic_decision.adaptive_race import (
    AdaptiveBoundaryRace, BoundedProbability,
)
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASETS, DATA_DIR, evaluate_model, fit_path, load_dataset, make_tensors, save_result,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import HISTORY_KEYS

DATASET = 'Xixi_mask_bhv-c0.0625_dedup'
OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_race'
SCHEMA = 'bayesian-dynamic-decision-race-simplification-v1'
SCHEMAS = {
    'F8-8': SCHEMA,
    'F8-8-forgetting': 'bayesian-dynamic-decision-forgetting-race-v1',
}


def build_model(config, geometry):
    variant = config['model']['race_variant']
    if variant not in SCHEMAS:
        raise ValueError('Only the retained F8-8 and its belief-forgetting experiment are supported.')
    settings = config['model']['adaptive_race']
    belief_class = ForgettingBeliefFilter if variant == 'F8-8-forgetting' else BeliefFilter
    belief = belief_class(distances=geometry.distances, **config['model']['belief'])
    torch.nn.utils.parametrize.register_parametrization(belief, 'q_near',
        BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    return AdaptiveBoundaryRace(belief, geometry.paths, grid_size=settings['grid_size'],
        max_distance=settings['max_distance'], quadrature_order=settings['quadrature_order'],
        gamma_lambda=config['training']['gamma_lambda'])


def load_model(path, device='cpu'):
    result = joblib.load(path)
    schema = SCHEMAS[result['config']['model']['race_variant']]
    if result['schema_version'] != schema:
        raise ValueError(f'Expected {schema}: {path}')
    geometry = make_geometry(**result['config']['task'])
    model = build_model(result['config'], geometry).to(device)
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in result['state_dict'].items()})
    return model.eval(), geometry, result


def state_copy(model):
    return {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}


def restore_best(model, source):
    """Load fitted parameters while retaining the requested numerical solver."""
    state = model.state_dict()
    device = next(model.parameters()).device
    state.update({key: torch.from_numpy(value).to(device)
                  for key, value in source['state_dict'].items() if not key.startswith('race.')})
    model.load_state_dict(state)


def train_epoch(model, optimizer, batch, mean_length, training, rng):
    model.train()
    norms = []
    order = rng.permutation(len(batch.lengths))
    for start in range(0, len(order), training['batch_size']):
        index = torch.as_tensor(order[start:start + training['batch_size']], device=batch.lengths.device)
        part = batch.select(index)
        optimizer.zero_grad(set_to_none=True)
        fix, stop, choice, _ = model(part.value_indices, part.fixations, part.lengths)
        loss = model.loss(fix, stop, choice, part.fixations, part.lengths, part.choices, mean_length)
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), training['gradient_clip'],
                                                    error_if_nonfinite=True).detach())
        optimizer.step()
        model.belief.project_parameters_()
    return dict(gradient_norm_mean=float(torch.stack(norms).mean()))


def fit(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1234)
    rng = np.random.default_rng(1234)
    dataset = args.dataset
    destination = fit_path(args.output / 'history' / 'data', dataset, 1234)
    if args.resume and destination.exists() and joblib.load(destination).get('evaluation_stage') == 'test_finalized':
        raise ValueError('This candidate has already opened TEST; do not continue model selection on it.')
    if destination.exists() and not args.resume and not args.smoke_test:
        print(f'Existing validation candidate: {destination}', flush=True)
        return destination
    baseline_path = fit_path(DATA_DIR, dataset, 1234)
    baseline = joblib.load(baseline_path)
    continuation = joblib.load(args.continue_from) if args.continue_from else None
    resumed = (torch.load(destination.parent / 'training_state.pt', map_location='cpu', weights_only=False)
               if args.resume else None)
    if resumed:
        config = deepcopy(resumed['result']['config'])
    elif continuation:
        config = deepcopy(continuation.get('fitting_config', continuation['config']))
    else:
        config = deepcopy(baseline['config'])
    start_epoch = continuation['best_epoch'] if continuation else 0
    config['training'].update(max_epochs=start_epoch + 2 if args.smoke_test else args.max_epochs,
        patience=args.patience, validation_interval=1 if args.smoke_test else args.validation_interval)
    if not resumed and not continuation:
        config['model']['adaptive_race'] = dict(grid_size=193, max_distance=40., quadrature_order=48)
        config['model']['race_variant'] = 'F8-8-forgetting' if args.forgetting else 'F8-8'
        if args.forgetting:
            config['model']['belief']['memory_retention'] = .99
    if args.grid_size is not None:
        config['model']['adaptive_race']['grid_size'] = args.grid_size
    if args.quadrature_order is not None:
        config['model']['adaptive_race']['quadrature_order'] = args.quadrature_order
    source_split = continuation['split'] if continuation else baseline['split']
    split = {name: source_split[name] for name in ('train', 'validation')}
    prepared = load_dataset(dataset, config, trial_limit=32 if args.smoke_test else None, split=split)
    values = make_tensors(prepared, config, args.device)
    model = build_model(config, prepared['geometry']).to(args.device)
    if continuation:
        restore_best(model, continuation)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=config['training']['learning_rate'])
    mean_length = float(values['train'].lengths.double().mean())
    experiment = config['model']['race_variant']
    result = dict(schema_version=SCHEMAS[experiment], dataset=dataset, experiment=experiment, fit_seed=1234,
        config=config, split=source_split, history=[], train_mean_length=mean_length,
        parameter_count=sum(p.numel() for p in model.parameters()),
        fitted_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        device=args.device, torch_version=str(torch.__version__), evaluation_stage='validation_only')
    first, elapsed_before, meaningful_epoch, meaningful = 1, 0., 0, np.inf
    best, epoch = np.inf, 0
    if continuation and not resumed:
        metrics = evaluate_model(model, values['validation'], prepared['subsets']['validation'],
                                 prepared['geometry'], config['training']['batch_size'])
        epoch = continuation['best_epoch']
        first = epoch + 1
        best = meaningful = metrics['selection_score']
        meaningful_epoch = epoch
        result.update(best_epoch=epoch, state_dict=state_copy(model), validation=metrics,
            history=deepcopy([row for row in continuation['history'] if row['epoch'] <= epoch]),
            continuation=dict(source=str(args.continue_from.resolve()),
                source_sha256=hashlib.sha256(args.continue_from.read_bytes()).hexdigest(),
                start_epoch=epoch, source_last_epoch=continuation['epochs'],
                additional_epoch_budget=config['training']['max_epochs'] - epoch,
                optimizer='Fresh Adam: saved optimizer belongs to the last, not best, epoch',
                training_solver=config['model']['adaptive_race'].copy(),
                historical_test_exposure=continuation['evaluation_stage'] == 'test_finalized'))
        print(json.dumps(dict(stage='continue_from_best', epoch=epoch, validation=best,
                              optimizer='reset', **model.parameters_summary())), flush=True)
    if resumed:
        state = model.state_dict()
        state.update({k: v.to(args.device) for k, v in resumed['model'].items() if not k.startswith('race.')})
        model.load_state_dict(state)
        optimizer.load_state_dict(resumed['optimizer'])
        rng.bit_generator.state = resumed['numpy_rng']
        torch.set_rng_state(resumed['torch_rng'])
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all(resumed['cuda_rng'])
        result = resumed['result']
        old_solver = result['config']['model']['adaptive_race'].copy()
        result['config'] = config
        epoch = resumed['epoch']
        first, elapsed_before = epoch + 1, resumed['elapsed_seconds']
        meaningful, meaningful_epoch = resumed['meaningful'], resumed['meaningful_epoch']
        if any(old_solver[key] != config['model']['adaptive_race'][key]
               for key in ('grid_size', 'quadrature_order')):
            candidate = build_model(config, prepared['geometry']).to(args.device)
            state = candidate.state_dict()
            state.update({k: torch.from_numpy(v).to(args.device) for k, v in result['state_dict'].items()
                          if not k.startswith('race.')})
            candidate.load_state_dict(state)
            metrics = evaluate_model(candidate, values['validation'], prepared['subsets']['validation'],
                                      prepared['geometry'], config['training']['batch_size'])
            result.update(state_dict=state_copy(candidate), validation=metrics)
            result.setdefault('numerical_changes', []).append(dict(epoch=epoch, previous=old_solver,
                current=config['model']['adaptive_race'].copy(), optimizer_continued=True))
            meaningful, meaningful_epoch = metrics['selection_score'], result['best_epoch']
            torch.set_rng_state(resumed['torch_rng'])
            if args.device == 'cuda':
                torch.cuda.set_rng_state_all(resumed['cuda_rng'])
            del candidate
        best = result['validation']['selection_score']
    if not args.smoke_test:
        destination.parent.mkdir(parents=True, exist_ok=True)
        provenance = dict(fresh_readout_initialization=not bool(continuation or resumed),
            experiment=experiment, config=config,
            hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (baseline_path, prepared['path'])},
            selection='Validation predictive NLL only; no TEST tensors, labels or thresholds used')
        if 'continuation' in result:
            provenance['continuation'] = result['continuation']
        (destination.parent / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    started = perf_counter()
    reason = 'max_epochs'
    for epoch in range(first, config['training']['max_epochs'] + 1):
        tick = perf_counter()
        row = dict(epoch=epoch, **train_epoch(model, optimizer, values['train'], mean_length,
                                            config['training'], rng), **model.parameters_summary())
        evaluate = epoch == 1 or epoch % config['training']['validation_interval'] == 0 or epoch == config['training']['max_epochs']
        if evaluate:
            metrics = evaluate_model(model, values['validation'], prepared['subsets']['validation'],
                                      prepared['geometry'], config['training']['batch_size'])
            row.update({f'validation_{key}': metrics[key] for key in HISTORY_KEYS})
            score = metrics['selection_score']
            if not np.isfinite(score):
                raise FloatingPointError(f'Nonfinite validation score at {epoch}')
            if score < best:
                best = score
                result.update(best_epoch=epoch, state_dict=state_copy(model), validation=metrics)
            threshold = meaningful - abs(meaningful) * config['training']['relative_improvement']
            if not np.isfinite(meaningful) or score < threshold:
                meaningful, meaningful_epoch = score, epoch
        row['seconds'] = perf_counter() - tick
        result['history'].append(row)
        elapsed = elapsed_before + perf_counter() - started
        if epoch == 1 or epoch % 10 == 0:
            print(json.dumps(dict(experiment=experiment, epoch=epoch, best_epoch=result['best_epoch'],
                best_validation=best, terminal=result['validation']['terminal_stop_top1'],
                fixation=result['validation']['fixation_top1'], choice=result['validation']['choice_top1'],
                seconds=row['seconds'], elapsed=elapsed, **model.parameters_summary())), flush=True)
        if evaluate and not args.smoke_test:
            result.update(epochs=epoch, fit_seconds=elapsed, stop_reason='running')
            save_result(destination.with_suffix('.progress.joblib'), result)
            torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                result=result, numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if args.device == 'cuda' else None,
                elapsed_seconds=elapsed, meaningful=meaningful, meaningful_epoch=meaningful_epoch),
                destination.parent / 'training_state.pt')
        if epoch - meaningful_epoch >= config['training']['patience']:
            reason = 'patience'
            break
        if (destination.parent / 'STOP').exists():
            reason = 'requested'
            break
    result.update(epochs=epoch, fit_seconds=elapsed_before + perf_counter() - started, stop_reason=reason)
    if not args.smoke_test:
        save_result(destination, result)
        destination.with_suffix('.progress.joblib').unlink(missing_ok=True)
    print(json.dumps(dict(experiment=experiment, epochs=epoch, best_epoch=result['best_epoch'],
        validation=best, terminal=result['validation']['terminal_stop_top1'],
        parameters=result['parameter_count'], fitted_parameters=result['fitted_parameter_count'],
        smoke=args.smoke_test, stage='validation_only')), flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default=DATASET)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--forgetting', action='store_true',
                        help='Fresh F8-8 fit with one learned node-memory retention parameter.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1595)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--grid-size', type=int)
    parser.add_argument('--quadrature-order', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--continue-from', type=Path,
                        help='Start a separate experiment from saved best parameters, resetting Adam.')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.resume and args.continue_from:
        parser.error('--resume and --continue-from are mutually exclusive')
    if args.continue_from and not args.output:
        parser.error('--continue-from requires a separate --output directory')
    if args.forgetting and (not args.output or args.output.resolve() == OUTPUT):
        parser.error('--forgetting requires a separate --output directory')
    if args.forgetting and (args.resume or args.continue_from):
        parser.error('--forgetting starts fresh; resume/continue uses the saved model configuration')
    if args.output is None:
        args.output = OUTPUT
    fit(args)


if __name__ == '__main__':
    main()
