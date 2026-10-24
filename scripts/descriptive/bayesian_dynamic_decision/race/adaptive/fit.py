"""TRAIN/VALIDATION-only fitting of continuous belief-dependent race bounds."""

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
from uncertainty.bayesian_dynamic_decision.adaptive_race import AdaptiveBoundaryRace, BoundedProbability
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATA_DIR, evaluate_model, fit_path, load_dataset, make_tensors, save_result,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import HISTORY_KEYS

DATASET = 'Xixi_mask_bhv-c0.0625_dedup'
OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_race_adaptive_boundary'
SCHEMA = 'bayesian-dynamic-decision-adaptive-boundary-race-v1'


def build_model(config, geometry):
    settings = config['model']['adaptive_race']
    belief = BeliefFilter(distances=geometry.distances, **config['model']['belief'])
    torch.nn.utils.parametrize.register_parametrization(belief, 'q_near',
        BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    return AdaptiveBoundaryRace(belief, geometry.paths, grid_size=settings['grid_size'],
        max_distance=settings['max_distance'], quadrature_order=settings['quadrature_order'],
        gamma_lambda=config['training']['gamma_lambda'])


def load_model(path, device='cpu'):
    result = joblib.load(path)
    if result['schema_version'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}: {path}')
    geometry = make_geometry(**result['config']['task'])
    model = build_model(result['config'], geometry).to(device)
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in result['state_dict'].items()})
    return model.eval(), geometry, result


def state_copy(model):
    return {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}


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
    destination = fit_path(args.output / 'history' / 'data', DATASET, 1234)
    if args.resume and destination.exists() and joblib.load(destination).get('evaluation_stage') == 'test_finalized':
        raise ValueError('This candidate has already opened TEST; do not continue model selection on it.')
    if destination.exists() and not args.resume and not args.smoke_test:
        print(f'Existing validation candidate: {destination}', flush=True)
        return destination
    baseline_path = fit_path(DATA_DIR, DATASET, 1234)
    baseline = joblib.load(baseline_path)
    resumed = (torch.load(destination.parent / 'training_state.pt', map_location='cpu', weights_only=False)
               if args.resume else None)
    config = deepcopy(resumed['result']['config'] if resumed else baseline['config'])
    config['training'].update(max_epochs=2 if args.smoke_test else args.max_epochs,
        patience=args.patience, validation_interval=1 if args.smoke_test else args.validation_interval)
    if not resumed:
        config['model']['adaptive_race'] = dict(grid_size=193, max_distance=40., quadrature_order=48)
    if args.grid_size is not None:
        config['model']['adaptive_race']['grid_size'] = args.grid_size
    if args.quadrature_order is not None:
        config['model']['adaptive_race']['quadrature_order'] = args.quadrature_order
    split = {name: baseline['split'][name] for name in ('train', 'validation')}
    prepared = load_dataset(DATASET, config, trial_limit=32 if args.smoke_test else None, split=split)
    values = make_tensors(prepared, config, args.device)
    model = build_model(config, prepared['geometry']).to(args.device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=config['training']['learning_rate'])
    mean_length = float(values['train'].lengths.double().mean())
    result = dict(schema_version=SCHEMA, dataset=DATASET, experiment='history', fit_seed=1234,
        config=config, split=baseline['split'], history=[], train_mean_length=mean_length,
        parameter_count=sum(p.numel() for p in model.parameters()),
        fitted_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        device=args.device, torch_version=str(torch.__version__), evaluation_stage='validation_only')
    first, elapsed_before, meaningful_epoch, meaningful = 1, 0., 0, np.inf
    best, epoch = np.inf, 0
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
        provenance = dict(fresh_readout_initialization=True, experiment='history', config=config,
            hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (baseline_path, prepared['path'])},
            selection='Validation predictive NLL only; no TEST tensors, labels or thresholds used')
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
            print(json.dumps(dict(experiment='history', epoch=epoch, best_epoch=result['best_epoch'],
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
    print(json.dumps(dict(experiment='history', epochs=epoch, best_epoch=result['best_epoch'],
        validation=best, terminal=result['validation']['terminal_stop_top1'],
        parameters=result['parameter_count'], fitted_parameters=result['fitted_parameter_count'],
        smoke=args.smoke_test, stage='validation_only')), flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--grid-size', type=int)
    parser.add_argument('--quadrature-order', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    fit(parser.parse_args())


if __name__ == '__main__':
    main()
