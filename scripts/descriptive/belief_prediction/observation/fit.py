#!/usr/bin/env python
"""Joint observation/readout fitting on A, with selection on V and no D access.

R1--R3 retain the source's A-only columns/interaction center throughout fitting,
finite-difference probes, and evaluation; these statistics are not refitted as
observations change. Lambda is the frozen stage-1 choice (zero for R0).
R5 uses CPU float64 torch derivatives with full-batch SciPy L-BFGS-B, not the
stage-1 Adam loop. Only observation parameters are finite-differenced.
The first seed nests the frozen source; other starts use a fixed 100-point LHS.
"""

import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import multiprocessing
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
import yaml

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.readout.fit import metrics
from scripts.descriptive.belief_prediction.readout.evaluate import predict as readout_predict
from uncertainty.benchmarks import belief_readout as br
from uncertainty.categorical import CategoricalParams
from uncertainty.categorical.observation_variants import replay_beliefs

STAGE = '03_observation'
READOUTS = ('R0', 'R1', 'R2', 'R3', 'R5')
OBSERVATION_NAMES = ('q_near', 'a_far', 'gamma')
VARIANTS = {'O0': (None, 1., None), 'Oc': ('eta_c', 1., (0., 1.)),
            'Op': ('eta_p', 1., (0., 1.)), 'Oconf': ('eta_conf', 0., (0., 1.)),
            'Orep': ('rho', 0., (0., 10.))}
NETWORK_KEYS = ('0.weight', '0.bias', '2.weight', '2.bias')


def model_name(readout, variant):
    return f'{readout}-{variant}'


def load_sources(study, fold, readout, source_readout_stage='01_readout', source_baseline_stage='00_baseline'):
    stage = source_baseline_stage if readout == 'R0' else source_readout_stage
    # Confirmation stages select policy checkpoints; their belief anchor is unchanged.
    anchor = common.load_selected(study, '00_baseline', 'anchor', fold)
    source = common.load_selected(study, stage, readout, fold)
    if (source['model'] != readout or source['fold'] != fold or source['study'] != study
            or anchor['model'] != 'anchor' or anchor['fold'] != fold or anchor['study'] != study):
        raise ValueError('Frozen source/anchor identity mismatch.')
    references = dict(source_stage=stage, source_readout_stage=source_readout_stage,
                      source_baseline_stage=source_baseline_stage, anchor_stage='00_baseline',
                      anchor_selection=joblib.load(common.selection_path(study, '00_baseline', 'anchor', fold)),
                      source_selection=joblib.load(common.selection_path(study, stage, readout, fold)))
    if readout != 'R0' and source['anchor_selection'] != references['anchor_selection']:
        raise ValueError('Readout source uses a different frozen anchor.')
    baseline = yaml.safe_load((ROOT / study['base_config']).read_text())
    if source['config']['model'] != anchor['config']['model'] or baseline['model'] != anchor['config']['model']:
        raise ValueError('Baseline, source and anchor model configurations differ.')
    return anchor, source, baseline, references


def load_state(study, fold, subset, config, limit=None):
    data, geometry, model, frame = common.load_data(study, fold, subset, config, trial_limit=limit)
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    previous = np.zeros_like(data.fixations)
    previous[:, 1:] = data.fixations[:, :-1]
    if not active.any():
        raise ValueError('Observation fitting/evaluation needs at least one prediction.')
    return dict(data=data, geometry=geometry, config=model, sessions=frame.session_id,
                active=active, current=previous[active], targets=data.fixations[active])


def rule_bounds(rules, name):
    rule = rules[name]
    return tuple(rule['bounds']) if 'bounds' in rule else (rule['fixed'], rule['fixed'])


def make_specification(readout, anchor, source, baseline, state):
    """Compact replay/optimization metadata; no fitted statistics use V or D."""
    if readout not in READOUTS:
        raise ValueError(f'Unsupported readout: {readout}')
    model = state['config']
    if model.forgetting or model.path_information or model.path_choice_gain or model.switch_mode != 'static':
        raise ValueError('Stage 3 requires no forgetting/MI/path gain and static switch.')
    _, names = br.categorical_bias_features(state['geometry'], model)
    rules = baseline['fit']['parameters']
    bias_bounds = [rule_bounds(rules, name) if name in rules else (0., 0.) for name in names]
    source_params = source['params'] if readout == 'R0' else source['anchor_params']
    params = dict(anchor['params'])
    params.update({name: source_params[name] for name in OBSERVATION_NAMES})
    shapes = None
    center = columns = None
    regularization = 0.
    if readout == 'R0':
        flat = dict(source_params)
        classes = (0., 0., 0.) if source_params['beta_class'] is None else source_params['beta_class']
        flat.update({f'beta_class{i+1}': value for i, value in enumerate(classes)})
        scale = 1. / (model.value_levels[-1] - model.value_levels[0]) if model.normalize_features else 1.
        theta = np.array([flat['beta_value'] * scale, flat['beta_uncertainty']]
                         + [flat[name] if flat[name] is not None else 0. for name in names])
        bounds = [tuple(value * scale for value in rule_bounds(rules, 'beta_value')),
                  rule_bounds(rules, 'beta_uncertainty')] + bias_bounds
    else:
        regularization = float(source['regularization'])
        if readout == 'R5':
            shapes = {key: source['weights'][key].shape for key in NETWORK_KEYS}
            theta = np.concatenate([source['weights'][key].ravel() for key in NETWORK_KEYS]
                                   + [source['bias_weights']])
        else:
            theta = np.asarray(source['theta'], dtype=np.float64).copy()
            center = None if source['interaction_center'] is None else np.array(source['interaction_center'], copy=True)
            columns = None if source['columns'] is None else np.array(source['columns'], copy=True)
        bounds = [(None, None)] * (theta.size - len(names)) + bias_bounds
        if tuple(source['bias_names']) != names:
            raise ValueError('Frozen bias order differs from categorical policy order.')
    if not np.isfinite(theta).all() or not np.isfinite(regularization) or regularization < 0:
        raise ValueError('Source parameters and regularization must be finite and valid.')
    return dict(readout=readout, base_params=params, regularization=regularization,
                interaction_center=center, columns=columns, bias_names=names,
                network_shapes=shapes, initial_theta=theta, policy_bounds=bounds,
                observation_bounds=[rule_bounds(rules, name) for name in OBSERVATION_NAMES])


def parameter_layout(specification, variant):
    strength_name, endpoint, strength_bounds = VARIANTS[variant]
    names = list(OBSERVATION_NAMES)
    bounds = list(specification['observation_bounds'])
    initial = [specification['base_params'][name] for name in names]
    if strength_name is not None:
        names.append(strength_name)
        bounds.append(strength_bounds)
        initial.append(endpoint)
    width = len(specification['initial_theta']) - len(specification['bias_names'])
    names += [f'readout_{i}' for i in range(width)] + list(specification['bias_names'])
    bounds += specification['policy_bounds']
    initial = np.r_[initial, specification['initial_theta']]
    if any((low is not None and value < low) or (high is not None and value > high)
           for value, (low, high) in zip(initial, bounds)):
        raise ValueError('Frozen source is outside the baseline parameter bounds.')
    return names, bounds, initial


def initial_values(specification, variant, index, seed):
    """One fixed 100-point LHS prefix; O0 shares obs/policy draws with its variants."""
    if not 0 <= index < 100:
        raise ValueError('Start index must be in [0,99].')
    _, bounds, initial = parameter_layout(specification, variant)
    if index == 0:
        return initial.copy()
    # Reserve one strength coordinate even for O0, keeping the paired draws aligned.
    draw = qmc.LatinHypercube(4 + len(specification['initial_theta']), seed=seed).random(100)[index]
    if variant == 'O0':
        draw = np.r_[draw[:3], draw[4:]]
    lower = np.array([-1. if low is None else low for low, _ in bounds])
    upper = np.array([1. if high is None else high for _, high in bounds])
    return lower + draw * (upper - lower)


def network_weights(theta, shapes):
    output, offset = {}, 0
    for key in NETWORK_KEYS:
        size = int(np.prod(shapes[key]))
        output[key] = theta[offset:offset+size].reshape(shapes[key])
        offset += size
    return output, theta[offset:]


def make_objective(state, specification, variant, accuracy_lambda=2.):
    """Cache the base observation tuple; probes never overwrite cached features.

    Central/one-sided bounded finite differences cover obs3 and optional strength.
    The remaining coefficients receive the exact policy gradient, including L2.
    """
    _, bounds, _ = parameter_layout(specification, variant)
    obs_count = 3 + (variant != 'O0')
    table, _ = br.categorical_bias_features(state['geometry'], state['config'])
    base_params = CategoricalParams(**specification['base_params'])
    kind, regularization = specification['readout'], specification['regularization']

    def prepare(observation):
        params = replace(base_params, **dict(zip(OBSERVATION_NAMES, observation[:3])))
        strength = observation[3] if obs_count == 4 else 1.
        replay = replay_beliefs(state['data'], state['geometry'], state['config'], params, variant, strength)
        if kind == 'R5':
            return br.network_inputs(kind, replay.means, replay.entropy)
        return br.prepare_readout(kind, replay.means, replay.entropy, bias_features=table,
                                  current=replay.current, paths=state['geometry'].paths,
                                  interaction_center=specification['interaction_center'], columns=specification['columns'])

    if kind == 'R5':
        try:
            import torch
        except ImportError as error:
            raise RuntimeError('R5 joint fitting requires CPU torch (e.g. the BayesianBrain environment).') from error
        torch.set_num_threads(1)
        network = br.make_network('R5')
        parameters = tuple(network.parameters())
        table_tensor = torch.from_numpy(table)
        current = torch.from_numpy(state['current'])
        targets = torch.from_numpy(state['targets'])
        size = sum(p.numel() for p in parameters)
        if size + table.shape[-1] != len(specification['initial_theta']):
            raise ValueError('Frozen R5 dimensions do not match the prescribed network.')

        def score(theta, features, differentiate):
            offset = 0
            with torch.no_grad():
                for parameter in parameters:
                    parameter.copy_(torch.from_numpy(theta[offset:offset+parameter.numel()]).reshape(parameter.shape))
                    offset += parameter.numel()
            network.zero_grad(set_to_none=True)
            bias = torch.tensor(theta[size:], dtype=torch.float64, requires_grad=differentiate)
            with torch.set_grad_enabled(differentiate):
                logits = br.torch_readout_logits(network, torch.from_numpy(features), bias, table_tensor, current)
                loss = br.torch_readout_loss(logits, targets, new_parameters=parameters,
                                             regularization=regularization, accuracy_lambda=accuracy_lambda)
            if not differentiate:
                return float(loss), None
            loss.backward()
            gradient = np.concatenate([p.grad.numpy().ravel() for p in parameters] + [bias.grad.numpy()])
            return float(loss.detach()), gradient
    else:
        def score(theta, features, differentiate):
            return br.readout_loss_gradient(theta, features, state['targets'], regularization=regularization,
                                            accuracy_lambda=accuracy_lambda, compute_gradient=differentiate)

    cached_observation = cached_features = None

    def objective(values):
        nonlocal cached_observation, cached_features
        observation, theta = values[:obs_count], values[obs_count:]
        key = tuple(observation)
        if key != cached_observation:
            cached_features = prepare(observation)
            cached_observation = key
        loss, policy_gradient = score(theta, cached_features, True)
        gradient = np.empty_like(values)
        gradient[obs_count:] = policy_gradient
        for index in range(obs_count):
            value = observation[index]
            low, high = bounds[index]
            if low == high:
                gradient[index] = 0.
                continue
            step = 1e-5 * max(1., abs(value))
            left, right = max(low, value-step), min(high, value+step)
            losses = []
            for shifted in (left, right):
                if shifted == value:
                    losses.append(loss)
                else:
                    probe = observation.copy()
                    probe[index] = shifted
                    losses.append(score(theta, prepare(probe), False)[0])
            gradient[index] = (losses[1] - losses[0]) / (right - left)
        if bounds[2][0] != bounds[2][1]:
            gradient[2] += .01
        return loss + .01 * observation[2], gradient

    return objective


def predict(result, state):
    """Replay saved observation parameters and fixed readout metadata; R5 needs no torch."""
    replay = replay_beliefs(state['data'], state['geometry'], state['config'],
                           CategoricalParams(**result['params']), result['variant'], result['strength'])
    readout = dict(model=result['readout'], theta=result['theta'],
                   interaction_center=result['interaction_center'], columns=result['columns'])
    if result['readout'] == 'R5':
        readout['weights'], readout['bias_weights'] = network_weights(result['theta'], result['network_shapes'])
    return readout_predict(readout, dict(state, means=replay.means, entropy=replay.entropy,
                                         belief=replay.beliefs, current=replay.current))


def fit_one(task, source_readout_stage='01_readout', source_baseline_stage='00_baseline'):
    study_path, fold, readout, variant, index, smoke = task
    start = perf_counter()
    study = common.load_study(study_path)
    anchor, source, baseline, references = load_sources(study, fold, readout, source_readout_stage, source_baseline_stage)
    train = load_state(study, fold, 'train', anchor['config'], 3 if smoke else None)
    validation = load_state(study, fold, 'validation', anchor['config'], 3 if smoke else None)
    spec = make_specification(readout, anchor, source, baseline, train)
    names, bounds, _ = parameter_layout(spec, variant)
    initial = initial_values(spec, variant, index, study['seed'])
    objective = make_objective(train, spec, variant)
    result = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=bounds,
                      options=dict(maxiter=3 if smoke else 1000, ftol=1e-12, gtol=1e-6, maxls=40))
    value, gradient = objective(result.x)
    if not np.isfinite(value) or not np.isfinite(result.x).all() or not np.isfinite(gradient).all():
        raise ValueError('Joint fit returned nonfinite parameters, objective or gradient.')
    obs_count = 3 + (variant != 'O0')
    params = dict(spec['base_params'], **dict(zip(OBSERVATION_NAMES, result.x[:3])))
    payload = dict(schema='belief-observation-v1', stage=STAGE, model=model_name(readout, variant),
        fold=fold, dataset=study['dataset'], study=study, fit_seed=study['seed']+index,
        config=anchor['config'], baseline_config=baseline, readout=readout, variant=variant,
        params=params, strength=float(result.x[3]) if obs_count == 4 else 1.,
        theta=result.x[obs_count:].copy(), initial_values=initial, regularization=spec['regularization'],
        interaction_center=spec['interaction_center'], columns=spec['columns'], bias_names=spec['bias_names'],
        network_shapes=spec['network_shapes'], basis_statistics='fixed from frozen source A',
        bounds=bounds, parameter_names=names,
        free_parameters=[name for name, (low, high) in zip(names, bounds) if low is None or low != high],
        converged=bool(result.success), message=str(result.message), iterations=int(result.nit),
        evaluations=int(result.nfev), gradient_inf=float(np.max(np.abs(gradient))),
        objective_mean=float(value), loss_settings=dict(gamma_lambda=.01, accuracy_lambda=2., accuracy_tau=.02),
        code_commit=common.code_commit(), **references)
    payload['parameter_count'] = len(payload['free_parameters'])
    payload['train'] = metrics(predict(payload, train), train)
    payload['validation'] = metrics(predict(payload, validation), validation)
    payload['objective'] = value * payload['train']['prediction_count']
    payload['fit_seconds'] = perf_counter() - start
    payload['peak_rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    if not smoke:
        common.atomic_save(payload, common.result_path(study, STAGE, payload['model'], fold, payload['fit_seed']))
    return dict(model=payload['model'], fold=fold, seed=payload['fit_seed'], objective=value,
                top1=payload['validation']['eye_top1'], nll=payload['validation']['eye_nll_mean'],
                seconds=payload['fit_seconds'], rss_gib=payload['peak_rss_gib'], converged=payload['converged'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--source-readout-stage', default='01_readout')
    parser.add_argument('--source-baseline-stage', default='00_baseline')
    parser.add_argument('--readouts', nargs='+', choices=READOUTS, default=['R0'])
    parser.add_argument('--variants', nargs='+', choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--max-workers', type=int, default=200)
    parser.add_argument('--peak-rss-gib', type=float, default=1.)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--selection-stage')
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if not 1 <= args.count <= min(100, study['initial_total']) or args.max_workers < 1:
        parser.error('count must be within the fixed 100-start study budget; max-workers must be positive')
    if not np.isfinite(args.peak_rss_gib) or args.peak_rss_gib <= 0:
        parser.error('peak-rss-gib must be finite and positive')
    if any(fold not in study['folds'] for fold in args.folds):
        parser.error('unknown study fold')
    if any(len(values) != len(set(values)) for values in (args.folds, args.readouts, args.variants)):
        parser.error('folds/readouts/variants must not repeat')
    sources = {(fold, readout): load_sources(study, fold, readout, args.source_readout_stage, args.source_baseline_stage)
               for fold in args.folds for readout in args.readouts}
    tasks = []
    for index in range(1 if args.smoke_test else args.count):
        for fold in args.folds:
            for readout in args.readouts:
                _, _, baseline, references = sources[fold, readout]
                for variant in args.variants:
                    path = common.result_path(study, STAGE, model_name(readout, variant), fold, study['seed']+index)
                    if path.exists() and not args.smoke_test:
                        old = joblib.load(path)
                        if (old['schema'] != 'belief-observation-v1' or old['study'] != study
                                or old['model'] != model_name(readout, variant) or old['fold'] != fold
                                or old['fit_seed'] != study['seed'] + index or old['baseline_config'] != baseline
                                or any(old[key] != value for key, value in references.items())):
                            raise ValueError(f'Resume mismatch: {path}')
                        continue
                    tasks.append((str(args.study.resolve()), fold, readout, variant, index, args.smoke_test))
    workers = min(len(tasks), args.max_workers, len(os.sched_getaffinity(0)))
    print(f'pending={len(tasks)} workers={workers}; A/V only; first seed nests frozen source', flush=True)
    if args.dry_run:
        return 0
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) / 2**20
    if workers and 1.25 * workers * args.peak_rss_gib + 20 >= available:
        raise RuntimeError(f'Memory gate failed; available={available:.2f} GiB')
    if workers == 1:
        for task in tasks:
            print(fit_one(task, args.source_readout_stage, args.source_baseline_stage), flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(fit_one, task, args.source_readout_stage, args.source_baseline_stage) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                print(f'[{index}/{len(tasks)}] {future.result()}', flush=True)
    if args.select and not args.smoke_test:
        for fold in args.folds:
            for readout in args.readouts:
                for variant in args.variants:
                    name = model_name(readout, variant)
                    best = common.freeze_selection(study, STAGE, name, fold, args.count,
                                                   selection_stage=args.selection_stage)
                    print('selected', name, fold, best['fit_seed'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
