#!/usr/bin/env python
"""Plan 3.2: paired full-joint R0/R5 refits with accuracy_lambda=0, A/V only.

Reuse observation replay, bounds, fixed source lambda, LHS initialization and
analytic policy gradients. Gamma retains its .01 penalty. Selection retains the
plan's V NLL + .01 guard then Top-1 rule; it does not become pure-NLL selection.
Default sources are final confirmation selections. An optional frozen observation
source initializes the matching readout/variant at its fitted policy, observations
and strength. Other starts retain the same fixed 100-point LHS prefix.
No accuracy-weight search, choice training, D reads, or extra summary files.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.descriptive.belief_prediction.observation import fit as obs
from scripts.descriptive.belief_prediction import common

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
import resource
from time import perf_counter

import joblib
import numpy as np
from scipy.optimize import minimize

STAGE = '06_loss_sensitivity'
READOUTS = ('R0', 'R5')
LOSS_SETTINGS = dict(gamma_lambda=.01, accuracy_lambda=0., accuracy_tau=.02)


def load_sources(study, fold, readout, variant, source_readout_stage='01_readout_confirm',
                 source_baseline_stage='00_baseline_confirm', source_observation_stage=None):
    anchor, source, baseline, refs = obs.load_sources(
        study, fold, readout, source_readout_stage, source_baseline_stage)
    refs = dict(refs, source_observation_stage=source_observation_stage, observation_selection=None)
    winner = None
    if source_observation_stage is not None:
        name = obs.model_name(readout, variant)
        winner = common.load_selected(study, source_observation_stage, name, fold)
        if (winner['schema'] != 'belief-observation-v1' or winner['study'] != study
                or winner['model'] != name or winner['fold'] != fold or winner['readout'] != readout
                or winner['variant'] != variant or winner['config'] != anchor['config']
                or winner['anchor_selection'] != refs['anchor_selection']
                or winner['source_selection'] != refs['source_selection']
                or winner['loss_settings']['accuracy_lambda'] != 2.):
            raise ValueError('Frozen observation source identity mismatch.')
        refs['observation_selection'] = joblib.load(common.selection_path(study, source_observation_stage, name, fold))
    return anchor, source, baseline, refs, winner


def specification_and_initial(readout, variant, sources, state, index, seed):
    anchor, source, baseline, _, winner = sources
    spec = obs.make_specification(readout, anchor, source, baseline, state)
    if winner is not None:
        if (winner['regularization'] != spec['regularization']
                or tuple(winner['bias_names']) != tuple(spec['bias_names'])
                or winner['network_shapes'] != spec['network_shapes']):
            raise ValueError('Observation source readout metadata differs from its frozen source.')
        spec = dict(spec, base_params=dict(winner['params']), initial_theta=winner['theta'].copy())
    initial = obs.initial_values(spec, variant, index, seed)
    if winner is not None and index == 0 and variant != 'O0':
        initial[3] = winner['strength']
    bounds = obs.parameter_layout(spec, variant)[1]
    if not np.isfinite(initial).all() or any((lo is not None and v < lo) or (hi is not None and v > hi)
                                            for v, (lo, hi) in zip(initial, bounds)):
        raise ValueError('Initial sensitivity parameters are nonfinite or outside bounds.')
    return spec, initial


def validate_result(result, study, fold, readout, variant, references, baseline, seed=None):
    if (result['schema'] != 'belief-observation-v1' or result['stage'] != STAGE
            or result['study'] != study or result['model'] != obs.model_name(readout, variant)
            or result['readout'] != readout or result['variant'] != variant or result['fold'] != fold
            or result['loss_settings'] != LOSS_SETTINGS or result['baseline_config'] != baseline
            or (seed is not None and result['fit_seed'] != seed)
            or any(result[key] != value for key, value in references.items())):
        raise ValueError('Sensitivity result/source identity mismatch.')
    if not np.isfinite([result['objective_mean'], result['validation']['eye_nll_mean'],
                        result['validation']['eye_top1']]).all():
        raise ValueError('Sensitivity selection requires finite objective and V metrics.')


def fit_one(task, source_readout_stage='01_readout_confirm', source_baseline_stage='00_baseline_confirm',
            source_observation_stage=None):
    study_path, fold, readout, variant, index, smoke = task
    if readout not in READOUTS:
        raise ValueError('Sensitivity supports R0/R5 only.')
    start = perf_counter()
    study = common.load_study(study_path)
    sources = load_sources(study, fold, readout, variant, source_readout_stage,
                           source_baseline_stage, source_observation_stage)
    anchor, _, baseline, refs, _ = sources
    train = obs.load_state(study, fold, 'train', anchor['config'], 3 if smoke else None)
    validation = obs.load_state(study, fold, 'validation', anchor['config'], 3 if smoke else None)
    spec, initial = specification_and_initial(readout, variant, sources, train, index, study['seed'])
    names, bounds, _ = obs.parameter_layout(spec, variant)
    objective = obs.make_objective(train, spec, variant, accuracy_lambda=0.)
    result = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=bounds,
                      options=dict(maxiter=3 if smoke else 1000, ftol=1e-12, gtol=1e-6, maxls=40))
    value, gradient = objective(result.x)
    if not np.isfinite(value) or not np.isfinite(result.x).all() or not np.isfinite(gradient).all():
        raise ValueError('Sensitivity fit returned nonfinite parameters, objective or gradient.')
    size = 3 + (variant != 'O0')
    payload = dict(schema='belief-observation-v1', stage=STAGE, model=obs.model_name(readout, variant),
        study=study, dataset=study['dataset'], fold=fold, fit_seed=study['seed']+index,
        config=anchor['config'], baseline_config=baseline, readout=readout, variant=variant,
        params=dict(spec['base_params'], **dict(zip(obs.OBSERVATION_NAMES, result.x[:3]))),
        strength=float(result.x[3]) if size == 4 else 1., theta=result.x[size:].copy(),
        initial_values=initial, regularization=spec['regularization'], loss_settings=dict(LOSS_SETTINGS),
        interaction_center=spec['interaction_center'], columns=spec['columns'], bias_names=spec['bias_names'],
        network_shapes=spec['network_shapes'], basis_statistics='fixed from frozen source A',
        bounds=bounds, parameter_names=names,
        free_parameters=[name for name, (lo, hi) in zip(names, bounds) if lo is None or lo != hi],
        converged=bool(result.success), message=str(result.message), iterations=int(result.nit),
        evaluations=int(result.nfev), gradient_inf=float(np.max(np.abs(gradient))),
        objective_mean=float(value), code_commit=common.code_commit(), **refs)
    payload['parameter_count'] = len(payload['free_parameters'])
    for subset, state in (('train', train), ('validation', validation)):
        payload[subset] = obs.metrics(obs.predict(payload, state), state)
    payload['objective'] = float(value) * payload['train']['prediction_count']
    payload['fit_seconds'] = perf_counter() - start
    payload['peak_rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    if not smoke:
        common.atomic_save(payload, common.result_path(study, STAGE, payload['model'], fold, payload['fit_seed']))
    return dict(model=payload['model'], fold=fold, seed=payload['fit_seed'], objective=float(value),
                top1=payload['validation']['eye_top1'], nll=payload['validation']['eye_nll_mean'],
                seconds=payload['fit_seconds'], rss_gib=payload['peak_rss_gib'], converged=payload['converged'])


def argument_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--source-readout-stage', default='01_readout_confirm')
    parser.add_argument('--source-baseline-stage', default='00_baseline_confirm')
    parser.add_argument('--source-observation-stage')
    parser.add_argument('--readouts', nargs='+', choices=READOUTS, default=list(READOUTS))
    parser.add_argument('--variants', nargs='+', choices=tuple(obs.VARIANTS), default=['O0'])
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    return parser


def requested_sources(args, study):
    if any(fold not in study['folds'] for fold in args.folds):
        raise ValueError('Unknown study fold.')
    if any(len(values) != len(set(values)) for values in (args.folds, args.readouts, args.variants)):
        raise ValueError('Folds/readouts/variants must not repeat.')
    stages = (args.source_readout_stage, args.source_baseline_stage, args.source_observation_stage)
    return {(fold, readout, variant): load_sources(study, fold, readout, variant, *stages)
            for fold in args.folds for readout in args.readouts for variant in args.variants}


def main(argv=None):
    parser = argument_parser(__doc__)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--max-workers', type=int, default=200)
    parser.add_argument('--peak-rss-gib', type=float, default=1.)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--select', action='store_true')
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if not 1 <= args.count <= min(100, study['initial_total']) or args.max_workers < 1:
        parser.error('count must be in the fixed study budget; max-workers must be positive')
    if not np.isfinite(args.peak_rss_gib) or args.peak_rss_gib <= 0:
        parser.error('peak-rss-gib must be finite and positive')
    sources = requested_sources(args, study)
    stages = (args.source_readout_stage, args.source_baseline_stage, args.source_observation_stage)
    tasks = []
    for index in range(1 if args.smoke_test else args.count):
        for (fold, readout, variant), (_, _, baseline, refs, _) in sources.items():
            path = common.result_path(study, STAGE, obs.model_name(readout, variant), fold, study['seed']+index)
            if path.exists() and not args.smoke_test:
                validate_result(joblib.load(path), study, fold, readout, variant, refs, baseline, study['seed']+index)
            else:
                tasks.append((str(args.study.resolve()), fold, readout, variant, index, args.smoke_test))
    workers = min(len(tasks), args.max_workers, len(os.sched_getaffinity(0)))
    print(f'pending={len(tasks)} workers={workers}; accuracy_lambda=0; paired LHS; A/V only', flush=True)
    if args.dry_run:
        return 0
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) / 2**20
    if workers and 1.25 * workers * args.peak_rss_gib + 20 >= available:
        raise RuntimeError(f'Memory gate failed; available={available:.2f} GiB')
    if workers == 1:
        for task in tasks:
            print(fit_one(task, *stages), flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(fit_one, task, *stages) for task in tasks]
            for future in as_completed(futures):
                print(future.result(), flush=True)
    if args.select and not args.smoke_test:
        for (fold, readout, variant), (_, _, baseline, refs, _) in sources.items():
            name = obs.model_name(readout, variant)
            for index in range(args.count):
                result = joblib.load(common.result_path(study, STAGE, name, fold, study['seed']+index))
                validate_result(result, study, fold, readout, variant, refs, baseline, study['seed']+index)
            best = common.freeze_selection(study, STAGE, name, fold, args.count)
            print('selected', name, fold, best['fit_seed'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
