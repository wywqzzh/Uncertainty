#!/usr/bin/env python
"""Fit independent choice heads on frozen exploration terminal beliefs, A/V only.

Formal fitting requires --exploration-confirmed and an immutable selected source.
Use --source-stage 00_baseline_confirm or 01_readout_confirm with --source-model
R0/R5; frozen observation-variant sources are also supported. Particle sources
are rejected: their terminal predictions require a weighted mixture.

Epoch, lambda and seed selection minimize unregularized V choice NLL. Exact ties
use parameter count, smaller lambda, then seed; epochs retain the earliest tie.
There is no 0.01-NLL/Top-1 gate and no eye metric in selection. Each model/fold/
seed fits its prescribed lambda candidates and saves only the V-NLL-best one,
plus compact candidate histories. Thus each seed produces exactly one joblib.
Linear bounds reuse frozen baseline value/entropy bounds unless choice-specific bounds
are configured. No choice label or gradient enters exploration replay.
"""

import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
import hashlib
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
from scipy.special import logsumexp
from scipy.stats import qmc

from scripts.descriptive.belief_prediction import common
from uncertainty.benchmarks import choice_readout as cr
from uncertainty.categorical.generative import CategoricalParams, _chosen_path_indices
from uncertainty.categorical.observation_variants import replay_beliefs

STAGE = '05_choice'
MODELS = ('linear', 'mlp')
REGULARIZATIONS = (0., .0001, .001)
SELECTION_RULE = 'minimum V choice NLL; exact ties: parameter count, lambda, seed; no eye/Top-1 gate'


def model_name(source_stage, source_model, kind):
    return f'{source_stage}--{source_model}--{kind}'


def exploration_recipe(source):
    """Extract only the frozen observation replay settings, never an eye head."""
    schema = source['schema']
    if schema == 'belief-readout-v1':
        params, variant, strength = source['anchor_params'], 'O0', 1.
    elif schema == 'belief-prediction-v1' and source['model'] == 'R0':
        params, variant, strength = source['params'], 'O0', 1.
    elif schema == 'belief-observation-v1':
        params, variant, strength = source['params'], source['variant'], source['strength']
    else:
        raise ValueError('Choice supports frozen categorical/readout/observation sources, not particle mixtures.')
    return deepcopy(dict(config=source['config'], params=params, variant=variant, strength=strength))


def load_source(study, source_stage, source_model, fold):
    source = common.load_selected(study, source_stage, source_model, fold)
    if source['study'] != study or source['model'] != source_model or source['fold'] != fold:
        raise ValueError('Frozen exploration source identity mismatch.')
    selection = joblib.load(common.selection_path(study, source_stage, source_model, fold))
    return exploration_recipe(source), selection


def load_state(study, fold, subset, recipe, limit=None):
    data, geometry, model, frame = common.load_data(study, fold, subset, recipe['config'], trial_limit=limit)
    if model.path_choice_gain or model.path_information or model.forgetting or model.switch_mode != 'static':
        raise ValueError('Choice replay requires the study no-gain/no-MI/no-forgetting static model.')
    if not data.trial_count:
        raise ValueError('Choice fitting/evaluation needs valid choice trials.')
    # Labels are removed before observation replay and encoded only afterward.
    terminal = replay_beliefs(replace(data, chosen_paths=None), geometry, model,
                              CategoricalParams(**recipe['params']), recipe['variant'], recipe['strength']).terminal_beliefs
    features, inputs = cr.terminal_features(terminal, model.value_levels, geometry.paths)
    return dict(features=features, inputs=inputs, targets=_chosen_path_indices(data.chosen_paths, geometry),
                trial_ids=data.trial_ids, sessions=np.asarray(frame.session_id, dtype=str), lengths=data.lengths)


def metrics(logits, state):
    logits = np.asarray(logits, dtype=np.float64)
    targets = state['targets']
    if logits.shape != (len(targets), 8) or not len(targets) or not np.isfinite(logits).all():
        raise ValueError('Choice metrics need finite nonempty (N,8) logits.')
    shifted = logits - logits.max(axis=1, keepdims=True)
    logp = shifted - logsumexp(shifted, axis=1, keepdims=True)
    order = np.argsort(-logp, axis=1, kind='stable')
    loss = -logp[np.arange(len(targets)), targets]
    hit1, hit2 = order[:, 0] == targets, np.any(order[:, :2] == targets[:, None], axis=1)
    per_session = {}
    for session in np.unique(state['sessions']):
        mask = state['sessions'] == session
        per_session[session] = dict(trial_count=int(mask.sum()), choice_nll_mean=float(loss[mask].mean()),
                                    choice_top1=float(hit1[mask].mean()), choice_top2=float(hit2[mask].mean()))
    confusion = np.zeros((8, 8), dtype=np.int64)
    np.add.at(confusion, (targets, order[:, 0]), 1)
    return dict(trial_count=len(targets), choice_nll=float(loss.sum()), choice_nll_mean=float(loss.mean()),
                choice_top1=float(hit1.mean()), choice_top2=float(hit2.mean()),
                trial_ids=state['trial_ids'], sessions=state['sessions'],
                trial_prediction_count=state['lengths'], trial_choice_nll=loss,
                trial_choice_hits1=hit1, trial_choice_hits2=hit2, choice_confusion=confusion,
                per_session=per_session, session_mean_top1=float(np.mean([m['choice_top1'] for m in per_session.values()])))


def select_result(results):
    if not results or any(not np.isfinite(r['validation']['choice_nll_mean']) for r in results):
        raise ValueError('Choice selection requires finite V choice NLL for every candidate.')
    return min(results, key=lambda r: (r['validation']['choice_nll_mean'], r['parameter_count'],
                                      r['regularization'], r['fit_seed']))


def predict(result, state):
    return (state['features'] @ result['coefficients'] if result['kind'] == 'linear'
            else cr.network_logits(result['weights'], state['inputs']))


def fit_linear(train, validation, bounds, seed, index, smoke):
    initial = np.zeros(2) if index == 0 else qmc.scale(
        qmc.LatinHypercube(2, seed=seed-index).random(100)[index:index+1],
        np.asarray(bounds)[:, 0], np.asarray(bounds)[:, 1])[0]
    result = minimize(lambda x: cr.linear_loss_gradient(x, train['features'], train['targets']), initial,
                      jac=True, bounds=bounds, method='L-BFGS-B',
                      options=dict(maxiter=3 if smoke else 1000, ftol=1e-12, gtol=1e-8))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError('Nonfinite linear choice fit.')
    fitted = dict(kind='linear', coefficients=result.x.copy(), initial_values=initial, bounds=bounds,
                  fit_seed=seed, regularization=0., parameter_count=2, objective_mean=float(result.fun),
                  converged=bool(result.success), message=str(result.message), iterations=int(result.nit))
    fitted['train'], fitted['validation'] = [metrics(predict(fitted, state), state) for state in (train, validation)]
    return fitted


def fit_network(train, validation, seed, regularization, max_epochs=300, patience=30):
    import torch
    if max_epochs < 1 or patience < 1:
        raise ValueError('max_epochs and patience must be positive.')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = cr.make_network()
    initial = {key: value.detach().numpy().copy() for key, value in network.state_dict().items()}
    x, target = torch.from_numpy(train['inputs']), torch.from_numpy(train['targets'])
    vx, vt = torch.from_numpy(validation['inputs']), torch.from_numpy(validation['targets'])
    optimizer = torch.optim.Adam(network.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    best_nll = reference_nll = float('inf')
    stale = 0
    history, training_history = [], []
    for epoch in range(max_epochs):
        for indices in np.array_split(rng.permutation(len(x)), np.arange(128, len(x), 128)):
            optimizer.zero_grad()
            loss = cr.network_loss(network(x[indices]), target[indices],
                                   new_parameters=network.parameters(), regularization=regularization)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite neural choice training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
            optimizer.step()
        with torch.no_grad():
            training_history.append(float(cr.network_loss(network(x), target,
                new_parameters=network.parameters(), regularization=regularization)))
            nll = float(cr.network_loss(network(vx), vt))
        if not np.isfinite(nll):
            raise ValueError('Nonfinite neural choice validation NLL.')
        history.append((epoch+1, nll))
        if nll < best_nll:
            best_nll, best_epoch = nll, epoch+1
            best_weights = {key: value.detach().numpy().copy() for key, value in network.state_dict().items()}
        if nll < reference_nll * (1-1e-6):
            reference_nll, stale = nll, 0
        else:
            stale += 1
        if stale >= patience:
            break
    fitted = dict(kind='mlp', weights=best_weights, initial_weights=initial, fit_seed=seed,
                  regularization=regularization, parameter_count=sum(p.numel() for p in network.parameters()),
                  selected_epoch=best_epoch, iterations=epoch+1, history=np.asarray(history),
                  training_history=np.asarray(training_history),
                  minimum_training_objective_mean=float(min(training_history)),
                  converged=stale >= patience, message='early stopping' if stale >= patience else 'epoch limit')
    fitted['train'], fitted['validation'] = [metrics(predict(fitted, state), state) for state in (train, validation)]
    square_sum = sum(np.square(value).sum() for value in best_weights.values())
    fitted['objective_mean'] = fitted['train']['choice_nll_mean'] + regularization * square_sum / fitted['parameter_count']
    return fitted


def fit_one(task):
    study_path, source_stage, source_model, fold, kind, index, regularizations, smoke, confirmed = task
    if not smoke and not confirmed:
        raise ValueError('Formal choice fitting requires confirmed exploration.')
    start = perf_counter()
    study = common.load_study(study_path)
    recipe, selection = load_source(study, source_stage, source_model, fold)
    train = load_state(study, fold, 'train', recipe, 3 if smoke else None)
    validation = load_state(study, fold, 'validation', recipe, 3 if smoke else None)
    seed = study['seed'] + index
    if kind == 'linear':
        rules = recipe['config']['fit']['parameters']
        bounds = [tuple(rules.get('choice_' + name, rules[name])['bounds']) for name in ('beta_value', 'beta_uncertainty')]
        fitted = fit_linear(train, validation, bounds, seed, index, smoke)
        candidates = None
    else:
        fits = [fit_network(train, validation, seed, reg, max_epochs=3 if smoke else 300) for reg in regularizations]
        fitted = select_result(fits)
        candidates = [dict(regularization=r['regularization'], selected_epoch=r['selected_epoch'],
                           validation_nll=r['validation']['choice_nll_mean'], history=r['history'],
                           minimum_training_objective_mean=r.get('minimum_training_objective_mean')) for r in fits]
    payload = dict(schema='belief-choice-v1', stage=STAGE, model=model_name(source_stage, source_model, kind),
        fold=fold, dataset=study['dataset'], study=study, source_stage=source_stage, source_model=source_model,
        source_selection=selection, exploration=recipe, exploration_confirmed=bool(confirmed),
        regularization_grid=tuple(regularizations), candidate_history=candidates,
        selection_rule=SELECTION_RULE, fit_seconds=perf_counter()-start,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        code_commit=common.code_commit(), **fitted)
    payload['objective'] = payload['objective_mean'] * payload['train']['trial_count']
    if not smoke:
        common.atomic_save(payload, common.result_path(study, STAGE, payload['model'], fold, seed))
    return dict(model=payload['model'], fold=fold, seed=seed, regularization=fitted['regularization'],
                validation_nll=fitted['validation']['choice_nll_mean'], validation_top1=fitted['validation']['choice_top1'],
                converged=fitted['converged'], seconds=payload['fit_seconds'])


def freeze(study, source_stage, source_model, kind, fold, count, *, selection_stage=None):
    name = model_name(source_stage, source_model, kind)
    paths = [common.result_path(study, STAGE, name, fold, study['seed']+index) for index in range(count)]
    results = [joblib.load(path) for path in paths]
    _, reference = load_source(study, source_stage, source_model, fold)
    for index, result in enumerate(results):
        if (result['study'] != study or result['model'] != name or result['fold'] != fold
                or result['fit_seed'] != study['seed']+index or result['source_selection'] != reference
                or result['regularization_grid'] != results[0]['regularization_grid']
                or not result['exploration_confirmed']):
            raise ValueError('Choice candidate provenance/budget mismatch.')
    best = select_result(results)
    source = paths[best['fit_seed']-study['seed']]
    selection = dict(source=str(source.relative_to(ROOT)), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                     study=study, fit_seed=best['fit_seed'], count=count, rule=SELECTION_RULE)
    path = common.selection_path(study, selection_stage or STAGE, name, fold)
    if path.exists() and joblib.load(path) != selection:
        raise ValueError(f'Choice selection already frozen differently: {path}')
    common.atomic_save(selection, path)
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--source-stage', required=True)
    parser.add_argument('--source-model', required=True)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    parser.add_argument('--regularizations', nargs='+', type=float, choices=REGULARIZATIONS, default=list(REGULARIZATIONS))
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--max-workers', type=int, default=200)
    parser.add_argument('--peak-rss-gib', type=float, default=1.)
    parser.add_argument('--exploration-confirmed', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--selection-stage', help='Separate immutable selection directory; fit data stays in 05_choice')
    args = parser.parse_args(argv)
    if not args.smoke_test and not args.dry_run and not args.exploration_confirmed:
        parser.error('formal choice fitting requires --exploration-confirmed')
    study = common.load_study(args.study)
    if not 1 <= args.count <= min(100, study['initial_total']) or args.max_workers < 1:
        parser.error('count/workers outside the study budget')
    if not np.isfinite(args.peak_rss_gib) or args.peak_rss_gib <= 0:
        parser.error('peak-rss-gib must be finite and positive')
    if any(fold not in study['folds'] for fold in args.folds):
        parser.error('unknown study fold')
    if any(len(values) != len(set(values)) for values in (args.folds, args.models, args.regularizations)):
        parser.error('folds/models/regularizations must not repeat')
    references = {fold: load_source(study, args.source_stage, args.source_model, fold)[1] for fold in args.folds}
    tasks = []
    for index in range(1 if args.smoke_test else args.count):
        for fold in args.folds:
            for kind in args.models:
                name = model_name(args.source_stage, args.source_model, kind)
                path = common.result_path(study, STAGE, name, fold, study['seed']+index)
                if path.exists() and not args.smoke_test:
                    old = joblib.load(path)
                    if (old['schema'] != 'belief-choice-v1' or old['study'] != study or old['model'] != name
                            or old['fold'] != fold or old['fit_seed'] != study['seed']+index
                            or old['source_selection'] != references[fold] or not old['exploration_confirmed']
                            or old['regularization_grid'] != tuple(args.regularizations)):
                        raise ValueError(f'Choice resume mismatch: {path}')
                    continue
                tasks.append((str(args.study.resolve()), args.source_stage, args.source_model, fold, kind,
                              index, tuple(args.regularizations), args.smoke_test, args.exploration_confirmed))
    workers = min(len(tasks), args.max_workers, len(os.sched_getaffinity(0)))
    print(f'pending={len(tasks)} workers={workers}; frozen exploration, A/V choice only', flush=True)
    if args.dry_run:
        return 0
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) / 2**20
    if workers and 1.25 * workers * args.peak_rss_gib + 20 >= available:
        raise RuntimeError(f'Choice memory gate failed; available={available:.2f} GiB')
    if workers == 1:
        for task in tasks:
            print(fit_one(task), flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(fit_one, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                print(f'[{index}/{len(tasks)}] {future.result()}', flush=True)
    if args.select and not args.smoke_test:
        for fold in args.folds:
            for kind in args.models:
                best = freeze(study, args.source_stage, args.source_model, kind, fold, args.count,
                              selection_stage=args.selection_stage)
                print('selected', kind, fold, best['fit_seed'], best['validation']['choice_nll_mean'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
