#!/usr/bin/env python
"""Fit fixed-belief readouts on A, select on V, never inspect D here."""

import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from uncertainty.benchmarks import belief_readout as br
from uncertainty.categorical import CategoricalParams, run_model
from scripts.descriptive.belief_prediction import common


def stage_for(kind):
    return '02_belief' if kind.startswith('B') else '01_readout'


def variant_name(kind, regularization):
    return f'{kind}-reg-{regularization:g}'


def states(study, fold, subset, anchor, limit=None):
    data, geometry, config, frame = common.load_data(study, fold, subset, anchor['config'], trial_limit=limit)
    result = run_model(data, geometry, config, CategoricalParams(**anchor['params']))
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    current = np.zeros(data.fixations.shape, dtype=np.int64)
    current[:, 1:] = data.fixations[:, :-1]
    return dict(data=data, geometry=geometry, config=config, sessions=frame.session_id,
        active=active, targets=data.fixations[active], current=current[active],
        means=result.value_trajectory[:, 1:-1][active],
        entropy=result.uncertainty_trajectory[:, 1:-1][active],
        belief=result.belief_trajectory[:, 1:-1][active])


def metrics(logits, state):
    logp = logits-logsumexp(logits, axis=1, keepdims=True)
    probability = np.zeros((*state['data'].fixations.shape, 14))
    losses = np.zeros(state['data'].fixations.shape)
    probability[state['active']] = np.exp(logp)
    losses[state['active']] = -logp[np.arange(len(logp)), state['targets']-1]
    return common.eye_metrics(probability, losses, state['data'], state['sessions'])


def prepare_fold(study_path, fold, kind, smoke):
    study = common.load_study(study_path)
    anchor = common.load_selected(study, '00_baseline', 'anchor', fold)
    train = states(study, fold, 'train', anchor, 3 if smoke else None)
    validation = states(study, fold, 'validation', anchor, 3 if smoke else None)
    table, names = br.categorical_bias_features(train['geometry'], train['config'])
    center = columns = None
    if kind not in br.NETWORK_SIZES:
        if kind == 'R3':
            center = br.fit_interaction_center(train['means'], train['entropy'], train['geometry'].paths)
        options = dict(bias_features=table, paths=train['geometry'].paths, interaction_center=center)
        candidate = br.prepare_readout(kind, train['means'], train['entropy'], current=train['current'], **options)
        if kind in ('R1', 'R2', 'R3'):
            columns = br.independent_feature_columns(candidate.features)
        for state in (train, validation):
            state['prepared'] = br.prepare_readout(kind, state['means'], state['entropy'],
                current=state['current'], columns=columns, **options)
    else:
        for state in (train, validation):
            state['inputs'] = br.network_inputs(kind, state['means'], state['entropy'], state['belief'])
    return study, anchor, train, validation, table, names, center, columns


def train_network(kind, train, validation, table, bias_bounds, seed, regularization,
                  device, max_epochs, *, checkpoint_epoch=None):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = br.make_network(kind).to(device)
    bias = torch.nn.Parameter(torch.zeros(len(bias_bounds), dtype=torch.float64, device=device))
    bounds = torch.tensor(bias_bounds, dtype=torch.float64, device=device)
    features = torch.tensor(table, dtype=torch.float64, device=device)
    tensors = []
    for state in (train, validation):
        tensors.append((torch.tensor(state['inputs'], device=device),
                        torch.tensor(state['current'], device=device),
                        torch.tensor(state['targets'], device=device)))
    optimizer = torch.optim.Adam([*network.parameters(), bias], lr=.001)
    rng = np.random.default_rng(seed)
    best_nll = float('inf')
    stale = 0
    frontier, history, training_history = [], [], []
    forced = None
    for epoch in range(max_epochs):
        x, current, targets = tensors[0]
        for indices in np.array_split(rng.permutation(len(x)), np.arange(128, len(x), 128)):
            indices = torch.tensor(indices, device=device)
            optimizer.zero_grad()
            logits = br.torch_readout_logits(network, x[indices], bias, features, current[indices])
            loss = br.torch_readout_loss(logits, targets[indices], new_parameters=network.parameters(),
                                          regularization=regularization)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*network.parameters(), bias], 5.)
            optimizer.step()
            with torch.no_grad():
                bias.copy_(bias.clamp(bounds[:, 0], bounds[:, 1]))
        with torch.no_grad():
            x, current, targets = tensors[0]
            train_logits = br.torch_readout_logits(network, x, bias, features, current)
            training_history.append(float(br.torch_readout_loss(train_logits, targets,
                new_parameters=network.parameters(), regularization=regularization)))
            x, current, targets = tensors[1]
            val_logits = br.torch_readout_logits(network, x, bias, features, current)
            val_nll = float(torch.nn.functional.cross_entropy(val_logits, targets-1))
            top1 = float((val_logits.argmax(1) == targets-1).double().mean())
        history.append((epoch+1, val_nll, top1))
        if checkpoint_epoch == epoch+1:
            forced = dict(epoch=epoch+1, nll=val_nll, top1=top1,
                weights={k:v.detach().cpu().numpy().copy() for k,v in network.state_dict().items()},
                bias=bias.detach().cpu().numpy().copy())
        # Retain the Pareto frontier: the final NLL guard may invalidate an earlier best Top-1.
        if not any(p['nll'] <= val_nll and p['top1'] >= top1 for p in frontier):
            frontier = [p for p in frontier if not (val_nll <= p['nll'] and top1 >= p['top1'])]
            frontier.append(dict(epoch=epoch+1, nll=val_nll, top1=top1,
                weights={k: v.detach().cpu().numpy().copy() for k, v in network.state_dict().items()},
                bias=bias.detach().cpu().numpy().copy()))
        if val_nll < best_nll*(1-1e-6):
            best_nll, stale = val_nll, 0
        else:
            stale += 1
        if stale >= 30:
            break
    minimum = min(p['nll'] for p in frontier)
    selected = min((p for p in frontier if p['nll'] <= minimum+.01),
                   key=lambda p: (-p['top1'], p['nll'], p['epoch']))
    if checkpoint_epoch is not None:
        if forced is None:
            raise ValueError('Deterministic replay stopped before the selected epoch.')
        selected = forced
    network.load_state_dict({k: torch.tensor(v, device=device) for k, v in selected['weights'].items()})
    with torch.no_grad():
        bias.copy_(torch.tensor(selected['bias'], device=device))
        logits = [br.torch_readout_logits(network, x, bias, features, c).cpu().numpy()
                  for x, c, _ in tensors]
        objective = float(br.torch_readout_loss(torch.tensor(logits[0], device=device), tensors[0][2],
            new_parameters=network.parameters(), regularization=regularization))
    return dict(weights=selected['weights'], bias_weights=selected['bias'],
                selected_epoch=selected['epoch'], history=np.asarray(history),
                training_history=np.asarray(training_history),
                minimum_training_readout_objective=float(min(training_history)),
                parameter_count=sum(p.numel() for p in network.parameters())+len(bias),
                converged=stale>=30, iterations=epoch+1, message='early stopping' if stale>=30 else 'epoch limit'), logits, objective


def fit_one(task):
    study_path, fold, kind, regularization, index, smoke, device = task
    start = perf_counter()
    study, anchor, train, validation, table, names, center, columns = prepare_fold(study_path, fold, kind, smoke)
    seed = study['seed']+index
    rules = anchor['config']['fit']['parameters']
    bias_bounds = [rules[name]['bounds'] for name in names]
    if kind in br.NETWORK_SIZES:
        fitted, logits, objective = train_network(kind, train, validation, table, bias_bounds,
            seed, regularization, device, 3 if smoke else 300)
    else:
        size = train['prepared'].readout_size
        dimension = train['prepared'].parameter_count
        initial = qmc.LatinHypercube(dimension, seed=study['seed']).random(study['initial_total'])[index]
        initial[:size] = 2*initial[:size]-1
        low, high = np.asarray(bias_bounds).T
        initial[size:] = low + initial[size:]*(high-low)
        if index == 0 and not smoke:
            baseline = common.load_selected(study, '00_baseline', 'R0', fold)['params']
            flat = dict(baseline)
            flat.update({f'beta_class{i+1}': value for i, value in enumerate(baseline['beta_class'])})
            initial[size:] = [flat[name] for name in names]
            initial[:size] = 0.
            if kind == 'R4':
                weights = initial[:392].reshape(28, 14)
                weights[np.arange(14), np.arange(14)] = 6*baseline['beta_value']
                weights[14+np.arange(14), np.arange(14)] = baseline['beta_uncertainty']
            else:
                full = np.zeros({'R1':6, 'R2':9, 'R3':18}[kind])
                full[0], full[3] = 6*baseline['beta_value'], baseline['beta_uncertainty']
                initial[:size] = full[columns]
                omitted = np.setdiff1d(np.arange(len(full)), columns)
                if np.any(full[omitted] != 0):
                    raise ValueError('Rank pruning removed a baseline direction; verify its projection first.')
        bounds = [(None, None)]*size + bias_bounds
        objective_fn = lambda theta: br.readout_loss_gradient(theta, train['prepared'], train['targets'],
                                                              regularization=regularization)
        result = minimize(objective_fn, initial, jac=True, method='L-BFGS-B', bounds=bounds,
                          options=dict(maxiter=3 if smoke else 1000))
        objective = float(result.fun)
        logits = [br.readout_logits(result.x, state['prepared']) for state in (train, validation)]
        fitted = dict(theta=result.x, initial_values=initial, parameter_count=dimension,
                      converged=bool(result.success), message=str(result.message), iterations=result.nit,
                      evaluations=result.nfev)
    train_metrics, val_metrics = [metrics(value, state) for value, state in zip(logits, (train, validation))]
    objective += .01*anchor['params']['gamma']
    if 'minimum_training_readout_objective' in fitted:
        fitted['minimum_training_objective_mean'] = fitted['minimum_training_readout_objective'] + .01*anchor['params']['gamma']
    if not np.isfinite(objective):
        raise ValueError('Optimizer returned a nonfinite objective.')
    payload = dict(schema='belief-readout-v1', stage=stage_for(kind), model=kind, fold=fold,
        dataset=study['dataset'], study=study, fit_seed=seed, regularization=regularization,
        config=anchor['config'], anchor_params=anchor['params'],
        device=device,
        anchor_selection=joblib.load(common.selection_path(study, '00_baseline', 'anchor', fold)),
        interaction_center=center, columns=columns, bias_names=names,
        objective_mean=objective, objective=objective*train_metrics['prediction_count'],
        train=train_metrics, validation=val_metrics, fit_seconds=perf_counter()-start,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        code_commit=common.code_commit(), **fitted)
    if not smoke:
        common.atomic_save(payload, common.result_path(study, stage_for(kind), variant_name(kind, regularization), fold, seed))
    return dict(model=kind, fold=fold, seed=seed, regularization=regularization,
                objective=objective, top1=val_metrics['eye_top1'], nll=val_metrics['eye_nll_mean'],
                seconds=payload['fit_seconds'], rss_gib=payload['peak_rss_gib'], converged=payload['converged'])


def freeze(study, kind, fold, count, regularizations, *, selection_stage=None):
    output_stage = selection_stage or stage_for(kind)
    paths = [common.result_path(study, stage_for(kind), variant_name(kind, reg), fold, study['seed']+i)
             for reg in regularizations for i in range(count)]
    results = [joblib.load(p) for p in paths]
    if any(r['study'] != study for r in results):
        raise ValueError('Study mismatch in candidate pool.')
    if kind in br.NETWORK_SIZES:
        candidates = [(result, epoch, source) for result, source in zip(results, paths)
                      for epoch in result['history']]
        minimum = min(epoch[1] for _, epoch, _ in candidates)
        original, checkpoint, raw_source = min(
            (entry for entry in candidates if entry[1][1] <= minimum+study['nll_tolerance']),
            key=lambda entry: (-entry[1][2], entry[1][1], entry[0]['parameter_count'],
                               entry[0]['fit_seed'], entry[1][0]))
        best = dict(original)
        from scripts.descriptive.belief_prediction.readout.evaluate import predict
        anchor = dict(config=best['config'], params=best['anchor_params'])
        prepared_states = [states(study, fold, subset, anchor) for subset in ('train', 'validation')]
        if int(checkpoint[0]) != best['selected_epoch']:
            table, names = br.categorical_bias_features(prepared_states[0]['geometry'], prepared_states[0]['config'])
            bounds = [best['config']['fit']['parameters'][name]['bounds'] for name in names]
            for state in prepared_states:
                state['inputs'] = br.network_inputs(kind, state['means'], state['entropy'], state['belief'])
            replayed, _, _ = train_network(kind, *prepared_states, table, bounds, best['fit_seed'],
                best['regularization'], best['device'], int(checkpoint[0]), checkpoint_epoch=int(checkpoint[0]))
            best.update({key:replayed[key] for key in ('weights','bias_weights','selected_epoch')})
        for subset, state in zip(('train','validation'), prepared_states):
            logits = predict(best, state)
            best[subset] = metrics(logits, state)
            if subset == 'train':
                loss, _ = br.logit_loss_gradient(logits, state['targets'])
                weights = np.concatenate([v.ravel() for v in best['weights'].values()])
                best['objective_mean'] = loss + best['regularization']*np.mean(weights**2) + .01*anchor['params']['gamma']
                best['objective'] = best['objective_mean']*len(state['targets'])
        if abs(best['validation']['eye_nll_mean']-checkpoint[1])>1e-10 or abs(best['validation']['eye_top1']-checkpoint[2])>1e-12:
            raise ValueError('Replayed neural checkpoint differs from its recorded validation metrics.')
        best['source_fit'] = str(raw_source.relative_to(ROOT))
        best['source_fit_sha256'] = hashlib.sha256(raw_source.read_bytes()).hexdigest()
        source = common.selection_path(study, output_stage, kind, fold).with_name('selected_checkpoint.joblib')
        frozen = common.selection_path(study, output_stage, kind, fold)
        if frozen.exists():
            old = common.load_selected(study, output_stage, kind, fold)
            if (old['source_fit_sha256'], old['selected_epoch']) != (best['source_fit_sha256'], best['selected_epoch']):
                raise ValueError(f'Already frozen differently: {frozen}')
        else:
            common.atomic_save(best, source)
    else:
        best = common.select_result(results, study['nll_tolerance'])
        source = paths[next(i for i,r in enumerate(results) if r is best)]
    selection = dict(source=str(source.relative_to(ROOT)), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        fit_seed=best['fit_seed'], study=study, count=count, regularizations=regularizations,
        rule='V NLL within 0.01 of minimum, then highest V Top-1; epoch selected by same rule')
    path = common.selection_path(study, output_stage, kind, fold)
    if path.exists() and joblib.load(path) != selection:
        raise ValueError(f'Already frozen differently: {path}')
    common.atomic_save(selection, path)
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--models', nargs='+', default=['R1','R2','R3','R4','R5'], choices=['R1','R2','R3','R4','R5','B1','B2','B3'])
    parser.add_argument('--regularizations', nargs='+', type=float, default=[0., .0001, .001])
    parser.add_argument('--folds', nargs='+', default=['F1','F2','F3'])
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--max-workers', type=int, default=60)
    parser.add_argument('--peak-rss-gib', type=float, default=1.)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--selection-stage', help='Separate immutable selection directory for a confirmation round')
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if not 1 <= args.count <= study['initial_total'] or args.max_workers<1:
        parser.error('count/max-workers outside study budget')
    tasks = []
    for i in range(1 if args.smoke_test else args.count):
        for kind in args.models:
            for fold in args.folds:
                for reg in args.regularizations:
                    path = common.result_path(study, stage_for(kind), variant_name(kind, reg), fold, study['seed']+i)
                    if path.exists() and not args.smoke_test:
                        old = joblib.load(path)
                        anchor = joblib.load(common.selection_path(study, '00_baseline', 'anchor', fold))
                        if old['study'] != study or old['anchor_selection'] != anchor or old['regularization'] != reg:
                            raise ValueError(f'Resume mismatch: {path}')
                        continue
                    tasks.append((str(args.study.resolve()), fold, kind, reg, i, args.smoke_test, args.device))
    workers = min(len(tasks), args.max_workers)
    print(f'pending={len(tasks)} workers={workers}; A/V only', flush=True)
    if args.dry_run:
        return 0
    available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/2**20
    if workers and 1.25*workers*args.peak_rss_gib+20 >= available:
        raise RuntimeError(f'Memory gate failed; available={available:.2f} GiB')
    start = perf_counter()
    if workers==1:
        for task in tasks:
            print(fit_one(task), flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(fit_one, task) for task in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                print(f'[{i}/{len(tasks)}] {future.result()}', flush=True)
    if args.select and not args.smoke_test:
        for kind in args.models:
            for fold in args.folds:
                best = freeze(study, kind, fold, args.count, args.regularizations, selection_stage=args.selection_stage)
                print('selected',kind,fold,best['fit_seed'],best['regularization'],best['validation']['eye_top1'],flush=True)
    print(f'wall_seconds={perf_counter()-start:.3f}', flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
