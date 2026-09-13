#!/usr/bin/env python
"""Fit fold-local anchors or R0; training never evaluates development sessions."""

import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
import argparse
import multiprocessing
from pathlib import Path
import resource
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib
import numpy as np
import yaml
from uncertainty.categorical import fit_exploration, generate_lbfgsb_starts, parse_fit_config, run_model
from scripts.descriptive.belief_prediction import common


def fit_one(task):
    study, fold, mode, seed, config, initial, smoke = task
    start = perf_counter()
    data, geometry, model, frame = common.load_data(study, fold, 'train', config, trial_limit=3 if smoke else None)
    validation, _, _, val_frame = common.load_data(study, fold, 'validation', config, trial_limit=3 if smoke else None)
    fit = parse_fit_config(config['fit'], model)
    result = fit_exploration(data, geometry, model, fit, initial_values=initial)
    train_run = run_model(data, geometry, model, result.params)
    val_run = run_model(validation, geometry, model, result.params)
    train_metrics = common.eye_metrics(train_run.fixation_probabilities, train_run.fixation_losses, data, frame.session_id)
    val_metrics = common.eye_metrics(val_run.fixation_probabilities, val_run.fixation_losses, validation, val_frame.session_id)
    if not np.isfinite(result.objective_value) or abs(result.score.exploration_nll-train_metrics['eye_nll'])>1e-8:
        raise ValueError('Fit and teacher-forcing score disagree.')
    payload = dict(schema='belief-prediction-v1', stage='00_baseline', model=mode, fold=fold,
        dataset=study['dataset'], study=study, config=config, fit_seed=seed, initial_values=initial,
        params=asdict(result.params), fit_result=asdict(result), objective=result.objective_value,
        objective_mean=result.objective_value/train_metrics['prediction_count'],
        parameter_count=len(fit.free_parameters), train=train_metrics, validation=val_metrics,
        fit_seconds=perf_counter()-start, peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
        code_commit=common.code_commit())
    path = common.result_path(study, '00_baseline', mode, fold, seed)
    if not smoke:
        common.atomic_save(payload, path)
    return dict(fold=fold, mode=mode, seed=seed, objective=payload['objective_mean'],
                val_top1=val_metrics['eye_top1'], val_nll=val_metrics['eye_nll_mean'],
                seconds=payload['fit_seconds'], rss_gib=payload['peak_rss_gib'], converged=result.converged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--mode', choices=('anchor', 'R0'), default='anchor')
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--max-workers', type=int, default=100)
    parser.add_argument('--peak-rss-gib', type=float, default=0.8)
    parser.add_argument('--folds', nargs='+', default=['F1','F2','F3'])
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--select', action='store_true')
    parser.add_argument('--selection-stage', help='Separate immutable selection directory for a confirmation round')
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if not 1 <= args.count <= study['initial_total'] or args.max_workers<1:
        parser.error('count must be within initial_total; max-workers must be positive')
    tasks=[]
    for fold in args.folds:
        config=yaml.safe_load((ROOT/study['base_config']).read_text())
        config['fit']['seed']=study['seed']
        if args.mode=='R0':
            anchor=common.load_selected(study, '00_baseline','anchor',fold)
            for name in ('q_near','a_far','gamma'):
                config['fit']['parameters'][name]={'fixed':anchor['params'][name]}
        if args.smoke_test:
            config['fit']['optimizer_options']['lbfgsb_maxiter']=2
        _, _, model, _=common.load_data(study,fold,'train',config,trial_limit=3)
        fit=parse_fit_config(config['fit'],model)
        starts=generate_lbfgsb_starts(fit,study['initial_total'])
        for index in range(1 if args.smoke_test else args.count):
            seed=study['seed']+index
            current=deepcopy(config)
            current['fit']['seed']=seed
            path=common.result_path(study,'00_baseline',args.mode,fold,seed)
            if path.exists() and not args.smoke_test:
                old=joblib.load(path)
                if old['config']!=current or old['study']!=study or not np.array_equal(old['initial_values'],starts[index]):
                    raise ValueError(f'Resume mismatch: {path}')
                continue
            tasks.append((study,fold,args.mode,seed,current,starts[index],args.smoke_test))
    tasks.sort(key=lambda t:(t[3],t[1]))
    workers=min(args.max_workers,len(tasks))
    print(f'pending={len(tasks)} workers={workers}; no development/test scoring',flush=True)
    if args.dry_run:
        for t in tasks[:6]: print(common.result_path(study,'00_baseline',args.mode,t[1],t[3]))
        return 0
    available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                       if line.startswith('MemAvailable:')))/2**20
    if tasks and 1.25*workers*args.peak_rss_gib+20>=available:
        raise RuntimeError(f'Memory gate: {workers} workers, {available:.2f} GiB available')
    start=perf_counter()
    if workers==1:
        for task in tasks: print(fit_one(task),flush=True)
    elif tasks:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(fit_one,task) for task in tasks]
            for i,future in enumerate(as_completed(futures),1):
                print(f'[{i}/{len(tasks)}] {future.result()}',flush=True)
    if args.select and not args.smoke_test:
        for fold in args.folds:
            best=common.freeze_selection(study,'00_baseline',args.mode,fold,args.count,
                                         selection_stage=args.selection_stage)
            print('selected',fold,best['fit_seed'],best['validation']['eye_top1'],flush=True)
    print(f'wall_seconds={perf_counter()-start:.3f}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
