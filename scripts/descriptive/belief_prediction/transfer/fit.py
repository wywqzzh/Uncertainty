#!/usr/bin/env python
"""Refit frozen structures across datasets in one A/V-only task pool."""

import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import joblib
import numpy as np
import yaml
from uncertainty.categorical import generate_lbfgsb_starts, parse_fit_config, parse_model_config
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.baseline import fit as baseline
from scripts.descriptive.belief_prediction.readout import fit as readout


def load_studies(study_paths):
    studies=[common.load_study(path) for path in study_paths]
    outputs=[(common.ROOT/study['output']).resolve() for study in studies]
    if (len({Path(path).resolve() for path in study_paths})!=len(studies)
            or len({study['dataset'] for study in studies})!=len(studies)
            or len(set(outputs))!=len(studies)):
        raise ValueError('Pooled target studies need distinct paths, datasets and output directories.')
    return studies


def load_checkpoint(study,stage,kind,fold):
    if fold not in study['folds']:
        raise ValueError(f'No aligned source fold: {fold}')
    result=common.load_selected(study,stage,kind,fold)
    selection=joblib.load(common.selection_path(study,stage,kind,fold))
    if (result['study']!=study or result['model']!=kind or result['fold']!=fold
            or result['fit_seed']!=selection['fit_seed']):
        raise ValueError('Frozen transfer checkpoint identity mismatch.')
    return result,selection


def build_tasks(study_paths, phase, count, models, regularizations):
    studies=load_studies(study_paths)
    if len({(study['seed'],study['initial_total']) for study in studies})>1:
        raise ValueError('Pooled fits require the same seed and fixed LHS budget across targets.')
    if phase=='readout' and (not models or len(set(models))!=len(models)
            or any(kind not in ('R4','R5') for kind in models)
            or not regularizations or any(not np.isfinite(reg) or reg<0 for reg in regularizations)
            or len({readout.variant_name('R4',reg) for reg in regularizations})!=len(regularizations)):
        raise ValueError('Readouts and finite nonnegative regularizations must have unique output names.')
    tasks=[]
    for study_path,study in zip(study_paths,studies):
        if not 1<=count<=min(100,study['initial_total']):
            raise ValueError('Count exceeds the fixed LHS budget.')
        for fold in study['folds']:
            if phase=='readout':
                anchor_result,anchor=load_checkpoint(study,'00_baseline','anchor',fold)
                if 'R4' in models:
                    nested,_=load_checkpoint(study,'00_baseline','R0',fold)
                    if (nested['config']['model']!=anchor_result['config']['model']
                            or any(nested['params'][name]!=anchor_result['params'][name]
                                   for name in ('q_near','a_far','gamma'))):
                        raise ValueError('Nested R0 must use the target fold\'s frozen belief anchor.')
                for kind in models:
                    for reg in regularizations:
                        for index in range(count):
                            path=common.result_path(study,readout.stage_for(kind),readout.variant_name(kind,reg),fold,study['seed']+index)
                            if path.exists():
                                saved=joblib.load(path)
                                if (saved['study']!=study or saved['anchor_selection']!=anchor or saved['regularization']!=reg
                                        or saved['model']!=kind or saved['fold']!=fold or saved['fit_seed']!=study['seed']+index
                                        or saved['config']!=anchor_result['config'] or saved['anchor_params']!=anchor_result['params']
                                        or saved['device']!='cpu' or not np.isfinite(saved['objective_mean'])):
                                    raise ValueError(f'Resume mismatch: {path}')
                                continue
                            task=(str(Path(study_path).resolve()),fold,kind,reg,index,False,'cpu')
                            tasks.append(('readout',task,index))
                continue
            config=yaml.safe_load((ROOT/study['base_config']).read_text())
            config['fit']['seed']=study['seed']
            if phase=='R0':
                anchor,_=load_checkpoint(study,'00_baseline','anchor',fold)
                if config['model']!=anchor['config']['model']:
                    raise ValueError('Target R0 model config differs from its frozen anchor.')
                for name in ('q_near','a_far','gamma'):
                    config['fit']['parameters'][name]={'fixed':anchor['params'][name]}
            starts=generate_lbfgsb_starts(parse_fit_config(config['fit'],parse_model_config(config['model'])),study['initial_total'])
            for index in range(count):
                current=deepcopy(config);seed=study['seed']+index;current['fit']['seed']=seed
                path=common.result_path(study,'00_baseline',phase,fold,seed)
                if path.exists():
                    saved=joblib.load(path)
                    if (saved['study']!=study or saved['config']!=current or not np.array_equal(saved['initial_values'],starts[index])
                            or saved['model']!=phase or saved['fold']!=fold or saved['fit_seed']!=seed):
                        raise ValueError(f'Resume mismatch: {path}')
                    continue
                tasks.append(('baseline',(study,fold,phase,seed,current,starts[index],False),index))
    return sorted(tasks,key=lambda t:t[2])


def run_one(task):
    family,payload,_=task
    return readout.fit_one(payload) if family=='readout' else baseline.fit_one(payload)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies',nargs='+',type=Path,required=True)
    parser.add_argument('--phase',choices=['anchor','R0','readout'],required=True)
    parser.add_argument('--models',nargs='+',choices=['R4','R5'],default=['R4','R5'])
    parser.add_argument('--regularizations',nargs='+',type=float,default=[0.,.0001,.001])
    parser.add_argument('--count',type=int,default=20)
    parser.add_argument('--max-workers',type=int,default=200)
    parser.add_argument('--peak-rss-gib',type=float,default=.9)
    parser.add_argument('--select',action='store_true')
    parser.add_argument('--selection-stage')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if args.max_workers<1 or not np.isfinite(args.peak_rss_gib) or args.peak_rss_gib<=0:
        parser.error('Worker count and peak RSS must be positive.')
    tasks=build_tasks(args.studies,args.phase,args.count,args.models,args.regularizations)
    workers=min(args.max_workers,len(tasks),len(os.sched_getaffinity(0)))
    print(f'pending={len(tasks)} workers={workers}; pooled datasets, A/V only',flush=True)
    if args.dry_run:return 0
    available=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))/2**20
    if workers and 1.25*workers*args.peak_rss_gib+20>=available:
        raise RuntimeError(f'Memory gate failed: {available:.2f} GiB available')
    start=perf_counter()
    if workers==1:
        for task in tasks:print(run_one(task),flush=True)
    elif workers:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            for i,future in enumerate(as_completed([pool.submit(run_one,t) for t in tasks]),1):
                print(f'[{i}/{len(tasks)}] {future.result()}',flush=True)
    if args.select:
        for study_path in args.studies:
            study=common.load_study(study_path)
            for fold in study['folds']:
                if args.phase=='readout':
                    for kind in args.models:
                        readout.freeze(study,kind,fold,args.count,args.regularizations,selection_stage=args.selection_stage)
                else:
                    common.freeze_selection(study,'00_baseline',args.phase,fold,args.count,selection_stage=args.selection_stage)
    print(f'wall_seconds={perf_counter()-start:.3f}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
