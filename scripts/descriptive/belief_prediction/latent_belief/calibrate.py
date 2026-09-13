#!/usr/bin/env python
"""Check perception-history integration on training trials before fitting it."""

import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
import joblib
from uncertainty.categorical import CategoricalParams
from uncertainty.categorical.generative import _prepare_policy_features
from uncertainty.categorical.latent_belief import prepare_observation_kernels, sample_perception_history, mixture_loss_gradient
from uncertainty.benchmarks.belief_readout import categorical_bias_features
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.readout.evaluate import predict


def check_one(task):
    study, fold, kind, particles, integration_seed = task
    source=common.load_selected(study,'00_baseline' if kind=='R0' else '01_readout',kind,fold)
    params=CategoricalParams(**(source['params'] if kind=='R0' else source['anchor_params']))
    data,geometry,config,frame=common.load_data(study,fold,'train',source['config'])
    eligible=np.flatnonzero((data.lengths>0)&(data.lengths<=12))
    if not np.any(data.lengths>0):
        raise ValueError('Calibration requires at least one nonempty training trial.')
    indices=np.sort(np.random.default_rng(20260913).choice(eligible,min(100,len(eligible)),replace=False))
    # Diagnose the true longest trial separately rather than hiding it behind the short-trial filter.
    if data.lengths.max()>12:
        indices=np.union1d(indices,[np.argmax(data.lengths)])
    kernels=prepare_observation_kernels(geometry,config,params)
    table,names=categorical_bias_features(geometry,config)
    p=vars(params).copy()
    p.update({f'beta_class{i+1}':v for i,v in enumerate(params.beta_class)})
    bias=table@np.array([p[n] for n in names])
    _,_,(value_shift,value_scale)=_prepare_policy_features(geometry,config)
    start=perf_counter()
    nll=hits=count=0
    ess=[];probabilities=[];steps=[]
    trial_nll=[];trial_hits=[]
    for row in indices:
        targets=data.fixations[row,:data.lengths[row]]
        history,_=sample_perception_history(data.value_indices[row],targets,config.prior,kernels,
            particles=particles,integration_seed=integration_seed,trial_id=int(data.trial_ids[row]))
        means=history@config.value_levels
        entropy=-(history*np.log(np.maximum(history,1e-300))).sum(-1)/np.log(6)
        current=np.concatenate(([0],targets[:-1]))
        if kind=='R0':
            logits=params.beta_value*(means-value_shift)*value_scale+params.beta_uncertainty*entropy+bias[current,None,:]
        else:
            state=dict(means=means.reshape(-1,14),entropy=entropy.reshape(-1,14),
                belief=history.reshape(-1,14,6),current=np.repeat(current,particles),geometry=geometry,config=config)
            logits=predict(source,state).reshape(len(targets),particles,14)
        _,trial_loss,probability,_,trial_ess=mixture_loss_gradient(logits,targets,accuracy_lambda=2,tau=.02)
        nll+=trial_loss
        hits+=np.sum(probability.argmax(1)==targets-1)
        count+=len(targets)
        trial_nll.append(trial_loss)
        trial_hits.append(int(np.sum(probability.argmax(1)==targets-1)))
        ess.extend(trial_ess/particles)
        probabilities.append(probability);steps.extend(range(1,len(targets)+1))
    stress=data.lengths[indices]>12
    return dict(model=kind,fold=fold,particles=particles,integration_seed=integration_seed,
        nll_mean=nll/count,top1=hits/count,predictions=count,trial_ids=data.trial_ids[indices],
        trial_lengths=data.lengths[indices],probabilities=np.concatenate(probabilities),
        prediction_steps=np.asarray(steps),ess_fraction=np.asarray(ess),
        short_nll_mean=float(np.asarray(trial_nll)[~stress].sum()/data.lengths[indices][~stress].sum()) if (~stress).any() else None,
        short_top1=float(np.asarray(trial_hits)[~stress].sum()/data.lengths[indices][~stress].sum()) if (~stress).any() else None,
        stress_nll_mean=float(np.asarray(trial_nll)[stress].sum()/data.lengths[indices][stress].sum()) if stress.any() else None,
        stress_top1=float(np.asarray(trial_hits)[stress].sum()/data.lengths[indices][stress].sum()) if stress.any() else None,
        trial_nll=np.asarray(trial_nll),ess_fraction_quantiles=np.quantile(ess,[0,.1,.5,.9,1]),
        seconds=perf_counter()-start,selection=source,selection_hash=joblib.hash(source))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=common.STUDY)
    parser.add_argument('--models',nargs='+',default=['R0'])
    parser.add_argument('--fold',default='F3')
    parser.add_argument('--max-workers',type=int,default=20)
    args=parser.parse_args(argv)
    study=common.load_study(args.study)
    tasks=[(study,args.fold,m,k,s) for m in args.models for k in (64,256,1024,4096) for s in range(991,996)]
    results=[]
    with ProcessPoolExecutor(max_workers=min(args.max_workers,len(tasks)),mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(check_one,t) for t in tasks]):
            result=future.result();results.append(result)
            print({k:result[k] for k in ('model','particles','integration_seed','nll_mean','top1','seconds','ess_fraction_quantiles')},flush=True)
    report=[]
    for model in args.models:
        reference=[r for r in results if r['model']==model and r['particles']==4096]
        mean_nll=np.mean([r['nll_mean'] for r in reference]);mean_top1=np.mean([r['top1'] for r in reference])
        reference_std=np.std([r['nll_mean'] for r in reference])
        reference_top1_error=max(abs(r['top1']-mean_top1) for r in reference)
        reference_probability=np.mean([r['probabilities'] for r in reference],axis=0)
        for particles in (64,256,1024,4096):
            rows=[r for r in results if r['model']==model and r['particles']==particles]
            nll_error=max(abs(r['nll_mean']-mean_nll) for r in rows)
            top1_error=max(abs(r['top1']-mean_top1) for r in rows)
            variability=np.std([r['nll_mean'] for r in rows])
            probability_error=max(np.max(abs(r['probabilities']-reference_probability)) for r in rows)
            stress_error=stress_top1_error=0.
            if reference[0].get('stress_nll_mean') is not None:
                stress_mean=np.mean([r['stress_nll_mean'] for r in reference])
                stress_top1=np.mean([r['stress_top1'] for r in reference])
                stress_error=max(abs(r['stress_nll_mean']-stress_mean) for r in rows+reference)
                stress_top1_error=max(abs(r['stress_top1']-stress_top1) for r in rows+reference)
            short_error=short_top1_error=short_std=short_reference_std=short_reference_top1_error=float('inf')
            if reference[0]['short_nll_mean'] is not None:
                short_mean=np.mean([r['short_nll_mean'] for r in reference])
                short_top1=np.mean([r['short_top1'] for r in reference])
                short_error=max(abs(r['short_nll_mean']-short_mean) for r in rows)
                short_top1_error=max(abs(r['short_top1']-short_top1) for r in rows)
                short_std=np.std([r['short_nll_mean'] for r in rows])
                short_reference_std=np.std([r['short_nll_mean'] for r in reference])
                short_reference_top1_error=max(abs(r['short_top1']-short_top1) for r in reference)
            passed=(nll_error<.002 and top1_error<.002 and variability<.001
                    and reference_std<.001 and reference_top1_error<.002
                    and stress_error<.002 and stress_top1_error<.002 and short_error<.002
                    and short_top1_error<.002 and short_std<.001 and short_reference_std<.001
                    and short_reference_top1_error<.002)
            row=dict(model=model,particles=particles,nll_error=nll_error,top1_error=top1_error,
                     probability_max_error=probability_error,nll_std=variability,
                     reference_nll_std=reference_std,reference_top1_error=reference_top1_error,
                     stress_nll_error=stress_error,stress_top1_error=stress_top1_error,
                     short_nll_error=short_error,short_top1_error=short_top1_error,short_nll_std=short_std,
                     short_reference_nll_std=short_reference_std,
                     short_reference_top1_error=short_reference_top1_error,passed=bool(passed))
            report.append(row);print(row,flush=True)
    output=ROOT/study['output']/'04_latent_belief'
    common.atomic_save(dict(study=study,results=results,gate=report,code_commit=common.code_commit()),output/'integration_check.joblib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scripts.descriptive.belief_prediction.compare import save
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for model in args.models:
        rows=[r for r in report if r['model']==model]
        for ax,key in zip(axes,('nll_error','top1_error','nll_std')):
            ax.plot([r['particles'] for r in rows],[r[key] for r in rows],marker='o',label=model)
            ax.set(title=key,xscale='log',xlabel='Perception histories');ax.axhline(.001 if key=='nll_std' else .002,color='black',linestyle=':');ax.legend()
    fig.suptitle('Training-only numerical gate, five integration seeds; not a behavioral fit')
    save(fig,output/'figs/integration_convergence.png')
    fig,axes=plt.subplots(1,len(args.models),figsize=(7*len(args.models),5),squeeze=False,layout='constrained')
    for ax,model in zip(axes[0],args.models):
        for particles in (64,256,1024,4096):
            rows=[r for r in results if r['model']==model and r['particles']==particles]
            steps=np.concatenate([r['prediction_steps'] for r in rows]);ess=np.concatenate([r['ess_fraction'] for r in rows])
            unique=np.unique(steps);medians=[np.median(ess[steps==t]) for t in unique];low=[np.quantile(ess[steps==t],.1) for t in unique]
            ax.plot(unique,medians,label=f'M={particles} median');ax.fill_between(unique,low,medians,alpha=.15)
        ax.set(title=model,xlabel='Prediction step (includes longest training trial)',ylabel='ESS / M',ylim=(0,1));ax.legend()
    save(fig,output/'figs/integration_ess_by_step.png')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
