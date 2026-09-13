#!/usr/bin/env python
"""Plot frozen readout comparisons and training-supported function diagnostics."""

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.compare import save
from scripts.descriptive.belief_prediction.readout.fit import states, stage_for
from uncertainty.benchmarks import belief_readout as br
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def location(kind):
    if kind=='R0': return '00_baseline','R0'
    if kind=='B0': return '01_readout','R5'
    return stage_for(kind),kind


def paired_statistics(evaluations, models, folds):
    sessions={model:{session:row for fold in folds
                    for session,row in evaluations[model,fold]['development']['per_session'].items()}
              for model in models}
    keys=sorted(sessions[models[0]])
    counts=np.array([sessions[models[0]][s]['prediction_count'] for s in keys])
    rng=np.random.default_rng(20260913)
    draws=rng.integers(len(keys),size=(2000,len(keys)))
    result={}
    for model in models:
        if set(sessions[model]) != set(keys) or any(sessions[model][s]['prediction_count']!=counts[i] for i,s in enumerate(keys)):
            raise ValueError('Paired comparisons require matching sessions/predictions.')
        result[model]={}
        for metric in ('eye_top1','eye_top2','eye_nll_mean'):
            delta=np.array([sessions[model][s][metric]-sessions[models[0]][s][metric] for s in keys])
            boot=(delta[draws]*counts[draws]).sum(1)/counts[draws].sum(1)
            result[model][metric]=(float(np.average(delta,weights=counts)),np.quantile(boot,[.025,.975]))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=common.STUDY)
    parser.add_argument('--models',nargs='+',default=['R0','R1','R2','R3','R4','R5'])
    parser.add_argument('--stage',default='01_readout')
    parser.add_argument('--selection-stage')
    parser.add_argument('--baseline-stage',default='00_baseline')
    args=parser.parse_args(argv)
    study=common.load_study(args.study)
    folds=list(study['folds']);models=args.models
    def source_location(kind):
        if kind=='R0': return args.baseline_stage,'R0'
        stage,source=location(kind)
        return args.selection_stage or stage,source
    evaluations={(kind,fold):joblib.load(common.selection_path(study,*source_location(kind),fold).with_name('evaluation.joblib'))
                 for kind in models for fold in folds}
    output=ROOT/study['output']/args.stage/'figs'
    fig,axes=plt.subplots(3,3,figsize=(20,13),layout='constrained')
    for c,fold in enumerate(folds):
        for row,key in enumerate(('eye_top1','eye_top2','eye_nll_mean')):
            ax=axes[row,c]
            for i,(subset,color) in enumerate(zip(('train','validation','development'),('#3976aa','#ce8531','#339475'))):
                values=[evaluations[k,fold][subset][key] for k in models]
                ax.bar(np.arange(len(models))+(i-1)*.25,values,width=.24,color=color,label=subset)
            ax.set(title=f'{fold} | {key}',xticks=np.arange(len(models)),xticklabels=models,ylim=(0,1 if row<2 else None))
            if row<2:ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis='y',alpha=.2)
    axes[0,0].legend()
    fig.suptitle('Same V-selected model on A / V / chronological development D\nOld test excluded; not a new blind test')
    save(fig,output/'prediction_comparison.png')
    paired=paired_statistics(evaluations,models,folds)
    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for ax,key in zip(axes,('eye_top1','eye_top2','eye_nll_mean')):
        means=np.array([paired[k][key][0] for k in models])
        intervals=np.array([paired[k][key][1] for k in models])
        ax.bar(np.arange(len(models)),means,color='#3976aa')
        # CI need not straddle the point estimate in a small cluster bootstrap.
        ax.vlines(np.arange(len(models)),intervals[:,0],intervals[:,1],color='black')
        ax.scatter(np.arange(len(models)),means,color='black',s=12)
        ax.axhline(0,color='black',linewidth=.8)
        ax.set(title=f'D {key}: difference from {models[0]}',xticks=np.arange(len(models)),xticklabels=models)
        if key!='eye_nll_mean':ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('Paired session bootstrap 95% intervals, 2,000 resamples; only six D sessions')
    save(fig,output/'paired_development_gain.png')
    fig,axes=plt.subplots(2,3,figsize=(19,9),layout='constrained')
    for c,fold in enumerate(folds):
        for ax,key in zip(axes[:,c],('step_top1','step_top2')):
            for kind in models:
                r=evaluations[kind,fold]['development'];supported=r['step_count']>=20
                ax.plot(np.arange(1,len(supported)+1)[supported],r[key][supported],marker='.',label=kind)
            ax.set(title=f'{fold} {key}',xlabel='Fixation step (at least 20 predictions)',ylim=(0,1));ax.legend(fontsize=8)
    save(fig,output/'development_step_accuracy.png')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    medians=[];counts=[]
    for kind in models:
        stage,sourcekind=location(kind)
        fits=[]
        for fold in folds:
            budget=joblib.load(common.selection_path(study,*source_location(kind),fold))['count']
            patterns=[sourcekind] if kind=='R0' else [f'{sourcekind}-reg-*']
            for pattern in patterns:
                for path in (ROOT/study['output']/stage).glob(f'{pattern}/{fold}/data/*/*.joblib'):
                    result=joblib.load(path)
                    if result['fit_seed']<study['seed']+budget:
                        fits.append(result)
        medians.append(np.median([r['fit_seconds'] for r in fits]))
        selected=common.load_selected(study,*source_location(kind),folds[0])
        counts.append(selected['parameter_count'])
        values=[evaluations[kind,f]['development'] for f in folds];n=sum(v['prediction_count'] for v in values)
        top1=sum(v['trial_eye_hits1'].sum() for v in values)/n
        top2=sum(v['trial_eye_hits2'].sum() for v in values)/n
        nll=sum(v['eye_nll'] for v in values)/n
        print(kind,'D_n',n,'top1',top1,'top2',top2,'nll',nll,'delta',paired[kind],flush=True)
    for ax,values,label in zip(axes,(medians,counts),('Observed fit seconds (median; pool sizes differ)','Fitted policy parameters; +3 shared anchor parameters')):
        ax.bar(models,values,color='#339475');ax.set(title=label,ylim=(0,None))
    save(fig,output/'computation_and_capacity.png')
    fig,axes=plt.subplots(2,3,figsize=(18,10),layout='constrained')
    for ax,fold in zip(axes[0],folds):
        for kind in models:
            row=evaluations[kind,fold]['development'];count=row['calibration_count'];valid=count>0
            x=row['calibration_confidence_sum'][valid]/count[valid]
            y=row['calibration_hit_sum'][valid]/count[valid]
            ax.plot(x,y,marker='.',label=kind)
        ax.plot([0,1],[0,1],linestyle=':',color='black')
        ax.set(title=f'{fold} | D calibration',xlabel='Mean maximum probability',ylabel='Observed Top-1',xlim=(0,1),ylim=(0,1));ax.legend()
    briers=[];eces=[];equal=[];weighted=[]
    for kind in models:
        rows=[evaluations[kind,fold]['development'] for fold in folds];n=sum(r['prediction_count'] for r in rows)
        briers.append(sum(r['brier']*r['prediction_count'] for r in rows)/n)
        eces.append(np.abs(sum(r['calibration_hit_sum'] for r in rows)-sum(r['calibration_confidence_sum'] for r in rows)).sum()/n)
        equal.append(np.mean([v['eye_top1'] for r in rows for v in r['per_session'].values()]))
        weighted.append(sum(r['eye_top1']*r['prediction_count'] for r in rows)/n)
    for ax,values,title in zip(axes[1,:2],[briers,eces],['D Brier: 14-class squared error sum','D calibration error: 10 equal-width bins']):
        ax.bar(models,values,color='#3976aa');ax.set(title=title,ylim=(0,None))
    ax=axes[1,2]
    ax.bar(np.arange(len(models))-.2,weighted,.38,label='prediction weighted',color='#3976aa')
    ax.bar(np.arange(len(models))+.2,equal,.38,label='session equal',color='#339475')
    ax.set(title='D Top-1 weighting check',xticks=np.arange(len(models)),xticklabels=models,ylim=(0,1));ax.legend()
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('Frozen V-selected checkpoints, chronological development D\nCalibration excludes empty bins; not a new blind test')
    save(fig,output/'probability_quality.png')
    if all(k in models for k in ('B0','B1','B2','B3')):
        fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
        pairs=[('B0','B1'),('B3','B2')]
        for ax,key in zip(axes,('eye_top1','eye_top2','eye_nll_mean')):
            for i,(summary,full) in enumerate(pairs):
                point,interval=paired_statistics(evaluations,[summary,full],folds)[full][key]
                ax.bar(i,point,color='#3976aa')
                ax.vlines(i,*interval,color='black')
            ax.axhline(0,color='black',linewidth=.8)
            ax.set(title=key,xticks=[0,1],xticklabels=['B1 - B0 (707 vs 702)','B2 - B3 (1598 vs 1605)'])
            if key!='eye_nll_mean':ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.suptitle('Capacity-matched full-belief minus summary input, same 20-start budget\nD session-bootstrap 95% intervals; not a new blind test')
        save(fig,output/'capacity_matched_gain.png')
    local=[k for k in models if k in ('R1','R2','R3')]
    if local:
        fig,axes=plt.subplots(len(local),3,figsize=(16,4*len(local)),squeeze=False,layout='constrained')
        x=np.linspace(0,1,101);basis=br.hinge_basis(x)
        for row,kind in enumerate(local):
            for fold in folds:
                r=common.load_selected(study,*source_location(kind),fold)
                full=np.zeros({'R1':6,'R2':9,'R3':18}[kind]);full[r['columns']]=r['theta'][:len(r['columns'])]
                for c,label in enumerate(('Value / 6','Entropy','(Path advantage + 15) / 30')):
                    if c==2 and kind=='R1':continue
                    values=basis@full[c*3:c*3+3];values-=values[50]
                    axes[row,c].plot(x,values,label=fold)
                    axes[row,c].set(title=f'{kind} | {label}',ylabel='Centered logit contribution',xlabel=label)
                    axes[row,c].legend()
        fig.suptitle('Shared node functions, V-selected parameters; curves include extrapolation, not behavioral proof')
        save(fig,output/'readout_functions.png')
    if 'R3' in models:
        fig,axes=plt.subplots(2,3,figsize=(17,9),layout='constrained')
        for c,fold in enumerate(folds):
            r=common.load_selected(study,*source_location('R3'),fold)
            state=states(study,fold,'train',dict(config=r['config'],params=r['anchor_params']))
            entropy=state['entropy'].ravel();margin=((br.path_advantage(state['means'],state['geometry'].paths)+15)/30).ravel()
            h_edges=np.linspace(*np.quantile(entropy,[.01,.99]),26);m_edges=np.linspace(*np.quantile(margin,[.01,.99]),26)
            support,_,_=np.histogram2d(entropy,margin,bins=(h_edges,m_edges))
            h=br.hinge_basis((h_edges[1:]+h_edges[:-1])/2)-r['interaction_center'][0]
            m=br.hinge_basis((m_edges[1:]+m_edges[:-1])/2)-r['interaction_center'][1]
            full=np.zeros(18);full[r['columns']]=r['theta'][:len(r['columns'])]
            surface=h@full[9:].reshape(3,3)@m.T
            surface=np.ma.masked_where(support<10,surface)
            for row,values in enumerate((surface,np.log1p(support))):
                im=axes[row,c].pcolormesh(m_edges,h_edges,values,shading='auto',cmap='coolwarm' if row==0 else 'viridis')
                axes[row,c].set(title=f'{fold} | '+('H x M interaction' if row==0 else 'log(1 + TRAIN node-state count)'),xlabel='Scaled path advantage',ylabel='Entropy')
                fig.colorbar(im,ax=axes[row,c])
        fig.suptitle('Training-supported interaction; bins with <10 node-states masked')
        save(fig,output/'entropy_path_interaction.png')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
