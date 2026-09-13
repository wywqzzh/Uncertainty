#!/usr/bin/env python
"""Plot saved fold evaluations, never fit or load unseen behavioral data."""

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.descriptive.belief_prediction import common
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print('saved',path,flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=common.STUDY)
    parser.add_argument('--stage',default='00_baseline')
    parser.add_argument('--models',nargs='+',default=['R0'])
    args=parser.parse_args(argv)
    study=common.load_study(args.study)
    output=ROOT/study['output']/args.stage/'figs'
    folds=list(study['folds'])
    results={(model,fold):joblib.load(common.selection_path(study,args.stage,model,fold).with_name('evaluation.joblib'))
             for model in args.models for fold in folds}
    fig,axes=plt.subplots(3,len(folds),figsize=(6*len(folds),12),squeeze=False,layout='constrained')
    x=np.arange(len(args.models))
    colors=['#3976aa','#d18b32','#3a9973']
    for column,fold in enumerate(folds):
        for row,key in enumerate(('eye_top1','eye_top2','eye_nll_mean')):
            ax=axes[row,column]
            for i,subset in enumerate(('train','validation','development')):
                vals=[results[m,fold][subset][key] for m in args.models]
                bars=ax.bar(x+(i-1)*.24,vals,width=.23,color=colors[i],label=subset.upper())
                ax.bar_label(bars,labels=[f'{v:.1%}' if row<2 else f'{v:.3f}' for v in vals],fontsize=8)
            ax.set(title=f'{fold} | {key}',xticks=x,xticklabels=args.models)
            if row<2:
                ax.set_ylim(0,1)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else: ax.set_ylim(bottom=0)
            ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Chronological development validation | same V-selected checkpoint on A/V/D\n'
                 'No new blind test; old test sessions excluded')
    save(fig,output/'baseline_metrics.png' if args.stage=='00_baseline' else output/'prediction_comparison.png')
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,key in zip(axes,('trial_count','prediction_count')):
        for i,subset in enumerate(('train','validation','development')):
            ax.bar(np.arange(len(folds))+(i-1)*.24,[results[args.models[0],f][subset][key] for f in folds],
                   width=.23,color=colors[i],label=subset.upper())
        ax.set(title=key,xticks=np.arange(len(folds)),xticklabels=folds,ylim=(0,None))
    axes[0].legend()
    save(fig,output/'split_support.png')
    fig,axes=plt.subplots(2,len(folds),figsize=(6*len(folds),8),layout='constrained',squeeze=False)
    for c,fold in enumerate(folds):
        for ax,key in zip(axes[:,c],('step_top1','step_top2')):
            for model in args.models:
                values=results[model,fold]['development']
                ax.plot(np.arange(1,len(values[key])+1),values[key],marker='.',label=model)
            ax.set(title=f'{fold} | D {key}',xlabel='Fixation step',ylabel='Accuracy',ylim=(0,1))
            ax.legend()
    save(fig,output/'development_step_accuracy.png')
    fig,axes=plt.subplots(1,len(folds),figsize=(6*len(folds),5),layout='constrained',squeeze=False)
    for ax,fold in zip(axes[0],folds):
        for model in args.models:
            paths=common.result_path(study,args.stage,model,fold,study['seed']).parent.glob('*.joblib')
            values=sorted(joblib.load(p)['objective_mean'] for p in paths)
            ax.plot(np.arange(1,len(values)+1),values,label=model)
        ax.set(title=fold,xlabel='Fit rank',ylabel='TRAIN objective / prediction')
        ax.legend()
    save(fig,output/'ranked_objective.png')
    for model in args.models:
        values=[results[model,f]['development'] for f in folds]
        n=sum(v['prediction_count'] for v in values)
        print(model,'D predictions',n,'Top1',sum(v['trial_eye_hits1'].sum() for v in values)/n,
              'Top2',sum(v['trial_eye_hits2'].sum() for v in values)/n,
              'NLL',sum(v['eye_nll'] for v in values)/n,flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
