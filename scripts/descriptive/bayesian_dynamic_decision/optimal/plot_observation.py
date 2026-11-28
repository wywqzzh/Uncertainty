"""Plot the three frozen observation kernels used by the optimal agent."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from scripts.descriptive.bayesian_dynamic_decision.optimal.common import digest, SOURCE, CONDITIONS
from scripts.descriptive.bayesian_dynamic_decision.optimal.mean_entropy import GROUPED_OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot_choice_parameters import observation_accuracy


def compare_readouts(destination):
    """Read six retained fits; compare the three prospective sensory sources."""
    variants=('path_entropy','depth_weights','node_weights')
    labels=('Path mean–entropy','Six depth weights','Node weights')
    colors=('#555555','#0072b2','#d55e00')
    styles=('-','-','--')
    x=np.linspace(0.,1.,501)
    summary,curves,sources=[],[],{}
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),sharex=True,sharey=True,layout='constrained')
    for ax,variant,label in zip(axes,variants,labels):
        for (partition,dataset,condition_label),color,style in zip(CONDITIONS,colors,styles):
            path=SOURCE/partition/variant/'fit.joblib'
            before=digest(path)
            model,geometry,record=load_fitted_model(path,'cpu')
            c=record['config']['model']['joint_contrast']['datasets'].index(dataset)
            p=model.parameters_summary()
            maximum=float(geometry.distances.max())
            edge=float(geometry.distances[0,1])
            expected=observation_accuracy(geometry.distances[:,1:],maximum,p,c)
            kernel=model.belief.observation_kernels(c).detach().numpy()
            diagonal=kernel.diagonal(axis1=-2,axis2=-1)
            np.testing.assert_allclose(diagonal,np.repeat(expected[...,None],6,axis=-1),rtol=0,atol=2e-14)
            np.testing.assert_allclose(kernel.sum(-2),1.,rtol=0,atol=2e-14)
            y=observation_accuracy(x,1.,p,c)
            ax.plot(x,y,color=color,ls=style,lw=2.2,label=condition_label)
            summary.append(dict(model=variant,condition=condition_label,q_near=p['q_near'],a_far=p['a_far'],
                gamma=p['gamma'][c],at_fixation=float(y[0]),
                at_neighbor=float(observation_accuracy(edge,maximum,p,c)),at_farthest=float(y[-1]),
                memory_retention=p['memory_retention'],best_epoch=record['best_epoch'],checkpoint=str(path)))
            curves.extend(dict(model=variant,condition=condition_label,normalized_distance=float(d),
                               correct_category_probability=float(q)) for d,q in zip(x,y))
            sources[str(path)]=before
        ax.axhline(1/6,color='#999999',ls=':',lw=1,label='Chance (1/6)')
        ax.axvline(edge/maximum,color='#bbbbbb',ls=':',lw=1)
        ax.set(title=label,xlabel=r'Distance / maximum task distance ($d/d_{\max}$)',
               xlim=(0,1),ylim=(0,1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis='y',color='#eeeeee',lw=.7)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper right',frameon=False,fontsize=9)
    axes[0].set_ylabel('Correct reward-category probability')
    for extension in ('png','pdf'):
        fig.savefig(destination/f'observation_readout_comparison.{extension}',dpi=200)
    plt.close(fig)
    table=pd.DataFrame(summary)
    table.to_csv(destination/'observation_readout_parameters.csv',index=False)
    pd.DataFrame(curves).to_csv(destination/'observation_readout_curves.csv',index=False)
    for path,sha in sources.items():
        if digest(Path(path))!=sha:
            raise RuntimeError(f'Source checkpoint changed: {path}')
    print(table.drop(columns=['checkpoint']).to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=GROUPED_OUTPUT/'selected.pt')
    parser.add_argument('--output',type=Path,default=GROUPED_OUTPUT/'diagnostics')
    parser.add_argument('--compare-readouts',action='store_true',
                        help='Compare fitted sensory kernels of path, depth and node choice models.')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.compare_readouts:
        compare_readouts(args.output)
        return
    record=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    x=np.linspace(0.,1.,501)
    curves,summary=[],[]
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8.3,5.0),layout='constrained')
    for c,(source,color,style) in enumerate(zip(record['sources'],['#555555','#0072b2','#d55e00'],['-','-','--'])):
        path=ROOT/source['source']
        if digest(path)!=source['source_sha256']:
            raise ValueError(f'Source checkpoint has changed: {path}')
        _,geometry,_=load_fitted_model(path,'cpu')
        parameters=dict(source['parameters'],gamma=[source['parameters']['gamma']])
        maximum=float(geometry.distances.max())
        expected=observation_accuracy(geometry.distances[:,1:],maximum,parameters,0)
        diagonal=record['frozen_state']['kernels'][c].numpy().diagonal(axis1=-2,axis2=-1)
        np.testing.assert_allclose(diagonal,np.repeat(expected[...,None],6,axis=-1),rtol=0,atol=2e-14)
        y=observation_accuracy(x,1.,parameters,0)
        label=source['label']
        ax.plot(x,y,color=color,ls=style,lw=2.3,label=label)
        for d,p in zip(x,y):
            curves.append(dict(condition=label,normalized_distance=d,correct_category_probability=p))
        edge=float(geometry.distances[0,1])
        summary.append(dict(condition=label,q_near=parameters['q_near'],a_far=parameters['a_far'],
            gamma=parameters['gamma'][0],maximum_distance=maximum,edge_distance=edge,
            at_fixation=float(y[0]),at_neighbor=float(observation_accuracy(edge,maximum,parameters,0)),
            at_farthest=float(y[-1])))
    distances=np.unique(np.round(geometry.distances[:,1:]/maximum,10))
    ax.plot(distances,np.full_like(distances,.015),'|',color='#aaaaaa',ms=5,clip_on=False)
    ax.axhline(1/6,color='#999999',ls=':',lw=1,label='Chance (1/6)')
    ax.axvline(edge/maximum,color='#bbbbbb',ls=':',lw=1)
    ax.text(edge/maximum+.01,.03,'Adjacent nodes',fontsize=9,color='#666666')
    ax.set(xlabel=r'Distance / maximum task distance ($d/d_{\max}$)',
           ylabel='Correct reward-category probability',xlim=(0,1),ylim=(0,1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis='y',color='#eeeeee',lw=.7)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right',frameon=False,fontsize=10)
    for extension in ('png','pdf'):
        fig.savefig(args.output/f'frozen_observation_functions.{extension}',dpi=200)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(args.output/'frozen_observation_curves.csv',index=False)
    table=pd.DataFrame(summary)
    table.to_csv(args.output/'frozen_observation_parameters.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    main()
