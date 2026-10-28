"""Joint-style diagnostics for finalized A/B candidates, without baseline comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, load_dataset, make_tensors, select_trials, simulation_path,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import (
    matrix, observation_accuracy, plot_observation, plot_predictions, plot_stop_probabilities,
    row_normalized, save,
)
from scripts.descriptive.bayesian_dynamic_decision.mechanism import plot_observable
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive import analyze as individual
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive import evidence_by_contrast as contrast_paths
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive import evidence_by_length as length
from scripts.descriptive.bayesian_dynamic_decision.race.joint import evidence
from scripts.descriptive.bayesian_dynamic_decision.race.joint.figures import publish_figures, OBSERVABLE_NAMES
from scripts.descriptive.bayesian_dynamic_decision.race.joint.report import condition_record, plot_training
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import (
    OUTPUT, LABELS, checkpoint_path, condition_snapshot, load_model,
)

SEEDS = evidence.SEEDS
CONDITIONS = tuple(evidence.COLORS)
METRICS = (('fixation_top1','Fixation top1'), ('stop_top1','Overall STOP top1'),
           ('terminal_stop_top1','Terminal STOP top1'), ('choice_top1','Choice top1'))


def condition_label(contrast):
    return 'Reference' if contrast == 'reference' else f'c={contrast}'


def condition_folder(contrast):
    return 'reference' if contrast == 'reference' else f'c{contrast}'


def save_evidence(fig, path, note):
    fig.supxlabel(note, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.parent/(path.name+'.pdf'), facecolor='white')
    save(fig, path.parent/(path.name+'.png'))


def length_trajectories(snapshot, frame, config, simulations, data, folder):
    cache = data/'evidence_trajectories.joblib'
    if cache.exists():
        observed = joblib.load(cache)
    else:
        prepared = load_dataset(data.name, config, split={'analysis': frame.trial_uid.to_list()})
        batch = make_tensors(prepared, config, 'cpu')['analysis']
        parts = []
        for start in range(0, len(frame), 32):
            part = batch.select(slice(start,start+32))
            part.fixations = part.fixations[:, :int(part.lengths.max())]
            paths = contrast_paths.inferred_paths(snapshot,part)
            # Pad endpoint arrays to the common task-batch width before concatenating.
            width = batch.fixations.shape[1]+2-paths['evidence'].shape[1]
            paths['evidence'] = np.pad(paths['evidence'],((0,0),(0,width),(0,0)),constant_values=np.nan)
            paths['times'] = np.pad(paths['times'],((0,0),(0,width)),constant_values=np.nan)
            parts.append(paths)
        observed = {key:np.concatenate([part[key] for part in parts]) for key in parts[0]}
        joblib.dump(observed,cache,compress=3)
    runs = [('Observed',observed,-1)] + [('Simulated',contrast_paths.simulation_paths(sim),seed)
                                       for sim,seed in zip(simulations,SEEDS)]
    labels = length.group_labels(max(int(paths['lengths'].max()) for _,paths,_ in runs))
    tables, counts = [], []
    for source,paths,seed in runs:
        chosen = dict(paths,evidence=contrast_paths.path_signals(paths['evidence'],paths['choices'])[...,0])
        tables.append(length.trajectory_means(chosen,labels,progress=False,seed=seed).assign(source=source))
        for index,label in enumerate(labels):
            counts.append(dict(source=source,seed=seed,group=label,
                trials=int(((length.length_groups(paths['lengths'])==index)&~paths['truncated']).sum())))
    table, counts = pd.concat(tables,ignore_index=True), pd.DataFrame(counts)
    table.to_csv(data/'length_trajectory_means.csv',index=False)
    counts.to_csv(data/'length_groups.csv',index=False)
    fig,axes = plt.subplots(1,2,figsize=(15,6),layout='constrained',sharey=True)
    colors = plt.colormaps['viridis'](np.linspace(.05,.85,len(labels)))
    for ax,source in zip(axes,('Observed','Simulated')):
        part = table[table.source==source]
        for label,color in zip(labels,colors):
            curve = part[part.group==label].groupby('x')[['total','n']].sum()
            n = int(counts.loc[(counts.source==source)&(counts.group==label),'trials'].sum())
            mean = (curve.total/curve.n.replace(0,np.nan)).where(curve.n>=max(10,np.ceil(.05*n)))
            if mean.notna().any(): ax.plot(curve.index,mean,color=color,label=f'T={label}',lw=1.5)
        ax.axhline(float(snapshot.boundary),color='#555555',ls=':')
        ax.set(title=source,xlabel='Decision intervals from onset',ylabel='Chosen-path evidence')
        ax.legend(fontsize=7,ncol=3,frameon=False)
        ax.grid(alpha=.12)
    save_evidence(fig,folder/'4.2_chosen_evidence_by_time',
        'Still-running trials; two-fixation groups; at least 10 trials and 5% of group.\n'
        'Observed: posterior given T and choice; simulated: three seeds. Time is not seconds.')


def exact_length(saved, folder, data):
    trajectories = saved['trial_trajectories']
    grid, lengths = trajectories['grid'], trajectories['observed_lengths']
    runs = [('Observed',lengths,np.zeros(len(lengths),dtype=bool),trajectories['observed'])]
    runs += [('Simulated',part['lengths'],part['truncated'],
              np.divide(part['values'],part['weights'],out=np.zeros_like(part['values']),where=part['weights']>0))
             for part in trajectories['simulations']]
    groups = sorted(set(np.concatenate([run[1] for run in runs])))
    colors = dict(zip(groups,plt.colormaps['turbo'](np.linspace(.05,.95,len(groups)))))
    fig,axes = plt.subplots(1,2,figsize=(16,7),layout='constrained',sharey=True)
    rows = []
    for ax,source in zip(axes,('Observed','Simulated')):
        for count in groups:
            values, ids = [], []
            for name,ls,truncated,paths in runs:
                if name != source: continue
                keep = (ls==count)&~truncated
                values.append(paths[keep]); ids.append(np.flatnonzero(keep))
            values,ids = np.concatenate(values),np.concatenate(ids)
            n = len(np.unique(ids))
            if not n: continue
            # Repeated seeds remain clustered by task for the mean.
            clustered = np.stack([values[ids==i].mean(0) for i in np.unique(ids)])
            mean = clustered.mean(0)
            low,high = np.quantile(values,[.1,.9],axis=0) if n>1 else np.full((2,len(grid)),np.nan)
            keep = grid <= count+1.5
            ax.plot(grid[keep],mean[keep],color=colors[count],label=f'T={count}, n={n}',lw=1.4)
            ax.fill_between(grid[keep],low[keep],high[keep],color=colors[count],alpha=.15,lw=0)
            rows.extend(dict(source=source,length=int(count),x=float(x),mean=float(m),q10=float(lo),q90=float(hi),tasks=n)
                        for x,m,lo,hi in zip(grid,mean,low,high))
        ax.axhline(1,color='#555555',ls=':')
        ax.set(title=source,xlabel='Decision intervals from onset',ylabel='Chosen evidence / boundary')
        ax.legend(fontsize=6,ncol=3,frameon=False); ax.grid(alpha=.12)
    pd.DataFrame(rows).to_csv(data/'exact_length_stopped.csv',index=False)
    save_evidence(fig,folder/'4.2_chosen_evidence_by_time_exact_stopped',
        'Exact fixation-count cohorts; stopped evidence held at B. Lines: task means; bands: 10–90% trial quantiles.\n'
        'Observed: conditional posterior, not neural measurements. Three simulation seeds; truncated runs excluded.')


def analyze_condition(task):
    output,candidate,group,index,staging = task
    torch.set_num_threads(1)
    candidate_root = output/candidate
    path = checkpoint_path(candidate_root,group,False)
    model,geometry,record = load_model(path)
    if record['evaluation_stage']!='test_finalized': raise ValueError('Finalize before plotting.')
    dataset = record['config']['model']['joint_contrast']['datasets'][index]
    print(f'{candidate}: joint-style report {dataset}',flush=True)
    snapshot = condition_snapshot(model,record['config'],geometry,index)
    view = condition_record(record,snapshot,dataset)
    view['state_dict']['belief.q_near'] = float(snapshot.belief.q_near)
    view['state_dict']['belief.log_gamma'] = snapshot.belief.log_gamma.detach().numpy()[0]
    data,folder = path.parent/'data'/dataset, Path(staging)/condition_folder(CONDITIONS[index])
    folder.mkdir(parents=True,exist_ok=True)
    frame = select_trials(joblib.load(DATASET_PATHS[dataset]),dataset,record['config']['data']['yaya_reveal_radius'])
    simulations = [joblib.load(simulation_path(path.parent/'data',dataset,seed=seed)
                              .with_name(f'candidate_state_seed-{seed}.joblib')) for seed in SEEDS]
    prediction = joblib.load(data/'test_prediction.joblib')
    plot_predictions(view['test'],dataset,folder)
    from types import SimpleNamespace
    plot_stop_probabilities(prediction,SimpleNamespace(lengths=np.asarray(view['test']['trial_fixation_count'])),folder)
    metrics = view['test']
    fig,axes = plt.subplots(1,4,figsize=(15,4.5),layout='constrained',sharey=True)
    for ax,(key,title) in zip(axes,METRICS):
        bars = ax.bar([0],[metrics[key]],color='#0072B2',width=.6)
        ax.bar_label(bars,labels=[f'{metrics[key]*100:.1f}'],padding=4)
        ax.set(title=title,xticks=[],ylim=(0,1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,folder/'1.3_prediction_accuracy.png',f'TEST · {dataset} · {LABELS[candidate]}')
    fig,ax = plt.subplots(figsize=(6,5),layout='constrained')
    matrix(ax,row_normalized(metrics['choice_confusion']),'Choice prediction','Predicted path','Observed path')
    save(fig,folder/'1.4_choice_confusion.png')
    individual.plot_stop_by_length({LABELS[candidate]:view},folder,data)
    plot_observation(view,folder)
    individual.plot_counts({'Real':frame.fixation_seq.map(len).to_numpy(),
                            **{f'Simulation {seed}':sim.lengths for seed,sim in zip(SEEDS,simulations)}},folder)
    individual.plot_revisits(frame,{'Simulated':path.parent/'data'},SEEDS,folder,data,dataset)
    with TemporaryDirectory(prefix='candidate-observable-') as tmp:
        plot_observable.plot_dataset(joblib.load(data/'observable/observable_metrics.joblib'),dataset,Path(tmp))
        publish_figures(Path(tmp)/dataset,folder,names=OBSERVABLE_NAMES)
    individual.plot_evidence(frame,snapshot,simulations[0],folder)
    length_trajectories(snapshot,frame,record['config'],simulations,data,folder)
    saved = evidence.analyze_stopped_condition((candidate_root,group,'no_forgetting',dataset,64,2026),
        loader=load_model,snapshot_factory=condition_snapshot,simulation_prefix='candidate',retain_trials=True)
    saved['table'].to_csv(data/'stopped_evidence.csv',index=False)
    saved['speed'].to_csv(data/'drift_speed.csv',index=False)
    if index==4: exact_length(saved,folder,data)
    return dataset


def plot_network(model,folder):
    for prefix,filename in (('drift','2.3_drift_readout_weights'),('fixation','2.4_fixation_weights'),
                            ('hidden','2.6_hidden_layer_transition')):
        layers = [(name,layer) for name,layer in model.named_modules()
                  if isinstance(layer,torch.nn.Linear) and
                  ((prefix=='drift' and name in ('drift_encoder.0','drift_head')) or
                   (prefix=='fixation' and name.startswith('fixation')) or
                   (prefix=='hidden' and name.startswith('drift_encoder.') and name!='drift_encoder.0'))]
        fig,axes = plt.subplots(len(layers),1,figsize=(14,3.5*len(layers)),layout='constrained',squeeze=False)
        for ax,(name,layer) in zip(axes[:,0],layers):
            weights = layer.weight.detach().numpy()
            limit = max(float(np.abs(weights).max()),1e-12)
            im = ax.imshow(weights,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
            ax.set(title=f'{name}: {weights.shape[1]} → {weights.shape[0]}',xlabel='Input feature / hidden unit',ylabel='Output unit')
            fig.colorbar(im,ax=ax,shrink=.8)
        save(fig,folder/(filename+'.png'))


def evidence_summary(saved,folder,stats):
    table = pd.concat([item['table'].assign(contrast=contrast) for contrast,item in zip(CONDITIONS,saved)])
    speed = pd.concat([item['speed'].assign(contrast=contrast) for contrast,item in zip(CONDITIONS,saved)])
    table.to_csv(stats/'stopped_evidence.csv',index=False); speed.to_csv(stats/'drift_speed.csv',index=False)
    completed = table[(table.signal=='Chosen')&(table.completed_fraction>=1-1e-12)]
    maximum = float(np.ceil(completed.groupby(['source','contrast']).x.min().max()))
    fig,axes = plt.subplots(2,2,figsize=(15,11),layout='constrained',sharey=True)
    for row,source in enumerate(('Simulated','Inferred')):
        for col,signal in enumerate(('Chosen','Unchosen')):
            ax = axes[row,col]
            for contrast,color in evidence.COLORS.items():
                part = table[(table.source==source)&(table.signal==signal)&(table.contrast==contrast)]
                part = part[part.x<=maximum]
                ax.plot(part.x,part['mean'],color=color,label=condition_label(contrast),lw=2)
                ax.fill_between(part.x,part['mean']-part['sem'],part['mean']+part['sem'],color=color,alpha=.1,lw=0)
            ax.axhline(1,color='#555555',ls=':'); ax.axhline(0,color='#aaaaaa',lw=.7)
            ax.set(title=f'{"Simulated" if source=="Simulated" else "Observed-history posterior"} · {signal}',
                   xlabel='Decision intervals from onset',ylabel='Evidence / boundary',xlim=(0,maximum))
            ax.legend(fontsize=8,frameon=False); ax.grid(alpha=.12)
    save_evidence(fig,folder/'4.1_contrast_evidence',
        'Fixed completed-trial cohort; hold terminal evidence after STOP. Bands: task-cluster ±1 SEM.\n'
        'Observed posterior conditions on T and choice; terminal hits are imposed. Time is not seconds.')
    fig,axes = plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for ax,signal in zip(axes,('Chosen','Unchosen')):
        for i,(contrast,color) in enumerate(evidence.COLORS.items()):
            for source,offset,marker in (('Inferred',-.12,'o'),('Simulated',.12,'s')):
                p = speed[(speed.signal==signal)&(speed.source==source)&(speed.contrast==contrast)].iloc[0]
                error = np.array([[p['mean']-p.ci_low],[p.ci_high-p['mean']]])
                ax.errorbar(i+offset,p['mean'],yerr=error,color=color,fmt=marker,
                            mfc='white' if source=='Inferred' else color,capsize=3)
        ax.set(title=signal,xticks=range(5),xticklabels=[condition_label(c) for c in CONDITIONS],
               xlabel='Contrast',ylabel='Mean drift / decision interval')
        ax.tick_params(axis='x',rotation=25); ax.axhline(0,color='#999999',lw=.7)
    save_evidence(fig,folder/'4.2_drift_speed',
        'Open circles: observed histories; squares: simulated. Per-trial integral(v)/duration, including terminal partial interval.\n'
        'Bars: task-bootstrap 95% CI; three simulation seeds clustered by task.')
    fig,axes = plt.subplots(1,2,figsize=(14,6),layout='constrained')
    rows,counts = [], []
    for contrast,item in zip(CONDITIONS,saved):
        real = item['trial_speed'].query("source == 'Inferred'")
        simulation = item['trial_trajectories']['simulations'][0]
        keep = ~simulation['truncated']
        counts.append(dict(contrast=contrast,real_tasks=len(real),simulated_tasks=len(keep),
                           paired_tasks=int(keep.sum()),excluded_pairs=int((~keep).sum())))
        for source,values in (('Observed',real[['chosen_drift','other_drift']].to_numpy()),('Simulated',simulation['speed'])):
            for j,signal in enumerate(('Chosen','Unchosen')):
                rows.append(pd.DataFrame(dict(trial_uid=real.trial_uid.to_numpy()[keep],contrast=contrast,
                    source=source,signal=signal,drift=values[keep,j])))
    trials = pd.concat(rows,ignore_index=True)
    summaries = []
    for ax,signal in zip(axes,('Chosen','Unchosen')):
        for i,(contrast,color) in enumerate(evidence.COLORS.items()):
            for source,offset,marker in (('Observed',-.19,'o'),('Simulated',.19,'s')):
                values = trials.loc[(trials.signal==signal)&(trials.source==source)&(trials.contrast==contrast),'drift'].to_numpy()
                q05,q25,q75,q95 = np.quantile(values,[.05,.25,.75,.95]); x=i+offset
                violin = ax.violinplot(values,positions=[x],widths=.32,showextrema=False)
                for body in violin['bodies']:
                    body.set_facecolor(color); body.set_edgecolor(color); body.set_alpha(.16 if source=='Observed' else .4)
                ax.vlines(x,q05,q95,color=color,lw=1); ax.vlines(x,q25,q75,color=color,lw=4)
                ax.plot(x,values.mean(),marker,color=color,mfc='white' if source=='Observed' else color)
                summaries.append(dict(contrast=contrast,source=source,signal=signal,n=len(values),mean=values.mean(),
                                      sd=values.std(ddof=1),q05=q05,q25=q25,q75=q75,q95=q95))
        ax.set(title=signal,xticks=range(5),xticklabels=[condition_label(c) for c in CONDITIONS],ylabel='Trial mean drift')
        ax.tick_params(axis='x',rotation=25); ax.axhline(0,color='#999999',lw=.7)
    trials.to_csv(stats/'drift_distribution_trials.csv',index=False)
    pd.DataFrame(summaries).to_csv(stats/'drift_distribution_summary.csv',index=False)
    pd.DataFrame(counts).to_csv(stats/'drift_distribution_counts.csv',index=False)
    save_evidence(fig,folder/'4.3_drift_distribution',
        'Open circles: observed-history posterior mean; squares: seed1234 simulation; same paired tasks.\n'
        'Markers: means; thick lines: 25–75%; thin lines: 5–95% trial quantiles, not confidence intervals.')


def plot_summary(output,candidate,group,staging):
    path = checkpoint_path(output/candidate,group,False)
    model,geometry,record = load_model(path)
    datasets = record['config']['model']['joint_contrast']['datasets']
    folder,stats = Path(staging)/'summary',path.parent/'analysis'
    folder.mkdir(parents=True,exist_ok=True); stats.mkdir(exist_ok=True)
    plot_training(record,folder)
    (folder/'1.6_training_history.png').rename(folder/'1.2_training_history.png')
    plot_network(model,folder)
    fig,axes = plt.subplots(1,4,figsize=(17,5),layout='constrained',sharey=True)
    for ax,(key,title) in zip(axes,METRICS):
        values = [record['test']['conditions'][d][key] for d in datasets]
        bars = ax.bar(range(5),values,color=list(evidence.COLORS.values()))
        ax.bar_label(bars,labels=[f'{v*100:.1f}' for v in values],padding=3,fontsize=8)
        ax.set(title=title,xticks=range(5),xticklabels=[condition_label(c) for c in CONDITIONS],ylim=(0,1))
        ax.tick_params(axis='x',rotation=30); ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig,folder/'1.1_prediction_accuracy.png','TEST; five conditions; validation-selected checkpoint.')
    fig,ax = plt.subplots(figsize=(8,5),layout='constrained')
    for index,(contrast,color) in enumerate(evidence.COLORS.items()):
        snapshot = condition_snapshot(model,record['config'],geometry,index)
        distance = np.linspace(0,geometry.distances.max(),200)
        q = observation_accuracy(distance,geometry.distances.max(),q_near=float(snapshot.belief.q_near),
            a_far=float(snapshot.belief.a_far),gamma=float(snapshot.belief.gamma))
        ax.plot(distance,q,color=color,label=condition_label(contrast))
    ax.set(title='Observation function',xlabel='Distance',ylabel='q(d)',ylim=(0,1.1)); ax.legend(frameon=False)
    save(fig,folder/'2.1_observation_function.png')
    fig,axes = plt.subplots(1,5,figsize=(21,4.5),layout='constrained',sharex=True,sharey=True)
    saved = []
    for ax,dataset,contrast in zip(axes,datasets,CONDITIONS):
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]),dataset,record['config']['data']['yaya_reveal_radius'])
        real = frame.fixation_seq.map(len).to_numpy()
        simulated = [joblib.load(simulation_path(path.parent/'data',dataset,seed=s)).fixation_seq.map(len).to_numpy() for s in SEEDS]
        x = np.arange(max(int(v.max()) for v in [real,*simulated])+1)
        probability = np.stack([np.bincount(v,minlength=len(x))/len(v) for v in simulated])
        ax.plot(x,np.bincount(real,minlength=len(x))/len(real),'o-',color='#333333',ms=3,label='Real')
        ax.plot(x,probability.mean(0),'o--',color='#0072B2',ms=3,label='Simulated')
        ax.fill_between(x,probability.min(0),probability.max(0),color='#0072B2',alpha=.15)
        ax.set(title=condition_label(contrast),xlabel='Fixation count',ylabel='Proportion'); ax.yaxis.set_major_formatter(PercentFormatter(1))
        saved.append(joblib.load(path.parent/'data'/dataset/'stopped_evidence.joblib'))
    axes[0].legend(frameon=False)
    save(fig,folder/'3.1_fixation_count_distributions.png','Mean and range of three simulation seeds; range is not a confidence interval.')
    evidence_summary(saved,folder,stats)
    (stats/'parameters.json').write_text(json.dumps(model.parameters_summary(),indent=2)+'\n')


def run(output,candidates,group,workers):
    for candidate in candidates:
        path = checkpoint_path(output/candidate,group,False)
        status = json.loads((path.parent/'analysis_status.json').read_text())
        if status['stage']!='complete': raise ValueError('Complete candidate evaluation and simulation first.')
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with TemporaryDirectory(prefix=f'candidate-{candidate}-') as tmp:
            tasks = [(output,candidate,group,i,tmp) for i in range(5)]
            with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool:
                list(pool.map(analyze_condition,tasks))
            plot_summary(output,candidate,group,tmp)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==before
            if len(list(Path(tmp).rglob('*.png')))!=76 or len(list(Path(tmp).rglob('*.pdf')))!=9:
                raise ValueError('Incomplete candidate figures; previous figures retained.')
            destination = output/candidate/'figs'
            new = {destination/p.relative_to(tmp) for p in Path(tmp).rglob('*') if p.suffix in ('.png','.pdf')}
            old = [p for p in destination.rglob('*') if p.suffix in ('.png','.pdf')]
            for source in Path(tmp).rglob('*'):
                if source.suffix not in ('.png','.pdf'): continue
                target = destination/source.relative_to(tmp)
                target.parent.mkdir(parents=True,exist_ok=True)
                temporary = target.with_suffix(target.suffix+'.tmp')
                temporary.write_bytes(source.read_bytes()); temporary.replace(target)
            for p in old:
                if p not in new: p.unlink()
            for p in sorted(destination.rglob('*'),key=lambda p:len(p.parts),reverse=True):
                if p.is_dir() and not any(p.iterdir()): p.rmdir()
        done = dict(stage='complete',candidate=candidate,layout='joint-style-single-candidate',
                    checkpoint_sha256=before,figures=len(list(destination.rglob('*.png'))),
                    pdfs=len(list(destination.rglob('*.pdf'))),figure_root=str(destination),
                    model_scope='This candidate only; no baseline or other model comparisons.')
        (path.parent/'report_status.json').write_text(json.dumps(done,indent=2)+'\n')
        print(json.dumps(done),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--candidates',nargs='+',choices=('full_belief','deeper_network'),default=['full_belief','deeper_network'])
    parser.add_argument('--group',choices=('xixi_bhv','yaya_mvb'),default='xixi_bhv')
    parser.add_argument('--max-workers',type=int,default=5)
    args = parser.parse_args()
    run(args.output,args.candidates,args.group,args.max_workers)
