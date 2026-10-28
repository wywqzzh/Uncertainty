"""Candidate metrics with the existing joint baseline; no evaluation or refitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import CANDIDATES, LABELS, OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import OUTPUT as BASELINE, GROUPS, checkpoint_path
from scripts.descriptive.bayesian_dynamic_decision.plot import save

def run(output, group, subset):
    rows, counts, information = [], [], []
    paths = [('Baseline', checkpoint_path(BASELINE, group, False))]
    paths += [(LABELS[c], checkpoint_path(output/c, group, False)) for c in CANDIDATES]
    reference = joblib.load(paths[0][1])
    for label, path in paths:
        record = joblib.load(path)
        if record['split'] != reference['split']:
            raise ValueError(f'Trial splits differ: {path}')
        if subset == 'test' and record['evaluation_stage'] != 'test_finalized':
            raise ValueError(f'TEST remains closed: {path}')
        for dataset, metrics in record[subset]['conditions'].items():
            rows.append(dict(model=label, dataset=dataset, parameters=record['parameter_count'],
                best_epoch=record['best_epoch'], **{key: metrics[key] for key in
                    ('fixation_top1','fixation_top2','stop_top1','terminal_stop_top1','choice_top1','choice_top2',
                     'fixation_nll_mean','stopping_time_nll_mean','choice_nll_mean','selection_score')}))
        if subset == 'test':
            counts.append(pd.read_csv(path.parent/'simulation_counts.csv').assign(model=label))
            information.append(pd.read_csv(path.parent/'information_criteria.csv').assign(model=label))
    folder = output/'comparison'/group
    folder.mkdir(parents=True,exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder/f'{subset}_metrics.csv',index=False)
    aggregate = table.groupby('model',sort=False)[['fixation_top1','stop_top1','terminal_stop_top1',
        'choice_top1','selection_score']].mean()
    baseline = aggregate.loc['Baseline']
    summary = dict(subset=subset, averaging='equal weight across five conditions', models={})
    for label,values in aggregate.iterrows():
        selected=table[table.model==label].iloc[0]
        summary['models'][label]=dict(parameters=int(selected.parameters),best_epoch=int(selected.best_epoch),
            mean_metrics=values.to_dict(),nll_difference_vs_baseline=float(values.selection_score-baseline.selection_score),
            accuracy_difference_pp={key:float(100*(values[key]-baseline[key])) for key in
                ('fixation_top1','stop_top1','terminal_stop_top1','choice_top1')})
    (folder/f'{subset}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if counts:
        pd.concat(counts).to_csv(folder/'simulation_counts.csv',index=False)
        pd.concat(information).to_csv(folder/'information_criteria.csv',index=False)
        pd.concat(counts).groupby(['model','dataset'],sort=False)[['wasserstein','total_variation',
            'jensen_shannon','truncation_fraction']].mean().to_csv(folder/'simulation_distance_means.csv')
    datasets = reference['config']['model']['joint_contrast']['datasets']
    fig, axes = plt.subplots(5,4,figsize=(19,19),layout='constrained',sharey=True)
    columns = [('fixation_top1','Fixation'),('stop_top1','Overall STOP'),
               ('terminal_stop_top1','Terminal STOP'),('choice_top1','Choice')]
    palette = ['#666666','#0072B2','#D55E00','#009E73']
    for row,dataset in enumerate(datasets):
        part = table[table.dataset==dataset]
        for col,(key,title) in enumerate(columns):
            ax=axes[row,col]
            ax.bar(np.arange(len(part)),part[key],color=palette)
            ax.set(title=f'{dataset}\n{title}',xticks=range(4),xticklabels=['Base','A','B','C'],ylim=(0,1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle(f'{group} · {subset.upper()} · validation-selected checkpoints')
    save(fig,folder/f'1_prediction_{subset}.png')
    manifest = output/'batch'/group/'protected_results.json'
    if manifest.exists():
        protected=json.loads(manifest.read_text())
        changed=[]
        for name,expected in protected.items():
            path=ROOT/name
            if not path.exists():
                changed.append(name)
                continue
            digest=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=expected:changed.append(name)
        (folder/'preserved_results_check.json').write_text(json.dumps(
            dict(checked=len(protected),changed=changed,passed=not changed),indent=2)+'\n')
        if changed:raise RuntimeError(f'Protected results changed: {changed}')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--group',choices=GROUPS,default='xixi_bhv')
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    run(args.output,args.group,'test' if args.test else 'validation')
