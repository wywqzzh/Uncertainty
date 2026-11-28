"""Optimize correct choices under condition-wise monkey TRAIN observation budgets."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.optimal_policy import OptimalPolicy, ppo_update
from scripts.descriptive.bayesian_dynamic_decision.optimal.common import (
    CONDITIONS, prepare, training_batch, source_manifest,
    evaluate, digest, write_json, save_checkpoint,
)

SCHEMA = 'bayesian-dynamic-decision-optimal-budget-v1'
OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_optimal_policy/xixi_three_conditions/monkey_mean_budget'


def dual_step(costs, mean_lengths, budgets, rate):
    """Lagrange multipliers ascend only using generated TRAIN episode lengths."""
    return (costs+rate*(mean_lengths-budgets)).clamp_min(0.)


def selection_rank(validation, budgets, tolerance):
    lengths = np.array([row['mean_fixations'] for row in validation['conditions']])
    distance = float(np.max(np.abs(lengths/np.asarray(budgets)-1)))
    feasible = distance <= tolerance
    # Predefined near-budget band; never optimize this band against observed VALIDATION lengths.
    return (int(feasible), validation['mean']['optimal_rate'] if feasible else -distance,
            -distance if feasible else validation['mean']['optimal_rate'])


def analyze(actor, environment, data, record, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    evaluations = {}
    for name, greedy in [('stochastic', False), ('deterministic', True)]:
        evaluations[name] = evaluate(actor, environment, data, seeds=[6401,6402,6403],
            max_fixations=args.max_fixations, cost=0., greedy=greedy,
            save=args.output/'evaluation'/name)
    rows = []
    for c, item in enumerate(data):
        row = evaluations['stochastic']['conditions'][c]
        rows.append(dict(dataset=item['dataset'], label=item['label'],
            monkey_train_mean=record['budgets'][c],
            monkey_validation_mean=item['subsets']['validation']['observed_mean_fixations'],
            model_mean=row['mean_fixations'], optimal_rate=row['optimal_rate'], mean_regret=row['mean_regret'],
            truncated_rate=row['truncated_rate'], selected_cost=record['best_costs'][c],
            relative_budget_error=row['mean_fixations']/record['budgets'][c]-1))
    table = pd.DataFrame(rows)
    table.to_csv(args.output/'comparison.csv', index=False)
    selection_feasible=bool(record['best_rank'][0])
    evaluation_feasible=bool(table.relative_budget_error.abs().max()<=args.tolerance)
    write_json(args.output/'results.json', dict(schema_version=record['schema_version'], best_update=record['best_update'],
        budgets=record['budgets'], costs=record['best_costs'], subset='validation', test_evaluated=False,
        selection_budget_feasible=selection_feasible, evaluation_budget_feasible=evaluation_feasible,
        evaluations=evaluations, comparison=rows))
    figures = args.output/'figs'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'pdf.fonttype':42, 'savefig.dpi':180})
    def save(fig, name):
        for ext in ('png','pdf'):
            fig.savefig(figures/f'{name}.{ext}')
        plt.close(fig)
    history = [r for r in record['history'] if 'validation' in r]
    fig, axes = plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    for c, (_, _, label) in enumerate(CONDITIONS):
        epochs = [r['update'] for r in history]
        axes[0,c].plot(epochs,[r['validation']['conditions'][c]['mean_fixations'] for r in history],color='#0072b2')
        axes[0,c].axhline(record['budgets'][c],color='#333333',ls='--',label='Monkey TRAIN mean')
        axes[0,c].axhspan(record['budgets'][c]*(1-args.tolerance),record['budgets'][c]*(1+args.tolerance),
                         color='gray',alpha=.12)
        axes[0,c].set(title=label,ylabel='Mean fixation count')
        axes[0,c].legend(frameon=False,fontsize=9)
        axes[1,c].plot(epochs,[r['validation']['conditions'][c]['optimal_rate'] for r in history],color='#d55e00')
        axes[1,c].set(xlabel='PPO update',ylabel='Optimal-path selection',ylim=(0,1))
        axes[1,c].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in axes[:,c]:
            ax.axvline(record['best_update'],color='gray',ls=':',lw=1)
    save(fig,'1_budget_learning')
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    x = np.arange(3)
    for offset, key, label, color in [(-.16,'monkey_validation_mean','Monkey','#555555'),
            (.16,'model_mean','Budget policy','#0072b2')]:
        axes[0].bar(x+offset,table[key],width=.32,label=label,color=color)
    axes[0].set(ylabel='Mean fixation count',xticks=x,xticklabels=table.label)
    axes[0].legend(frameon=False)
    axes[1].bar(x,table['optimal_rate'],width=.5,label='Budget policy',color='#0072b2')
    axes[1].set(ylabel='Optimal-path selection',xticks=x,xticklabels=table.label,ylim=(0,1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False,loc='upper right',fontsize=9)
    save(fig,'2_budget_comparison')
    selected = pd.read_csv(args.output/'evaluation/stochastic/trials.csv')
    fig,axes = plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for c,item in enumerate(data):
        counts=selected.loc[selected.dataset==item['dataset'],'fixations'].to_numpy()
        frequencies=np.bincount(counts,minlength=args.max_fixations+1)/len(counts)
        axes[c].plot(np.arange(len(frequencies)),frequencies,'o-',ms=3,color='#0072b2',label='Budget policy')
        axes[c].axvline(item['subsets']['validation']['observed_mean_fixations'],color='#333333',ls='--',label='Monkey mean')
        axes[c].set(title=item['label'],xlabel='Fixation count',ylabel='Trial proportion',xlim=(-.5,args.max_fixations+.5))
        axes[c].yaxis.set_major_formatter(PercentFormatter(1))
        axes[c].legend(frameon=False,fontsize=9)
    save(fig,'3_fixation_distribution')
    write_json(args.output/'latest.json',dict(stage='complete',update=record['update'],best_update=record['best_update'],
        selection_budget_feasible=selection_feasible,evaluation_budget_feasible=evaluation_feasible,comparison=rows))
    print(json.dumps(dict(stage='complete',best_update=record['best_update'],comparison=rows)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--batch-per-condition',type=int,default=256)
    parser.add_argument('--max-fixations',type=int,default=30)
    parser.add_argument('--dual-rate',type=float,default=.0001)
    parser.add_argument('--tolerance',type=float,default=.1)
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    args=parser.parse_args()
    if args.updates<1 or args.max_fixations<1 or args.dual_rate<=0 or not 0<args.tolerance<1:
        parser.error('Expected positive updates, cap, dual rate and 0<tolerance<1.')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    environment,data=prepare(args.device)
    actor=OptimalPolicy(len(data)).to(args.device)
    optimizer=torch.optim.Adam(actor.parameters(),lr=3e-4)
    generator=torch.Generator(device=args.device).manual_seed(args.seed+20000)
    budgets=torch.tensor([d['subsets']['train']['observed_mean_fixations'] for d in data],device=args.device,dtype=torch.float64)
    costs=torch.full_like(budgets,.01)
    start=0
    args.output.mkdir(parents=True,exist_ok=True)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('resume','analyze_only','output')}
    record=dict(schema_version=SCHEMA,settings=settings,sources=source_manifest(data),
                budgets=budgets.cpu().tolist(),history=[],
                best_rank=(-1,-float('inf'),-float('inf')),best_update=0)
    checkpoint=args.output/'progress.pt'
    if args.resume or args.analyze_only:
        previous=torch.load(checkpoint,map_location=args.device,weights_only=False)
        if previous['schema_version']!=SCHEMA or previous['sources']!=record['sources'] or previous['budgets']!=record['budgets']:
            raise ValueError('Changed schema, sensory parameters, splits or budget.')
        for key,value in settings.items():
            if key not in ('updates','device') and value!=previous['settings'][key]:
                raise ValueError(f'Changed {key}.')
        record=previous
        actor.load_state_dict(record['state_dict'])
        optimizer.load_state_dict(record['optimizer'])
        generator.set_state(record['generator_state'].cpu())
        costs=torch.tensor(record['costs'],device=args.device,dtype=torch.float64)
        start=record['update']
    elif checkpoint.exists():
        raise FileExistsError(f'{checkpoint}; use --resume or a new output.')
    if args.analyze_only:
        selected=torch.load(args.output/'selected.pt',map_location=args.device,weights_only=False)
        if selected['schema_version']!=SCHEMA or selected['sources']!=record['sources']:
            raise ValueError('Selected checkpoint does not match the budget run.')
        if selected['best_update']!=record['best_update'] or selected['costs']!=record['best_costs']:
            raise ValueError('Selected checkpoint and training progress disagree.')
        for name,value in environment.state_dict().items():
            torch.testing.assert_close(value,selected['frozen_state'][name],atol=0,rtol=0)
        actor.load_state_dict(selected['state_dict'])
        analyze(actor,environment,data,record,args)
        return
    record['settings']=settings
    write_json(args.output/'config.json',dict(schema_version=SCHEMA,settings=settings,budgets=record['budgets'],
        sources=record['sources'],test_evaluated=False,
        objective='maximize mean optimal-choice rate subject to each TRAIN mean observation budget',
        selection=f'within {args.tolerance:.0%} of all TRAIN means: maximum VALIDATION accuracy; otherwise smallest maximum relative mismatch'))
    started=time.monotonic()
    def validation_row(update):
        result=evaluate(actor,environment,data,seeds=[5401,5402],max_fixations=args.max_fixations,cost=0.)
        rank=selection_rank(result,record['budgets'],args.tolerance)
        if rank>tuple(record['best_rank']):
            record.update(best_rank=rank,best_update=update,best_state=deepcopy(actor.state_dict()),best_costs=costs.cpu().tolist())
        return dict(validation=result,rank=rank)
    if start==0 and not args.analyze_only:
        row=dict(update=0,costs=costs.cpu().tolist(),**validation_row(0))
        record['history'].append(row)
        print(json.dumps(row),flush=True)
    if not args.analyze_only:
        for update in range(start+1,args.updates+1):
            used_costs=costs.clone()
            result,parts=training_batch(actor,environment,data,generator,args.batch_per_condition,args,costs=used_costs)
            losses=ppo_update(actor,optimizer,result['training'],entropy_weight=.002*max(0.,1-update/400),generator=generator)
            lengths=torch.tensor([r['mean_fixations'] for r in parts],device=args.device,dtype=torch.float64)
            costs=dual_step(costs,lengths,budgets,args.dual_rate)
            row=dict(update=update,train=parts,costs=used_costs.cpu().tolist(),next_costs=costs.cpu().tolist(),
                     losses=losses,elapsed_seconds=time.monotonic()-started)
            if update%25==0 or update==args.updates:
                row.update(validation_row(update))
                print(json.dumps(row),flush=True)
            record['history'].append(row)
            if update%10==0 or update==args.updates:
                record.update(update=update,state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),
                              generator_state=generator.get_state(),costs=costs.cpu().tolist())
                save_checkpoint(checkpoint,record)
                write_json(args.output/'latest.json',dict(update=update,best_update=record['best_update'],train=parts,costs=record['costs']))
        write_json(args.output/'history.json',record['history'])
    actor.load_state_dict(record['best_state'])
    save_checkpoint(args.output/'selected.pt',dict(schema_version=SCHEMA,state_dict=actor.state_dict(),
        frozen_state=environment.state_dict(),settings=settings,budgets=record['budgets'],costs=record['best_costs'],
        best_update=record['best_update'],sources=record['sources']))
    analyze(actor,environment,data,record,args)
    for item in record['sources']:
        if digest(ROOT/item['source'])!=item['source_sha256']:
            raise RuntimeError('Retained sensory checkpoint changed.')


if __name__=='__main__':
    main()
