"""Autonomous mean-entropy agent with the original fixation and confirmation STOP."""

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
import torch

from uncertainty.bayesian_dynamic_decision.optimal_policy import MeanEntropyPolicy, GroupedMeanEntropyPolicy, ppo_update
from scripts.descriptive.bayesian_dynamic_decision.optimal.common import (
    CONDITIONS, prepare, training_batch, source_manifest,
    evaluate, digest, write_json, save_checkpoint,
)
from scripts.descriptive.bayesian_dynamic_decision.optimal.budget import dual_step, selection_rank, analyze

SCHEMA = 'bayesian-dynamic-decision-optimal-mean-entropy-budget-v1'
OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_optimal_policy/xixi_three_conditions/mean_entropy_budget'
GROUPED_SCHEMA = 'bayesian-dynamic-decision-optimal-mean-entropy-grouped-band-v1'
GROUPED_OUTPUT = OUTPUT.with_name('mean_entropy_grouped_band')
NODE_SCHEMA = 'bayesian-dynamic-decision-optimal-node-weights-grouped-band-v1'
NODE_OUTPUT = OUTPUT.with_name('node_weights_grouped_band')


def band_dual_step(upper, lower, mean_lengths, budgets, rate, tolerance):
    """Two TRAIN-only multipliers; signed effective cost is upper minus lower."""
    upper = (upper+rate*(mean_lengths-budgets*(1+tolerance))).clamp_min(0.)
    lower = (lower+rate*(budgets*(1-tolerance)-mean_lengths)).clamp_min(0.)
    return upper, lower


def update_policy(actor, optimizer, choice_optimizer, result, generator, update):
    losses=ppo_update(actor,optimizer,result['training'],
                     entropy_weight=.002*max(0.,1-update/400),generator=generator)
    batch=result['choice_training']
    for _ in range(4):
        loss=actor.choice_loss(batch['beliefs'],batch['optimal_paths'],batch['condition'])
        choice_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.choice_parameters(),5.,error_if_nonfinite=True)
        choice_optimizer.step()
    return dict(ppo=losses,choice_loss=float(loss.detach()))


def checkpoint_state(record, actor, optimizer, choice_optimizer, generator, costs, update):
    record.update(update=update,state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),
                  choice_optimizer=choice_optimizer.state_dict(),generator_state=generator.get_state(),
                  costs=costs.cpu().tolist())


def save_selected(actor, environment, record, args):
    selected=dict(schema_version=record['schema_version'],state_dict=record['best_state'],
        frozen_state=environment.state_dict(),settings=record['settings'],budgets=record['budgets'],
        costs=record['best_costs'],best_update=record['best_update'],sources=record['sources'],
        architecture=record['architecture'])
    if 'best_dual_upper' in record:
        selected.update(dual_upper=record['best_dual_upper'],dual_lower=record['best_dual_lower'])
    save_checkpoint(args.output/'selected.pt',selected)


def comparison_report(actor, record, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import pandas as pd
    from scripts.descriptive.bayesian_dynamic_decision.optimal.budget import OUTPUT as baseline
    old=json.loads((baseline/'results.json').read_text())
    new=json.loads((args.output/'results.json').read_text())
    runs=[('Posterior / MLP policy',old,'#777777')]
    if record['schema_version']==NODE_SCHEMA:
        runs.append(('Mean-entropy / grouped',json.loads((GROUPED_OUTPUT/'results.json').read_text()),'#e69f00'))
        runs.append(('Node weights / grouped',new,'#0072b2'))
    elif record['schema_version']==GROUPED_SCHEMA:
        runs.append(('Mean-entropy / shared',json.loads((OUTPUT/'results.json').read_text()),'#e69f00'))
        runs.append(('Mean-entropy / grouped + band',new,'#0072b2'))
    else:
        runs.append(('Mean-entropy / original readouts',new,'#0072b2'))
    rows=[]
    for policy,result,_ in runs:
        for row in result['comparison']:
            rows.append(dict(policy=policy,**row))
    pd.DataFrame(rows).to_csv(args.output/'baseline_comparison.csv',index=False)
    write_json(args.output/'parameters.json',dict(parameters=actor.parameters_summary(),
        best_update=record['best_update'],best_rank=record['best_rank'],
        budget_feasible=bool(record['best_rank'][0]),test_evaluated=False))
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    x=np.arange(len(CONDITIONS))
    width=.8/len(runs)
    for i,(label,result,color) in enumerate(runs):
        offset=(i-(len(runs)-1)/2)*width
        items=result['comparison']
        axes[0].bar(x+offset,[r['optimal_rate'] for r in items],width=width*.95,label=label,color=color)
        axes[1].bar(x+offset,[r['model_mean'] for r in items],width=width*.95,label=label,color=color)
    axes[0].set(ylabel='Optimal-path selection',ylim=(0,1))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].errorbar(x,record['budgets'],yerr=np.asarray(record['budgets'])*args.tolerance,
                     fmt='_',capsize=4,color='black',zorder=5,label='TRAIN budget ±10%')
    axes[1].set_ylim(0,max(r['model_mean'] for _,result,_ in runs for r in result['comparison'])*1.45)
    axes[1].set_ylabel('Mean fixation count')
    for ax in axes:
        ax.set_xticks(x,[c[2] for c in CONDITIONS])
        ax.legend(frameon=False,fontsize=9)
    for ext in ('png','pdf'):
        fig.savefig(args.output/'figs'/f'4_baseline_comparison.{ext}')
    plt.close(fig)


def main(*, grouped=False, node_weights=False):
    parser=argparse.ArgumentParser(description='Autonomous 14-node-weight choice with grouped readouts and two-sided budgets.'
                                   if node_weights else __doc__)
    if node_weights and not grouped:
        raise ValueError('Node-weight agent uses independent No mask and shared mask readouts.')
    schema = NODE_SCHEMA if node_weights else GROUPED_SCHEMA if grouped else SCHEMA
    default_output = NODE_OUTPUT if node_weights else GROUPED_OUTPUT if grouped else OUTPUT
    parser.add_argument('--output',type=Path,default=default_output)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--updates',type=int,default=1000)
    parser.add_argument('--batch-per-condition',type=int,default=256)
    parser.add_argument('--max-fixations',type=int,default=30)
    parser.add_argument('--dual-rate',type=float,default=.0001)
    parser.add_argument('--tolerance',type=float,default=.1)
    parser.add_argument('--seed',type=int,default=1234)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--analyze-only',action='store_true')
    parser.add_argument('--smoke-test',action='store_true')
    args=parser.parse_args()
    if args.updates<1 or args.max_fixations<1 or args.dual_rate<=0 or not 0<args.tolerance<1:
        parser.error('Expected positive updates, cap, dual rate and 0<tolerance<1.')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    environment,data=prepare(args.device,limit=16 if args.smoke_test else None,
                             variant='node_weights' if node_weights else 'path_entropy')
    actor=(GroupedMeanEntropyPolicy if grouped else MeanEntropyPolicy)(environment,node_weights=node_weights).to(args.device)
    optimizer=torch.optim.Adam(actor.policy_parameters(),lr=3e-4)
    choice_optimizer=torch.optim.Adam(actor.choice_parameters(),lr=.001)
    generator=torch.Generator(device=args.device).manual_seed(args.seed+20000)
    budgets=torch.tensor([d['subsets']['train']['observed_mean_fixations'] for d in data],device=args.device,dtype=torch.float64)
    costs=torch.full_like(budgets,.01)
    upper,lower=costs.clone(),torch.zeros_like(costs)
    groups=list(actor.groups) if grouped else [actor]
    counts=dict(behavior_parameters=sum(p.numel() for group in groups for p in group.readout.parameters()),
                critic_parameters=sum(p.numel() for group in groups for p in group.value.parameters()))
    if args.smoke_test:
        started=time.monotonic()
        frozen=deepcopy(environment.state_dict())
        for update in range(1,4):
            result,parts=training_batch(actor,environment,data,generator,16,args,costs=costs,choice_targets=True)
            losses=update_policy(actor,optimizer,choice_optimizer,result,generator,update)
            if grouped:
                lengths=torch.tensor([r['mean_fixations'] for r in parts],device=args.device,dtype=torch.float64)
                upper,lower=band_dual_step(upper,lower,lengths,budgets,args.dual_rate,args.tolerance)
                costs=upper-lower
        for key,value in frozen.items():
            torch.testing.assert_close(value,environment.state_dict()[key],atol=0,rtol=0)
        print(json.dumps(dict(smoke='passed',seconds=time.monotonic()-started,
            **counts,metrics=parts,losses=losses)),flush=True)
        return
    start=0
    args.output.mkdir(parents=True,exist_ok=True)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('resume','analyze_only','output','smoke_test')}
    record=dict(schema_version=schema,settings=settings,sources=source_manifest(data),
                budgets=budgets.cpu().tolist(),history=[],
                best_rank=(-1,-float('inf'),-float('inf')),best_update=0)
    checkpoint=args.output/'progress.pt'
    if args.resume or args.analyze_only:
        previous=torch.load(checkpoint,map_location=args.device,weights_only=False)
        if previous['schema_version']!=schema or previous['sources']!=record['sources'] or previous['budgets']!=record['budgets']:
            raise ValueError('Changed schema, sensory parameters, splits or budget.')
        for key,value in settings.items():
            if key not in ('updates','device') and value!=previous['settings'][key]:
                raise ValueError(f'Changed {key}.')
        record=previous
        actor.load_state_dict(record['state_dict'])
        optimizer.load_state_dict(record['optimizer'])
        choice_optimizer.load_state_dict(record['choice_optimizer'])
        generator.set_state(record['generator_state'].cpu())
        costs=torch.tensor(record['costs'],device=args.device,dtype=torch.float64)
        if grouped:
            upper=torch.tensor(record['dual_upper'],device=args.device,dtype=torch.float64)
            lower=torch.tensor(record['dual_lower'],device=args.device,dtype=torch.float64)
            torch.testing.assert_close(costs,upper-lower,atol=0,rtol=0)
        start=record['update']
    elif checkpoint.exists():
        raise FileExistsError(f'{checkpoint}; use --resume or a new output.')
    if args.analyze_only:
        selected=torch.load(args.output/'selected.pt',map_location=args.device,weights_only=False)
        if selected['schema_version']!=schema or selected['sources']!=record['sources']:
            raise ValueError('Selected checkpoint does not match the budget run.')
        if selected['best_update']!=record['best_update'] or selected['costs']!=record['best_costs']:
            raise ValueError('Selected checkpoint and training progress disagree.')
        for name,value in environment.state_dict().items():
            torch.testing.assert_close(value,selected['frozen_state'][name],atol=0,rtol=0)
        actor.load_state_dict(selected['state_dict'])
        analyze(actor,environment,data,record,args)
        comparison_report(actor,record,args)
        return
    record['settings']=settings
    record['architecture']=dict(fixation=[43,14],stop='bias + policy node certainty + maximum path certainty',
                                choice='14 node value weights and 14 node entropy penalties' if node_weights
                                    else 'normalized path mean minus entropy',**counts,
                                choice_execution='argmax',observation='sampled',initialization='fresh')
    if grouped:
        record['architecture']['decision_groups']={'no_mask':[0],'mask':[1,2]}
    write_json(args.output/'config.json',dict(schema_version=schema,settings=settings,budgets=record['budgets'],
        sources=record['sources'],architecture=record['architecture'],test_evaluated=False,
        choice_loss='negative log total softmax mass on all truly optimal paths',
        choice_optimizer=dict(lr=.001,steps_per_update=4),
        budget_constraint='TRAIN mean band with upper and lower multipliers' if grouped else 'TRAIN mean upper bound',
        objective='maximize mean optimal-choice rate subject to each TRAIN mean observation budget',
        selection=f'within {args.tolerance:.0%} of all TRAIN means: maximum VALIDATION accuracy; otherwise smallest maximum relative mismatch'))
    started=time.monotonic()
    def validation_row(update):
        result=evaluate(actor,environment,data,seeds=[5401,5402],max_fixations=args.max_fixations,cost=0.)
        rank=selection_rank(result,record['budgets'],args.tolerance)
        if rank>tuple(record['best_rank']):
            record.update(best_rank=rank,best_update=update,best_state=deepcopy(actor.state_dict()),best_costs=costs.cpu().tolist())
            if grouped:
                record.update(best_dual_upper=upper.cpu().tolist(),best_dual_lower=lower.cpu().tolist())
        return dict(validation=result,rank=rank)
    def persist(update):
        checkpoint_state(record,actor,optimizer,choice_optimizer,generator,costs,update)
        if grouped:
            record.update(dual_upper=upper.cpu().tolist(),dual_lower=lower.cpu().tolist())
        save_checkpoint(checkpoint,record)
    if start==0:
        row=dict(update=0,costs=costs.cpu().tolist(),**validation_row(0))
        record['history'].append(row)
        persist(0)
        save_selected(actor,environment,record,args)
        print(json.dumps(row),flush=True)
    if not args.analyze_only:
        for update in range(start+1,args.updates+1):
            used_costs=costs.clone()
            result,parts=training_batch(actor,environment,data,generator,args.batch_per_condition,args,costs=used_costs,choice_targets=True)
            losses=update_policy(actor,optimizer,choice_optimizer,result,generator,update)
            lengths=torch.tensor([r['mean_fixations'] for r in parts],device=args.device,dtype=torch.float64)
            if grouped:
                upper,lower=band_dual_step(upper,lower,lengths,budgets,args.dual_rate,args.tolerance)
                costs=upper-lower
            else:
                costs=dual_step(costs,lengths,budgets,args.dual_rate)
            row=dict(update=update,train=parts,costs=used_costs.cpu().tolist(),next_costs=costs.cpu().tolist(),
                     losses=losses,elapsed_seconds=time.monotonic()-started)
            if grouped:
                row.update(next_dual_upper=upper.cpu().tolist(),next_dual_lower=lower.cpu().tolist())
            if update%25==0 or update==args.updates:
                row.update(validation_row(update))
                row['parameters']=actor.parameters_summary()
                save_selected(actor,environment,record,args)
                print(json.dumps(row),flush=True)
            record['history'].append(row)
            if update%10==0 or update%25==0 or update==args.updates:
                persist(update)
                write_json(args.output/'latest.json',dict(update=update,best_update=record['best_update'],train=parts,costs=record['costs']))
        write_json(args.output/'history.json',record['history'])
    actor.load_state_dict(record['best_state'])
    save_selected(actor,environment,record,args)
    analyze(actor,environment,data,record,args)
    comparison_report(actor,record,args)
    for item in record['sources']:
        if digest(ROOT/item['source'])!=item['source_sha256']:
            raise RuntimeError('Retained sensory checkpoint changed.')


if __name__=='__main__':
    main()
