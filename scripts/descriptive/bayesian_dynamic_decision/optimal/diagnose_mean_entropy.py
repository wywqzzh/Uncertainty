"""Read-only choice swaps and budget-selection audit; never opens TEST."""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.optimal_policy import MeanEntropyPolicy, rollout
from scripts.descriptive.bayesian_dynamic_decision.optimal.common import prepare, write_json
from scripts.descriptive.bayesian_dynamic_decision.optimal.mean_entropy import OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.optimal.budget import OUTPUT as BASELINE


@torch.no_grad()
def simulate(actor, environment, data, subset, seeds):
    outputs=[]
    for c,item in enumerate(data):
        part=item['subsets'][subset]
        values=part['values']
        chunks=[]
        for seed in seeds:
            generator=torch.Generator(device=values.device).manual_seed(seed+c*100000)
            for start in range(0,len(values),256):
                hidden=values[start:start+256]
                result=rollout(actor,environment,hidden,
                    torch.full((len(hidden),),c,device=values.device,dtype=torch.long),
                    max_fixations=30,cost=0.,generator=generator)
                chunks.append({key:result[key].cpu() for key in
                               ('terminal_belief','lengths','choices','success')})
        outputs.append({key:torch.cat([v[key] for v in chunks]).numpy() for key in chunks[0]} |
                       dict(trial_ids=np.tile(part['trial_ids'],len(seeds))))
    return outputs


@torch.no_grad()
def terminal_statistics(actor,environment,item,saved,subset):
    part=item['subsets'][subset]
    lookup={int(key):i for i,key in enumerate(part['trial_ids'])}
    indices=[lookup[int(key)] for key in saved['trial_ids']]
    hidden=part['values'][indices]
    target=environment.optimal_paths(hidden).cpu().numpy()
    means,entropies,posterior,choices=[],[],[],[]
    beliefs=torch.as_tensor(saved['terminal_belief'],device=hidden.device)
    for batch in beliefs.split(256):
        pmf=actor.readout.path_rewards.reward_distributions(batch)
        means.append(((pmf@actor.readout.reward_levels-10.5)/7.5).cpu().numpy())
        entropies.append((-(pmf*pmf.clamp_min(torch.finfo(pmf.dtype).tiny).log()).sum(-1)/math.log(16.)).cpu().numpy())
        posterior.append(environment.choice(batch)[0].cpu().numpy())
        choices.append(actor.choice(batch)[0].cpu().numpy())
    return dict(target=target,mean=np.concatenate(means),entropy=np.concatenate(entropies),
                posterior=np.concatenate(posterior),mean_entropy=np.concatenate(choices))


def accuracy(target,choice):
    return float(target[np.arange(len(choice)),choice].mean())


def main():
    torch.set_num_threads(1)
    environment,data=prepare('cuda')
    actor=MeanEntropyPolicy(environment).to('cuda')
    selected=torch.load(OUTPUT/'selected.pt',map_location='cuda',weights_only=False)
    actor.load_state_dict(selected['state_dict'])
    destination=OUTPUT/'diagnostics'
    destination.mkdir(exist_ok=True)
    rows=[]
    stored={}
    for name,folder in [('old_policy',BASELINE),('original_readouts_selected',OUTPUT)]:
        records=[joblib.load(folder/'evaluation/stochastic'/f"{d['dataset']}.joblib") for d in data]
        for item,saved in zip(data,records):
            stats=terminal_statistics(actor,environment,item,saved,'validation')
            stored[name,item['dataset']]=stats
            same_rule=stats['posterior' if name=='old_policy' else 'mean_entropy']
            assert accuracy(stats['target'],same_rule)==float(saved['success'].mean())
            row=dict(policy=name,dataset=item['dataset'],mean_fixations=float(saved['lengths'].mean()),
                     zero_fixation_rate=float((saved['lengths']==0).mean()),
                     at_most_one_fixation_rate=float((saved['lengths']<=1).mean()))
            for rule in ('posterior','mean_entropy'):
                row[rule+'_optimal_rate']=accuracy(stats['target'],stats[rule])
            row['maximum_mean_optimal_rate']=accuracy(stats['target'],stats['mean'].argmax(-1))
            rows.append(row)
    pd.DataFrame(rows).to_csv(destination/'choice_swaps.csv',index=False)

    # Fit this one diagnostic scalar on newly generated TRAIN endpoints only.
    train=simulate(actor,environment,data,'train',[8401,8402])
    grid=np.unique(np.r_[np.linspace(0.,1.,201),float(actor.readout.entropy_weight)])
    grid_scores=[]
    train_stats=[]
    for item,saved in zip(data,train):
        stats=terminal_statistics(actor,environment,item,saved,'train')
        train_stats.append(stats)
        grid_scores.append([accuracy(stats['target'],(stats['mean']-weight*stats['entropy']).argmax(-1))
                            for weight in grid])
    scores=np.mean(grid_scores,axis=0)
    best=int(np.argmax(scores))
    weight=float(grid[best])
    calibration=[]
    for item in data:
        stats=stored['original_readouts_selected',item['dataset']]
        calibration.append(dict(dataset=item['dataset'],
            current_optimal_rate=accuracy(stats['target'],stats['mean_entropy']),
            train_selected_weight_optimal_rate=accuracy(stats['target'],(stats['mean']-weight*stats['entropy']).argmax(-1))))
    write_json(destination/'train_only_choice_scan.json',dict(
        selected_entropy_weight=weight,original_entropy_weight=float(actor.readout.entropy_weight),
        grid=list(map(float,grid)),train_mean_accuracy=scores.tolist(),validation=calibration,
        terminal_states_fixed=True,readouts_changed_on_disk=False,test_evaluated=False))

    progress=torch.load(OUTPUT/'progress.pt',map_location='cuda',weights_only=False)
    actor.load_state_dict(progress['state_dict'])
    latest=simulate(actor,environment,data,'validation',[6401,6402,6403])
    last_rows=[]
    for item,saved,budget in zip(data,latest,progress['budgets']):
        last_rows.append(dict(dataset=item['dataset'],optimal_rate=float(saved['success'].mean()),
            mean_fixations=float(saved['lengths'].mean()),budget=budget,
            relative_budget_error=float(saved['lengths'].mean()/budget-1)))
    histories=[r for r in progress['history'] if 'validation' in r]
    write_json(destination/'selection_audit.json',dict(
        selected_update=selected['best_update'],last_update=progress['update'],
        feasible_updates=[r['update'] for r in histories if r['rank'][0]],last_update_evaluation=last_rows,
        training_choice_parameters=actor.parameters_summary(),test_evaluated=False))
    print(json.dumps(dict(choice_swaps=rows,train_selected_weight=weight,
        choice_calibration=calibration,last_update=last_rows),indent=2),flush=True)


if __name__=='__main__':
    main()
