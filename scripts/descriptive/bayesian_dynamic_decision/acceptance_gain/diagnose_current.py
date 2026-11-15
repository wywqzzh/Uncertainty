"""Frozen-belief mechanism checks; TRAIN fits, VALIDATION reports, no TEST."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import json
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    CONFIRMATION_OUTPUT, load_model, condition_snapshot, prepare_conditions)
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.diagnose import evaluate, threshold_gradients
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.diagnose_representation import fit_linear

ROOT = CONFIRMATION_OUTPUT / 'xixi_bhv/forgetting'
OUT = ROOT / 'diagnosis/current_mechanism'

@torch.no_grad()
def extract(model, record, device):
    prepared, tensors = prepare_conditions(record, ('train', 'validation'), device)
    frames, choices = [], []
    for condition, (dataset, data) in enumerate(prepared.items()):
        net = condition_snapshot(model, record['config'], data['geometry'], condition)
        for subset, batch in tensors[dataset].items():
            for start in range(0, len(batch.lengths), 128):
                part = batch.select(slice(start, start + 128))
                beliefs = net.belief(part.value_indices, part.fixations, part.lengths)
                times = torch.arange(beliefs.shape[1], device=device)[None].expand(beliefs.shape[:2])
                active = times <= part.lengths[:, None]
                end = (times == part.lengths[:, None])[active]
                prev = torch.cat((part.fixations.new_zeros((len(part.lengths), 1)), part.fixations), 1)[active]
                state = beliefs[active]
                fix = net.fixation_head(net.state_features(state, prev))
                dv = net.decision_values(state, fix)
                _, entropy = net.belief.statistics(state)
                cert = 1 - entropy
                top = cert.topk(2, dim=-1).values
                pmf = net.path_rewards.reward_distributions(state)
                path_h = -(pmf * pmf.clamp_min(1e-300).log()).sum(-1) / np.log(16)
                best = dv['path_evidence'].argmax(-1)
                ci = torch.arange(len(state), device=device)
                m = dv['path_evidence'].amax(-1)
                gain = dv['exploration_gain']
                score = net.stop_bias + net.acceptance_weight*m - net.gain_weight*gain + net.confirmation_weight*top[:, 0]
                columns = dict(time=times[active], terminal=end, previous=prev, m=m, gain=gain,
                    confirmation=top[:, 0], second_confirmation=top[:, 1], mean_confirmation=cert.mean(-1),
                    best_path_certainty=1-path_h[ci, best], max_path_certainty=1-path_h.amin(-1),
                    certainty_gap=top[:, 0]-top[:, 1], qmax=dv['good_probability'].amax(-1),
                    qmin=dv['good_probability'].amin(-1), score=score,
                    acceptance_term=net.acceptance_weight*m, gain_term=-net.gain_weight*gain,
                    confirmation_term=net.confirmation_weight*top[:, 0])
                row = pd.DataFrame({k:v.cpu().numpy() for k,v in columns.items()})
                row['dataset'], row['subset'] = dataset, subset
                row['trial'] = torch.arange(start,start+len(part.lengths),device=device)[:,None].expand_as(times)[active].cpu().numpy()
                row['weight'] = 1/(5*len(batch.lengths))
                frames.append(row)
                terminal_pmf = pmf[end].cpu().numpy()
                choices.append(dict(dataset=dataset,subset=subset,pmf=terminal_pmf,
                    target=part.choices.cpu().numpy(),last=prev[end].cpu().numpy(),
                    weight=np.full(len(part.lengths),1/(5*len(batch.lengths)))))
            print('extracted', dataset, subset, flush=True)
    return pd.concat(frames,ignore_index=True),choices,tensors


def stop_probes(frame):
    frame['confirmation_change'] = frame.groupby(['dataset','subset','trial']).confirmation.diff().fillna(0.)
    frame['confirmation_squared'] = frame.confirmation**2
    frame['acceptance_confirmation'] = frame.m*frame.confirmation
    frame['relative_gain'] = frame.gain/expit(-frame.m)
    train=frame.subset.eq('train').to_numpy()
    specs=dict(confirmation_only=['confirmation'], current=['m','gain','confirmation'],
        plus_second=['m','gain','confirmation','second_confirmation'],
        plus_mean=['m','gain','confirmation','mean_confirmation'],
        plus_path=['m','gain','confirmation','best_path_certainty'],
        replace_confirmation=['m','gain','best_path_certainty'],
        plus_change=['m','gain','confirmation','confirmation_change'],
        plus_curvature=['m','gain','confirmation','confirmation_squared'],
        plus_interaction=['m','gain','confirmation','acceptance_confirmation'],
        relative_gain=['m','relative_gain','confirmation'])
    rows,pars=[],{}
    for name, cols in specs.items():
        x=frame[cols].to_numpy()
        pred,pars[name]=fit_linear(x[train],frame.terminal.to_numpy()[train],frame.weight.to_numpy()[train])
        pars[name]['columns']=cols
        score=pred(x)
        for ds in frame.dataset.unique():
            keep=(~train)&frame.dataset.eq(ds).to_numpy()
            vals=evaluate(frame.loc[keep],score[keep]); vals['stopping_nll']*=5
            rows.append(dict(probe=name,dataset=ds,**vals))
    pd.DataFrame(rows).to_csv(OUT/'stop_probes.csv',index=False)
    (OUT/'stop_probe_parameters.json').write_text(json.dumps(pars,indent=2))
    print('STOP',pd.DataFrame(rows).groupby('probe')[['stopping_nll','terminal_accuracy','continue_accuracy']].mean().to_string(),flush=True)


def choice_probes(parts, model, device):
    groups={}
    for subset in ('train','validation'):
        selected=[p for p in parts if p['subset']==subset]
        groups[subset]={k:torch.as_tensor(np.concatenate([p[k] for p in selected]),device=device) for k in ('pmf','target','weight')}
        groups[subset]['dataset']=np.concatenate([np.repeat(p['dataset'],len(p['target'])) for p in selected])
    rewards=torch.arange(3,19,dtype=torch.float64,device=device)
    A=float(model.reward_threshold.detach());tau=float(model.choice_temperature.detach())
    rows,parameters=[],{}
    # Small frozen-belief probes: optimize TRAIN NLL, never pick settings on VALIDATION.
    for name in ('saved','temperature_only','free_threshold','free_smoothing','reward_residual','path_bias'):
        initial=[A,np.log(.5),np.log(tau),0.,*([0.]*7)]
        vector=torch.tensor(initial,dtype=torch.float64,device=device,requires_grad=True)
        indices={'saved':[],'temperature_only':[2],'free_threshold':[0,2],
                 'free_smoothing':[0,1,2],'reward_residual':[2,3], 'path_bias':[2,*range(4,11)]}[name]
        mask=torch.zeros_like(vector);mask[indices]=1
        origin=vector.detach().clone()
        def logits(pmf):
            v=origin+mask*(vector-origin)
            margin=(rewards-v[0])/v[1].exp()
            q=pmf@margin.sigmoid(); qc=pmf@(-margin).sigmoid()
            logits=(q.log()-qc.log())/v[2].exp()
            logits=logits+v[3]*(pmf@rewards)
            if name=='path_bias':
                logits=logits+torch.cat((v[4:11],v.new_zeros(1)))
            return logits
        if indices:
            opt=torch.optim.LBFGS([vector],max_iter=150,tolerance_grad=1e-9,tolerance_change=1e-11,line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad(); g=groups['train']; score=logits(g['pmf'])
                loss=(torch.nn.functional.cross_entropy(score,g['target'],reduction='none')*g['weight']).sum()
                loss.backward();return loss
            opt.step(closure)
        parameters[name]=(origin+mask*(vector-origin)).detach().cpu().tolist()
        with torch.no_grad():
            for subset,g in groups.items():
                scores=logits(g['pmf']); nll=torch.nn.functional.cross_entropy(scores,g['target'],reduction='none').cpu().numpy()
                acc=(scores.argmax(-1)==g['target']).cpu().numpy()
                for ds in np.unique(g['dataset']):
                    ix=g['dataset']==ds
                    rows.append(dict(probe=name,subset=subset,dataset=ds,nll=float(nll[ix].mean()),accuracy=float(acc[ix].mean())))
        print('choice',name,parameters[name],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'choice_probes.csv',index=False)
    (OUT/'choice_probe_parameters.json').write_text(json.dumps(parameters,indent=2))
    print(pd.DataFrame(rows).query('subset=="validation"').groupby('probe')[['nll','accuracy']].mean().to_string(),flush=True)


def summaries(frame):
    val=frame[frame.subset=='validation']; rows=[]
    for (ds,terminal),part in val.groupby(['dataset','terminal']):
        row=dict(dataset=ds,terminal=bool(terminal),n=len(part),qmax_gt_99=float((part.qmax>.99).mean()),qmin_gt_99=float((part.qmin>.99).mean()))
        for name in ('qmax','m','gain','confirmation','second_confirmation','acceptance_term','gain_term','confirmation_term','score'):
            row.update({f'{name}_{q}':float(part[name].quantile(v)) for q,v in [('p10',.1),('median',.5),('p90',.9)]})
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'signal_ranges.csv',index=False)
    conditional=[]
    for ds,part in val.groupby('dataset'):
        for selected,group in [('all',part),('terminal',part[part.terminal]),('continue',part[~part.terminal])]:
            for name in ('acceptance_term','gain_term','confirmation_term'):
                conditional.append(dict(dataset=ds,group=selected,term=name,sd=float(group[name].std()),mean=float(group[name].mean())))
    pd.DataFrame(conditional).to_csv(OUT/'contribution_scale.csv',index=False)


def main():
    torch.set_num_threads(1);device='cuda'; OUT.mkdir(parents=True,exist_ok=True)
    checkpoint=ROOT/'joint_seed-1234.joblib'
    model,_,record=load_model(checkpoint,device)
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    scope=OUT/'scope.json'
    if scope.exists():
        assert json.loads(scope.read_text())['checkpoint_sha256']==digest, 'Checkpoint changed; use a new diagnostic output directory.'
    cache=OUT/'frozen_features.joblib'
    if cache.exists():
        frame,parts=joblib.load(cache)
    else:
        frame,parts,tensors=extract(model,record,device)
        threshold_gradients(model,record,device).to_csv(OUT/'threshold_gradients.csv',index=False)
        joblib.dump((frame,parts),cache,compress=3)
    for ds,part in frame[frame.subset=='validation'].groupby('dataset'):
        score=evaluate(part,part.score.to_numpy())['stopping_nll']*5
        assert abs(score-record['validation']['conditions'][ds]['stopping_time_nll_mean'])<1e-10
    summaries(frame);stop_probes(frame);choice_probes(parts,model,device);fixation_probes()
    scope.write_text(json.dumps(dict(best_epoch=record['best_epoch'],checkpoint=str(checkpoint),checkpoint_sha256=digest,
        test_opened=False,production_changed=False,notes='Frozen-belief exploratory TRAIN-only probes; VALIDATION is reused and no generalization gain is claimed.'),indent=2))

@torch.no_grad()
def fixation_features(model, record, device):
    prepared,tensors=prepare_conditions(record,('train','validation'),device)
    chunks=[]
    for cond,(ds,data) in enumerate(prepared.items()):
        net=condition_snapshot(model,record['config'],data['geometry'],cond)
        paths=net.path_rewards.path_nodes+1
        child=torch.zeros(15,14,dtype=torch.float64,device=device)
        child[0,paths[:,0]-1]=1
        child[paths[:,:-1],paths[:,1:]-1]=1
        for subset,batch in tensors[ds].items():
            for start in range(0,len(batch.lengths),128):
                part=batch.select(slice(start,start+128))
                b=net.belief(part.value_indices,part.fixations,part.lengths)[:,:-1]
                time=torch.arange(b.shape[1],device=device)[None]
                active=time<part.lengths[:,None]
                prev=torch.cat((part.fixations.new_zeros((len(part.lengths),1)),part.fixations[:,:-1]),1)
                mu,_=net.belief.statistics(b[active]); s=prev[active]
                logits=net.fixation_head(net.state_features(b[active],s))
                gain=net.node_gains(b[active])
                current=mu.gather(1,(s-1).clamp_min(0)[:,None]).squeeze(1)-3.5
                reward_child=current[:,None]*child[s]*(s>0)[:,None]
                counts=torch.nn.functional.one_hot((part.fixations-1).clamp_min(0),14).cumsum(1)
                before=torch.cat((torch.zeros_like(counts[:,:1]),counts[:,:-1]),1)
                novelty=(before[active]==0).double()
                chunks.append(dict(dataset=ds,subset=subset,logits=logits.cpu().numpy(),
                    features=torch.stack((gain,reward_child,novelty),-1).cpu().numpy(),
                    target=(part.fixations[active]-1).cpu().numpy(),
                    weight=np.full(int(active.sum()),1/(5*len(batch.lengths)*record['train_mean_length'][ds]))))
            print('fixation extracted',ds,subset,flush=True)
    return chunks


def fixation_probes():
    device='cuda'; model,_,record=load_model(ROOT/'joint_seed-1234.joblib',device)
    path=OUT/'fixation_features.joblib'
    if path.exists(): parts=joblib.load(path)
    else:
        parts=fixation_features(model,record,device);joblib.dump(parts,path,compress=3)
    groups={}
    for sub in ('train','validation'):
        selected=[p for p in parts if p['subset']==sub]
        groups[sub]={k:torch.as_tensor(np.concatenate([p[k] for p in selected]),device=device) for k in ('logits','features','target','weight')}
        groups[sub]['dataset']=np.concatenate([np.repeat(p['dataset'],len(p['target'])) for p in selected])
    rows=[];parameters={}
    for name,idx in dict(saved=[],gain=[0],reward_child=[1],novelty=[2],combined=[0,1,2]).items():
        w=torch.zeros(3,device=device,dtype=torch.float64,requires_grad=True)
        mask=torch.zeros_like(w);mask[idx]=1
        def scores(g): return g['logits']+(g['features']*(w*mask)).sum(-1)
        if idx:
            opt=torch.optim.LBFGS([w],max_iter=100,tolerance_grad=1e-9,tolerance_change=1e-11,line_search_fn='strong_wolfe')
            def closure():
                opt.zero_grad();g=groups['train'];nll=torch.nn.functional.cross_entropy(scores(g),g['target'],reduction='none')
                loss=(nll*g['weight']).sum();loss.backward();return loss
            opt.step(closure)
        parameters[name]=(w*mask).detach().cpu().tolist()
        with torch.no_grad():
            for sub,g in groups.items():
                score=scores(g);nll=torch.nn.functional.cross_entropy(score,g['target'],reduction='none').cpu().numpy()
                acc=(score.argmax(-1)==g['target']).cpu().numpy()
                for ds in np.unique(g['dataset']):
                    keep=g['dataset']==ds
                    rows.append(dict(probe=name,subset=sub,dataset=ds,nll=float(nll[keep].mean()),accuracy=float(acc[keep].mean())))
    pd.DataFrame(rows).to_csv(OUT/'fixation_probes.csv',index=False)
    (OUT/'fixation_probe_parameters.json').write_text(json.dumps(parameters,indent=2))
    print(pd.DataFrame(rows).query('subset=="validation"').groupby('probe')[['nll','accuracy']].mean().to_string(),flush=True)

if __name__=='__main__': main()

