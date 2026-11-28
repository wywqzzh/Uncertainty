"""Frozen task data, budget-policy batches and validation replay."""

import hashlib
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from uncertainty.bayesian_dynamic_decision.optimal_policy import FrozenObservation, rollout
from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset

SOURCE = ROOT/'exploration/bayesian_dynamic_decision_choice_confirmation_standard/xixi'
CONDITIONS = (('no_mask', 'Xixi5_dedup', 'No mask'),
              ('mask', 'Xixi_mask_bhv-c1_dedup', 'c=1'),
              ('mask', 'Xixi_mask_bhv-c0.25_dedup', 'c=0.25'))
METRICS = ('optimal_rate', 'mean_fixations', 'mean_regret', 'mean_return', 'truncated_rate')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def save_checkpoint(path, record):
    temporary = path.with_suffix('.tmp')
    torch.save(record, temporary)
    temporary.replace(path)


def prepare(device, limit=None, *, variant='path_entropy'):
    """Load only TRAIN/VALIDATION task arrays; never expose monkey labels to actor."""
    if variant not in ('path_entropy', 'node_weights'):
        raise ValueError('Expected path_entropy or node_weights sensory source.')
    sources, data, kernels, priors, retention = {}, [], [], [], []
    for partition, dataset, label in CONDITIONS:
        path = SOURCE/partition/variant/'fit.joblib'
        if partition not in sources:
            model, geometry, record = load_fitted_model(path, 'cpu')
            sources[partition] = (model, geometry, record, digest(path))
        model, geometry, record, sha = sources[partition]
        condition = record['config']['model']['joint_contrast']['datasets'].index(dataset)
        splits = {name: record['split'][dataset][name] for name in ('train', 'validation')}
        prepared = load_dataset(dataset, record['config'], split=splits, trial_limit=limit)
        kernels.append(model.belief.observation_kernels(condition).detach())
        priors.append(model.belief.prior.detach())
        retention.append(model.belief.memory_retention.detach())
        subsets = {}
        for subset, part in prepared['subsets'].items():
            trials = part['trials']
            values = np.asarray(trials.node_values)
            if not np.all((values >= 1) & (values <= 6) & (values == np.round(values))):
                raise ValueError('Expected integer rewards 1..6.')
            subsets[subset] = dict(values=torch.as_tensor(values-1, dtype=torch.long, device=device),
                                   trial_ids=np.asarray(trials.trial_ids),
                                   observed_mean_fixations=float(np.mean(trials.lengths)))
        parameters = model.parameters_summary()
        data.append(dict(dataset=dataset, label=label, subsets=subsets,
                         source=str(path.relative_to(ROOT)), source_sha256=sha, source_condition=condition,
                         parameters={name: parameters[name] for name in ('q_near', 'a_far', 'memory_retention')}
                         | {'gamma': parameters['gamma'][condition]}))
    environment = FrozenObservation(torch.stack(kernels), torch.stack(priors), torch.stack(retention),
                                    geometry.paths).to(device)
    return environment.eval(), data


def metrics(result):
    return dict(optimal_rate=float(result['success'].mean()), mean_fixations=float(result['lengths'].double().mean()),
                mean_regret=float(result['regret'].double().mean()), mean_return=float(result['task_return'].mean()),
                truncated_rate=float(result['truncated'].double().mean()))


@torch.no_grad()
def evaluate(actor, environment, data, *, seeds, max_fixations, cost, greedy=False,
             save=None, batch_size=256):
    rows, summaries = [], []
    for condition, item in enumerate(data):
        part = item['subsets']['validation']
        values = part['values']
        outputs = []
        for seed in seeds:
            # Separate fixed observation/action streams per seed and condition.
            generator = torch.Generator(device=values.device).manual_seed(seed+condition*100000)
            for start in range(0, len(values), batch_size):
                hidden = values[start:start+batch_size]
                c = torch.full((len(hidden),), condition, device=values.device, dtype=torch.long)
                result = rollout(actor, environment, hidden, c, max_fixations=max_fixations, cost=cost,
                                 generator=generator, greedy=greedy)
                outputs.append({k: v.cpu() for k, v in result.items()})
                if save is not None:
                    for local in range(len(hidden)):
                        rows.append(dict(condition=condition, dataset=item['dataset'], seed=seed,
                            trial_id=int(part['trial_ids'][start+local]),
                            optimal=int(result['success'][local]), fixations=int(result['lengths'][local]),
                            regret=int(result['regret'][local]), choice=int(result['choices'][local])+1,
                            truncated=bool(result['truncated'][local]), confidence=float(result['confidence'][local]),
                            task_return=float(result['task_return'][local])))
        combined = {key: torch.cat([part[key] for part in outputs]) for key in outputs[0]}
        summaries.append(dict(dataset=item['dataset'], label=item['label'], **metrics(combined),
                              trials=len(values), episodes=len(values)*len(seeds)))
        if save is not None:
            save.mkdir(parents=True, exist_ok=True)
            joblib.dump({key: value.numpy() for key, value in combined.items()} |
                        dict(trial_ids=np.tile(part['trial_ids'], len(seeds)), seeds=list(seeds)),
                        save/f"{item['dataset']}.joblib", compress=3)
    if save is not None:
        pd.DataFrame(rows).to_csv(save/'trials.csv', index=False)
    return dict(conditions=summaries, mean={key: float(np.mean([x[key] for x in summaries])) for key in METRICS})


def training_batch(actor, environment, data, generator, per_condition, args, *, costs, choice_targets=False):
    values, condition = [], []
    for c, item in enumerate(data):
        tasks = item['subsets']['train']['values']
        selected = torch.randint(len(tasks), (per_condition,), device=tasks.device, generator=generator)
        values.append(tasks[selected])
        condition.append(torch.full((per_condition,), c, device=tasks.device, dtype=torch.long))
    condition = torch.cat(condition)
    result = rollout(actor, environment, torch.cat(values), condition,
                     max_fixations=args.max_fixations, cost=costs[condition],
                     generator=generator, collect=True)
    parts = [metrics({k: v[condition == c] for k, v in result.items() if k != 'training'}) for c in range(len(data))]
    if choice_targets:
        result['choice_training'] = dict(beliefs=result['terminal_belief'],
                                        optimal_paths=environment.optimal_paths(torch.cat(values)),
                                        condition=condition)
    return result, parts


def source_manifest(data):
    return [dict(dataset=item['dataset'], label=item['label'], source=item['source'],
                 source_sha256=item['source_sha256'], source_condition=item['source_condition'],
                 parameters=item['parameters'],
                 splits={s: item['subsets'][s]['trial_ids'].tolist() for s in ('train', 'validation')})
            for item in data]
