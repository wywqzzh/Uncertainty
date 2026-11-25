"""Configuration and condition snapshots for joint contrast fitting."""

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision.adaptive_race import BoundedProbability
from uncertainty.bayesian_dynamic_decision.joint_race import ContrastBeliefFilter, JointContrastRace
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATA_DIR, ROOT, evaluate_model, fit_path, load_dataset, make_tensors,
)
from scripts.descriptive.bayesian_dynamic_decision.race.common import build_model as build_single

SCHEMA = 'bayesian-dynamic-decision-joint-contrast-race-v1'
OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_race_joint'
CONTRASTS = ('1', '0.25', '0.125', '0.0625')
GROUPS = {'xixi_bhv': 'Xixi_mask_bhv', 'yaya_mvb': 'Yaya_mask_mvb'}
REFERENCES = {'xixi_bhv': 'Xixi5_dedup', 'yaya_mvb': 'Yaya20_dedup'}
METRICS = ('selection_score', 'fixation_top1', 'stop_top1', 'terminal_stop_top1',
           'choice_top1', 'fixation_nll_mean', 'stopping_time_nll_mean', 'choice_nll_mean')


def checkpoint_path(root, group, forgetting):
    if not forgetting:
        raise ValueError('Only the forgetting DDM is retained.')
    variant = 'forgetting'
    return Path(root) / group / variant / 'joint_seed-1234.joblib'


def group_datasets(group):
    return [REFERENCES[group], *[f'{GROUPS[group]}-c{c}_dedup' for c in CONTRASTS]]


def initial_record(group, forgetting):
    """Reuse only baseline configuration and splits; initialize all weights fresh."""
    if not forgetting:
        raise ValueError('Only the forgetting DDM is retained.')
    datasets = group_datasets(group)
    baselines = [joblib.load(fit_path(DATA_DIR, dataset)) for dataset in datasets]
    config = deepcopy(baselines[0]['config'])
    for baseline in baselines[1:]:
        for key in ('task', 'data', 'model', 'training', 'seed'):
            if baseline['config'][key] != config[key]:
                raise ValueError(f'Joint conditions must share {key} settings.')
    config.pop('dataset', None)
    config['model']['race_variant'] = 'F8-8-forgetting'
    config['model']['adaptive_race'] = dict(grid_size=193, max_distance=40., quadrature_order=48)
    config['model']['joint_contrast'] = dict(datasets=datasets, contrasts=['reference', *CONTRASTS])
    config['model']['belief']['memory_retention'] = .99
    return dict(schema_version=SCHEMA, group=group, config=config,
                split={name: baseline['split'] for name, baseline in zip(datasets, baselines)},
                fit_seed=1234, evaluation_stage='validation_only', history=[])


def build_model(config, geometry):
    if config['model']['race_variant'] != 'F8-8-forgetting':
        raise ValueError('Only the forgetting DDM is retained.')
    conditions = len(config['model']['joint_contrast']['datasets'])
    belief = ContrastBeliefFilter(conditions=conditions, distances=geometry.distances,
                                 **config['model']['belief'])
    torch.nn.utils.parametrize.register_parametrization(
        belief, 'q_near', BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    return JointContrastRace(belief, geometry.paths, **config['model']['adaptive_race'],
                             gamma_lambda=config['training']['gamma_lambda'])


def load_model(path, device='cpu'):
    record = joblib.load(path)
    if record['schema_version'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}: {path}')
    geometry = make_geometry(**record['config']['task'])
    model = build_model(record['config'], geometry).to(device)
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in record['state_dict'].items()})
    return model.eval(), geometry, record


def condition_snapshot(model, config, geometry, condition):
    """Independent inference copy, with one gamma and exactly the joint weights.

    It is never optimized or serialized as an independent fit. Constructing this
    view must not consume training RNG state.
    """
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        snapshot = build_single(config, geometry).to(device)
    state = dict(model.state_dict())
    state['belief.log_gamma'] = state['belief.log_gamma'][condition]
    snapshot.load_state_dict(state)
    return snapshot.eval()


def prepare_conditions(record, subsets, device, trial_limit=None):
    prepared, tensors = {}, {}
    for dataset in record['config']['model']['joint_contrast']['datasets']:
        split = {name: record['split'][dataset][name] for name in subsets}
        prepared[dataset] = load_dataset(dataset, record['config'], trial_limit=trial_limit, split=split)
        tensors[dataset] = make_tensors(prepared[dataset], record['config'], device)
    return prepared, tensors


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        data = prepared[dataset]
        snapshot = condition_snapshot(model, config, data['geometry'], condition)
        metrics[dataset] = evaluate_model(snapshot, tensors[dataset][subset], data['subsets'][subset],
                                          data['geometry'], config['training']['batch_size'])
    mean = {key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS}
    return dict(mean=mean, conditions=metrics)
