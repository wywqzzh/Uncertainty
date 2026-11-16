"""Acceptance-plus-gain configuration, unchanged splits and shared-condition inference."""

from copy import deepcopy

import joblib
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    ACCEPTANCE_GAIN_SCHEMA as SCHEMA, build_model_from_config,
    load_fitted_model, acceptance_schema,
)
from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, ROOT, evaluate_model, fit_path
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    GROUPS, METRICS, checkpoint_path, group_datasets, prepare_conditions,
)

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_acceptance_gain'
CONDITION_OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_acceptance_gain_condition_threshold'
CHOICE_OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_acceptance_gain_choice'
CHOICE_LABELS = dict(mean_entropy='Mean - entropy')


def build_model(config, geometry):
    if config['model'].get('kind') != 'acceptance_gain':
        raise ValueError('This entry point only fits acceptance_gain models.')
    return build_model_from_config(config, geometry)


def load_model(path, device='cpu'):
    model, geometry, record = load_fitted_model(path, device)
    if record['config']['model'].get('kind') != 'acceptance_gain':
        raise ValueError(f'Expected an acceptance_gain model: {path}')
    return model, geometry, record


def initial_record(group, forgetting=True, *, condition_threshold=False, choice_mode='acceptance'):
    """Read only reference configurations/splits, never their fitted parameters."""
    datasets = group_datasets(group) if group in GROUPS else [group]
    baselines = [joblib.load(fit_path(DATA_DIR, dataset)) for dataset in datasets]
    config = deepcopy(baselines[0]['config'])
    for baseline in baselines[1:]:
        for key in ('task', 'data', 'model', 'training', 'seed'):
            if baseline['config'][key] != config[key]:
                raise ValueError(f'Joint conditions must share {key} settings.')
    config.pop('dataset', None)
    belief = config['model']['belief']
    if forgetting:
        belief['memory_retention'] = .99
    contrasts = [name.split('-c')[1].split('_')[0] if '-c' in name else 'reference' for name in datasets]
    config['model'] = dict(kind='acceptance_gain', belief=belief,
        acceptance_gain=dict(reward_threshold=10.5, stop_bias=.1, acceptance_weight=1.,
            gain_weight=100., choice_temperature=1., reward_smoothing=.5,
            confirmation_weight=1., confirmation_center=.5, learn_reward_smoothing=True),
        joint_contrast=dict(datasets=datasets, contrasts=contrasts))
    if condition_threshold:
        config['model']['acceptance_gain']['reward_threshold'] = [10.5] * len(datasets)
    if choice_mode != 'acceptance':
        config['model']['acceptance_gain']['choice_mode'] = choice_mode
    record = dict(schema_version=acceptance_schema(config), group=group, config=config,
                split={name: baseline['split'] for name, baseline in zip(datasets, baselines)},
                fit_seed=1234, evaluation_stage='validation_only', history=[])
    record['experiment_label'] = 'Condition A + shared delta' if condition_threshold else 'Shared A + shared delta'
    if choice_mode != 'acceptance':
        record['experiment_label'] = CHOICE_LABELS[choice_mode]
    return record


def condition_snapshot(model, config, geometry, condition):
    """Exact single-condition inference view; no fitting or training RNG changes."""
    single = deepcopy(config)
    single['model'].pop('joint_contrast')
    if model.reward_threshold.ndim:
        single['model']['acceptance_gain']['reward_threshold'] = float(model.reward_threshold[condition])
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        snapshot = build_model_from_config(single, geometry).to(device)
    state = dict(model.state_dict())
    state['belief.log_gamma'] = state['belief.log_gamma'][condition]
    if model.reward_threshold.ndim:
        state['raw_reward_threshold'] = state['raw_reward_threshold'][condition]
    snapshot.load_state_dict(state)
    return snapshot.eval()


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        data = prepared[dataset]
        snapshot = condition_snapshot(model, config, data['geometry'], condition)
        metrics[dataset] = evaluate_model(snapshot, tensors[dataset][subset], data['subsets'][subset],
                                          data['geometry'], config['training']['batch_size'])
    mean = {key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS}
    return dict(mean=mean, conditions=metrics)
