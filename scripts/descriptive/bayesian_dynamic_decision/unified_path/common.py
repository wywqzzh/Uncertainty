"""Two-term confirmation STOP and shared path-score choice."""

from copy import deepcopy

import joblib
import numpy as np
from scipy.special import expit, softmax
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config, load_fitted_model, unified_schema,
)
from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, ROOT, evaluate_model, fit_path
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    GROUPS, METRICS, checkpoint_path, group_datasets, prepare_conditions,
)

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_unified_path/no_acceptance'
REVEALED_OUTPUT = OUTPUT.parent / 'mask_revealed'


def baseline_record(group, forgetting=True):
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
    config['model'] = dict(belief=belief, joint_contrast=dict(datasets=datasets, contrasts=contrasts))
    record = dict(group=group, config=config,
                  split={name: baseline['split'] for name, baseline in zip(datasets, baselines)},
                  fit_seed=1234, evaluation_stage='validation_only', history=[])
    return record


def initial_record(group, forgetting=True, *, reference_train_size=None, revealed_observation=False):
    record = baseline_record(group, forgetting)
    config = record['config']
    decision = dict(entropy_weight=1., choice_temperature=1., stop_bias=-1.,
        policy_confirmation_weight=1., path_confirmation_weight=1.)
    decision['use_acceptance'] = False
    config['model'].update(kind='unified_path', unified_path=decision)
    record.update(schema_version=unified_schema(config), variant='no_acceptance',
                  experiment_label='Mean-entropy choice + two-term confirmation STOP',
                  stop_terms=['policy_node', 'path_max'])
    if revealed_observation:
        config['training']['gamma_lambda'] = 0.
        joint = config['model']['joint_contrast']
        selected = [(name, contrast) for name, contrast in zip(joint['datasets'], joint['contrasts'])
                    if contrast != 'reference']
        joint['datasets'] = [name for name, _ in selected]
        joint['contrasts'] = [contrast for _, contrast in selected]
        record['split'] = {name: record['split'][name] for name in joint['datasets']}
        config['model']['revealed_observation'] = dict(peripheral_strength=.5)
        record['schema_version'] = unified_schema(config)
        record['experiment_label'] = 'Revealed fixation + condition-specific peripheral observation'
    if reference_train_size is not None and not revealed_observation:
        conditions = config['model']['joint_contrast']
        dataset = conditions['datasets'][conditions['contrasts'].index('reference')]
        train = record['split'][dataset]['train']
        if not 0 < reference_train_size <= len(train):
            raise ValueError(f'reference_train_size must be between 1 and {len(train)}.')
        rng = np.random.default_rng(record['fit_seed'])
        positions = np.sort(rng.choice(len(train), reference_train_size, replace=False))
        record['split'][dataset]['train'] = [train[index] for index in positions]
        record['training_subsample'] = dict(dataset=dataset, original_count=len(train),
            selected_count=reference_train_size, seed=record['fit_seed'],
            method='Uniform without replacement from frozen TRAIN; validation/test unchanged')
    return record


def condition_snapshot(model, config, geometry, condition):
    single = deepcopy(config)
    single['model'].pop('joint_contrast')
    with torch.random.fork_rng(devices=[]):
        view = build_model_from_config(single, geometry).to(next(model.parameters()).device)
    state = dict(model.state_dict())
    if model.belief.log_gamma.ndim:
        state['belief.log_gamma'] = state['belief.log_gamma'][condition]
    if model.belief.q_near.ndim:
        key = 'belief.parametrizations.q_near.original'
        state[key] = state[key][condition]
    if 'revealed_observation' in config['model']:
        key = 'belief.parametrizations.peripheral_strength.original'
        state[key] = state[key][condition]
    view.load_state_dict(state)
    return view.eval()


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        view = condition_snapshot(model, config, data['geometry'], condition)
        metrics[dataset] = evaluate_model(view, tensors[dataset][subset], data['subsets'][subset],
                                          data['geometry'], config['training']['batch_size'])
    return dict(mean={key: float(np.mean([m[key] for m in metrics.values()])) for key in METRICS}, conditions=metrics)


def numpy_decision(model, states, fixation_logits):
    """Independent NumPy convolution and two-term probability calculation."""
    paths = model.path_rewards.path_nodes.cpu().numpy()

    def score(nodes):
        pmf = np.array([np.convolve(np.convolve(nodes[i], nodes[j]), nodes[k]) for i, j, k in paths])
        entropy = -(pmf*np.log(np.maximum(pmf, np.finfo(float).tiny))).sum(-1)/np.log(16.)
        values = pmf @ np.arange(3, 19)-float(model.entropy_weight)*entropy
        return values

    scores = np.array([score(state) for state in states])
    entropy = -(states*np.log(np.maximum(states, np.finfo(float).tiny))).sum(-1)/np.log(6.)
    policy_certainty = (softmax(fixation_logits, axis=-1)*(1.-entropy)).sum(-1)
    stop_logit = float(model.stop_bias)+float(model.policy_confirmation_weight)*(policy_certainty-.5)
    pmf = np.array([[np.convolve(np.convolve(state[i], state[j]), state[k])
                     for i, j, k in paths] for state in states])
    path_entropy = -(pmf*np.log(np.maximum(pmf, np.finfo(float).tiny))).sum(-1)/np.log(16.)
    stop_logit += float(model.path_confirmation_weight)*(.5-path_entropy.min(-1))
    return softmax(scores/float(model.choice_temperature), axis=-1), expit(stop_logit)
