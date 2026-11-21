"""Two-term confirmation STOP and shared path-score choice."""

from copy import deepcopy

import numpy as np
from scipy.special import expit, softmax
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config, load_fitted_model, unified_schema,
)
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import initial_record as baseline_record
from scripts.descriptive.bayesian_dynamic_decision.common import ROOT, evaluate_model
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    GROUPS, METRICS, checkpoint_path, prepare_conditions,
)

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_unified_path'
LABEL = 'Policy-weighted node + maximum path certainty'


def result_root(group):
    if group == 'yaya_mvb':
        return OUTPUT / 'stop_pruning/yaya_mvb/models/policy_node+path_max'
    return OUTPUT / 'two_term'


def initial_record(group, forgetting=True, *, reference_train_size=None, use_acceptance=True):
    record = baseline_record(group, forgetting)
    config = record['config']
    decision = dict(entropy_weight=1., choice_temperature=1., stop_bias=-1.,
        policy_confirmation_weight=1., path_confirmation_weight=1.)
    if use_acceptance:
        decision.update(acceptance_weight=1., reward_smoothing=.5,
            reward_threshold=[10.5]*len(config['model']['joint_contrast']['datasets']))
    else:
        decision['use_acceptance'] = False
    config['model'].pop('acceptance_gain')
    config['model'].update(kind='unified_path', unified_path=decision)
    record.update(schema_version=unified_schema(config), variant='two_term' if use_acceptance else 'no_acceptance',
                  experiment_label=LABEL if use_acceptance else 'Mean-entropy choice + two-term confirmation STOP',
                  stop_terms=['policy_node', 'path_max'])
    if reference_train_size is not None:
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
    if model.use_acceptance:
        single['model']['unified_path']['reward_threshold'] = float(model.reward_threshold[condition])
    with torch.random.fork_rng(devices=[]):
        view = build_model_from_config(single, geometry).to(next(model.parameters()).device)
    state = dict(model.state_dict())
    state['belief.log_gamma'] = state['belief.log_gamma'][condition]
    if model.use_acceptance:
        state['raw_reward_threshold'] = state['raw_reward_threshold'][condition]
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
        if model.use_acceptance:
            margin = (np.arange(3, 19)-float(model.reward_threshold))/float(model.reward_smoothing)
            values += float(model.acceptance_weight)*(np.log(pmf @ expit(margin))-np.log(pmf @ expit(-margin)))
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
