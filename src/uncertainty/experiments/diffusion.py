"""Configuration and condition snapshots for joint contrast fitting."""

from pathlib import Path

import joblib
import numpy as np
import torch

from uncertainty.belief.observation import BoundedProbability, ContrastBeliefFilter
from uncertainty.config import settings
from uncertainty.data.datasets import baseline_record
from uncertainty.evaluation.metrics import METRICS
from uncertainty.evaluation.prediction import evaluate_model
from uncertainty.experiments.registry import EXPERIMENTS
from uncertainty.models.joint_race import JointContrastRace
from uncertainty.models.race_snapshot import build_model as build_single
from uncertainty.task import make_geometry

SCHEMA = 'bayesian-dynamic-decision-joint-contrast-race-v1'
OUTPUT = EXPERIMENTS[2].root


def checkpoint_path(root, group, forgetting):
    if not forgetting:
        raise ValueError('Only the forgetting DDM is retained.')
    variant = 'forgetting'
    return Path(root) / group / variant / 'joint_seed-1234.joblib'


def initial_record(group, forgetting):
    if not forgetting:
        raise ValueError('Only the forgetting DDM is retained.')
    record = baseline_record(group)
    config = record['config']
    config['model']['race_variant'] = 'F8-8-forgetting'
    config['model']['adaptive_race'] = settings('models/diffusion')
    record['schema_version'] = SCHEMA
    return record


def build_model(config, geometry):
    if config['model']['race_variant'] != 'F8-8-forgetting':
        raise ValueError('Only the forgetting DDM is retained.')
    conditions = len(config['model']['joint_contrast']['datasets'])
    belief = ContrastBeliefFilter(
        conditions=conditions, distances=geometry.distances, **config['model']['belief']
    )
    torch.nn.utils.parametrize.register_parametrization(
        belief, 'q_near', BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1])
    )
    return JointContrastRace(
        belief,
        geometry.paths,
        **config['model']['adaptive_race'],
        gamma_lambda=config['training']['gamma_lambda'],
    )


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


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        data = prepared[dataset]
        snapshot = condition_snapshot(model, config, data['geometry'], condition)
        metrics[dataset] = evaluate_model(
            snapshot,
            tensors[dataset][subset],
            data['subsets'][subset],
            data['geometry'],
            config['training']['batch_size'],
        )
    mean = {key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS}
    return dict(mean=mean, conditions=metrics)
