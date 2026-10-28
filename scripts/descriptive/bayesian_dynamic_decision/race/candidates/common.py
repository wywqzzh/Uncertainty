"""Isolated configurations, checkpoints and causal predictions for A/B/C."""
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision.adaptive_race import BoundedProbability
from uncertainty.bayesian_dynamic_decision.race_candidates import CANDIDATES, CandidateBeliefFilter, CandidateRace
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import ROOT, evaluate_prediction
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    METRICS, checkpoint_path, initial_record as joint_record, prepare_conditions,
)

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_race_candidates'
SCHEMA = 'bayesian-dynamic-decision-joint-race-candidates-v1'
LABELS = dict(full_belief='A: full belief', deeper_network='B: deeper networks',
              sampled_observation='C: sampled observations')


def initial_record(group, forgetting, *, candidate):
    record = joint_record(group, forgetting)
    record['schema_version'] = SCHEMA
    record['config']['model']['race_candidate'] = candidate
    if candidate == 'sampled_observation':
        record['config']['model']['sensory_sampling'] = dict(train_particles=4, evaluation_particles=32, temperature=.5)
    record['candidate'] = candidate
    record['sampling_seed'] = 47291
    return record


def build_model(config, geometry, *, conditions=None):
    candidate = config['model']['race_candidate']
    if candidate not in CANDIDATES:
        raise ValueError(f'Unknown candidate: {candidate}')
    sampling = config['model'].get('sensory_sampling', {})
    belief = CandidateBeliefFilter(conditions=conditions or len(config['model']['joint_contrast']['datasets']),
        distances=geometry.distances, sampled=candidate == 'sampled_observation',
        temperature=sampling.get('temperature', .5), **config['model']['belief'])
    torch.nn.utils.parametrize.register_parametrization(belief, 'q_near',
        BoundedProbability(belief.bounds[0, 0], belief.bounds[0, 1]))
    return CandidateRace(belief, geometry.paths, candidate=candidate,
        train_particles=sampling.get('train_particles', 4),
        evaluation_particles=sampling.get('evaluation_particles', 32),
        **config['model']['adaptive_race'], gamma_lambda=config['training']['gamma_lambda'])


def load_model(path, device='cpu'):
    record = joblib.load(path)
    if record['schema_version'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}: {path}')
    geometry = make_geometry(**record['config']['task'])
    model = build_model(record['config'], geometry).to(device)
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in record['state_dict'].items()})
    model.evaluation_particles = record.get('evaluation_particles', model.evaluation_particles)
    return model.eval(), geometry, record


def condition_snapshot(model, config, geometry, condition):
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[]):
        snapshot = build_model(config, geometry, conditions=1).to(device)
    state = dict(model.state_dict())
    state['belief.log_gamma'] = state['belief.log_gamma'][condition:condition + 1]
    snapshot.load_state_dict(state)
    snapshot.evaluation_particles = model.evaluation_particles
    return snapshot.eval()


def observation_noise(trial_ids, steps, particles, device, *, seed=47291, condition=0):
    """Per-task draws: independent of batch size; larger K extends the same draws."""
    values = []
    for trial in trial_ids:
        generator = torch.Generator().manual_seed((seed + int(trial) * 1000003 + condition * 1000033) % (2**63 - 1))
        values.append(CandidateBeliefFilter.gumbels((particles, steps + 1, 14, 6), 'cpu', generator=generator))
    return torch.stack(values).to(device)


@torch.no_grad()
def predict(model, batch, trial_ids, batch_size=32, *, particles=None, seed=47291, condition=0):
    model.eval()
    parts = []
    for start in range(0, len(batch.lengths), batch_size):
        part = batch.select(slice(start, start + batch_size))
        kwargs = {}
        if model.belief.sampled:
            count = particles or model.evaluation_particles
            kwargs = dict(particles=count, noise=observation_noise(trial_ids[start:start + batch_size],
                batch.fixations.shape[1], count, batch.lengths.device, seed=seed, condition=condition))
        outputs = model(part.value_indices, part.fixations, part.lengths, **kwargs)
        parts.append([x.log_softmax(-1).cpu().numpy() for x in outputs[:3]] + [outputs[3].cpu().numpy()])
    log_fix, log_stop, log_choice, beliefs = [np.concatenate([part[j] for part in parts]) for j in range(4)]
    return SimpleNamespace(fixation_log_probabilities=log_fix, stop_log_probabilities=log_stop,
        choice_log_probabilities=log_choice, fixation_probabilities=np.exp(log_fix),
        stop_probabilities=np.exp(log_stop), choice_probabilities=np.exp(log_choice), beliefs=beliefs)


def evaluate_conditions(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        snapshot = condition_snapshot(model, config, prepared[dataset]['geometry'], condition)
        part = prepared[dataset]['subsets'][subset]
        prediction = predict(snapshot, tensors[dataset][subset], part['trials'].trial_ids,
                             min(config['training']['batch_size'], 32), condition=condition)
        metrics[dataset] = evaluate_prediction(prediction, part['trials'], prepared[dataset]['geometry'], part['sessions'])
    return dict(conditions=metrics, mean={key: float(np.mean([m[key] for m in metrics.values()])) for key in METRICS})
