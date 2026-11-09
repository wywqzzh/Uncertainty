"""Fresh satisficing fits with the existing condition splits and loss scales."""

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    PATH_SATISFICING_SCHEMA as SCHEMA, build_model_from_config, load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.common import ROOT
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    GROUPS, METRICS, checkpoint_path, condition_snapshot, evaluate_conditions,
    initial_record as confidence_record, prepare_conditions,
)

OUTPUT = ROOT / 'exploration/bayesian_dynamic_decision_path_satisficing_max'


def initial_record(group, forgetting):
    record = confidence_record(group, forgetting)
    model = record['config']['model']
    model.pop('path_confidence')
    model.update(kind='path_satisficing', path_satisficing=dict(
        reward_threshold=10.5, stop_boundary=1.3862943611198906,
        stop_temperature=1., choice_temperature=1., reward_smoothing=.5))
    record['schema_version'] = SCHEMA
    return record


def build_model(config, geometry):
    if config['model'].get('kind') != 'path_satisficing':
        raise ValueError('This entry point only fits path_satisficing models.')
    return build_model_from_config(config, geometry)


def load_model(path, device='cpu'):
    model, geometry, record = load_fitted_model(path, device)
    if record['schema_version'] != SCHEMA:
        raise ValueError(f'Expected {SCHEMA}: {path}')
    return model, geometry, record
