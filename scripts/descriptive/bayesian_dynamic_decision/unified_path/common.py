"""Reuse formal-baseline configurations and frozen splits for retained readouts."""

from copy import deepcopy

import joblib

from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, fit_path
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS, group_datasets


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
