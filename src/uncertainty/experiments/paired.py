"""Build the paired cohort protocol from data only, with stable initialization streams."""

import numpy as np
import torch

from uncertainty.config import default_config, paired_training, settings
from uncertainty.data.datasets import (
    CONTRASTS,
    SPLIT_SPEC,
    SUBJECTS,
    contrast_group,
    frozen_split,
    group_datasets,
)
from uncertainty.experiments.artifacts import state_copy
from uncertainty.experiments.registry import CHOICES, GROUPS, METHODS, SEED
from uncertainty.models.bayesian import PairedUpdateModel
from uncertainty.task import make_geometry


def build_model(cfg):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        return PairedUpdateModel(cfg, make_geometry(**cfg['task']))


def initialize(monkey, group, method, seed=SEED, choice='path', unit_weights=False, *, gaze="belief"):
    if group not in GROUPS or monkey not in SUBJECTS or method not in METHODS or choice not in CHOICES:
        raise ValueError((monkey, group, method, choice))
    cfg = default_config()
    options = settings("models/paired")
    bounds = options.pop("initial_ranges")
    # The reference and four masked conditions have separate RNG streams.
    # Draw all four masked gammas before slicing, even for the single c1 group.
    datasets = group_datasets(SUBJECTS[monkey])
    masked = group != 'no_mask'
    pool = datasets[1:] if masked else datasets[:1]
    names = contrast_group(monkey, group)
    start = pool.index(names[0])
    sl = slice(start, start + len(names))
    contrasts = (list(CONTRASTS) if masked else ['reference'])[sl]
    splits = {name: frozen_split(name) for name in names}
    rng = np.random.default_rng([seed, 1])
    gammas = rng.uniform(*bounds['gamma'], size=len(pool))[sl]
    belief = cfg['model']['belief']
    belief['initial'].update(**options['fixed_observation'], gamma=float(gammas[0]))
    belief['memory_retention'] = rng.uniform(*bounds['memory_retention'])
    init = dict(
        gamma=gammas.tolist(),
        alpha=rng.uniform(*bounds['alpha']),
        penalty=rng.uniform(*bounds['penalty']),
        stop_bias=rng.uniform(*bounds['stop_bias']),
        policy_confirmation_weight=rng.uniform(*bounds['policy_confirmation_weight']),
        path_confirmation_weight=rng.uniform(*bounds['path_confirmation_weight']),
    )
    cfg.update(
        seed=seed,
        model=dict(
            kind=method,
            belief=belief,
            initial=init,
            joint_contrast=dict(datasets=names, contrasts=contrasts),
            **options,
        ),
    )
    if gaze != "belief":
        if (gaze, method, choice, unit_weights) != ("tree_history", "expected", "depth", True):
            raise ValueError("Hybrid requires expected updates, depth weights and unit loss weights")
        cfg['model']['gaze'] = gaze
    if choice != 'path':
        cfg['model']['choice_scope'] = choice
    defaults = settings("training/defaults")
    cfg['training'] = dict(
        **paired_training(method == 'sampled'),
        **{k: defaults[k] for k in ('learning_rate', 'gradient_clip', 'validation_interval')},
        terminal_weight=1.0 if unit_weights else 2.0,
        choice_weight=1.0 if unit_weights else 2.0,
        objective=(
            'normalized_gaze_stop_choice'
            if unit_weights
            else 'normalized_gaze_continue_double_stop_choice'
        ),
        selection='equal_condition_gaze_per_event_stop_and_choice_per_trial',
    )
    model = build_model(cfg)
    count = sum(p.numel() for p in model.parameters())
    gaze_count = 13 + 14 * 12 + 4 if gaze == "tree_history" else 43 * 14
    if count != gaze_count + 1 + 5 * len(names) + {'path': 2, 'depth': 6, 'node': 28}[choice]:
        raise ValueError(f'Unexpected parameter count: {count}')
    offset = (100000 if monkey == 'xixi' else 200000) + (200000 if group == 'no_mask' else 0)
    seeds = {name: [offset + seed + 3 * pool.index(name) + j for j in (1, 2)] for name in names}
    rec = dict(
        schema_version='hybrid-tree-belief-v1' if gaze == "tree_history" else 'paired-belief-updates-v1',
        monkey=monkey,
        group=group,
        method=method,
        config=cfg,
        source_split=str(SPLIT_SPEC),
        init_seed=seed,
        replay_seeds=seeds,
        split={n: {p: splits[n][p] for p in ('train', 'validation')} for n in names},
        epochs=0,
        history=[],
        fit_seconds=0.0,
        parameter_count=count,
        initial=model.settings(),
        initial_state_dict=state_copy(model),
        selection_seed=seed + 10000 + pool.index(names[0]),
        evaluation_stage='validation_only',
    )
    return model, rec


def load_weights(model, record):
    model.load_state_dict({k: torch.as_tensor(v) for k, v in record['state_dict'].items()})
