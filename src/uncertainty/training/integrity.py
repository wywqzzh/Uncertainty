"""Check training state, input fingerprints and validation selection."""

import hashlib
import math
from copy import deepcopy

import numpy as np
import torch


def check_state(model, state, digest=None):
    """Check before PyTorch can broadcast, reshape scalars or silently cast weights."""
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Missing or unexpected state_dict keys")
    for key, target in expected.items():
        value = state[key]
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        if (
            not isinstance(value, np.ndarray)
            or value.shape != target.shape
            or value.dtype != target.cpu().numpy().dtype
        ):
            raise ValueError(f"Invalid weight shape or dtype: {key}")
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint weight: {key}")
    if digest is not None and state_digest(state) != digest:
        raise ValueError("Checkpoint weight checksum mismatch")


def check_signature(record, fresh, fields):
    for key in fields:
        if record.get(key) != fresh.get(key):
            raise ValueError(f"Experiment mismatch: {key}")
    expected = fresh['config']
    if not isinstance(record.get("config"), dict) or not isinstance(
        record.get("fitting_config", expected), dict
    ):
        raise ValueError("Missing or invalid checkpoint configuration")
    stored = record.get('fitting_config', record['config'])
    for key in sorted(expected.keys() | stored.keys()):
        if key not in expected or key not in stored or stored[key] != expected[key]:
            raise ValueError(f"Configuration mismatch: {key}")
    if 'fitting_config' in record:
        if 'adaptive_race' not in expected['model']:
            raise ValueError('Unexpected fitting_config')
        # The only allowed post-selection change is the approved DDM grid refinement.
        refined = deepcopy(expected)
        solver = refined['model']['adaptive_race']
        solver.update(
            grid_size=2 * solver['grid_size'] - 1, quadrature_order=2 * solver['quadrature_order']
        )
        if record['config'] != refined or not record.get('numerical_refinement', {}).get(
            'parameters_unchanged'
        ):
            raise ValueError('Unexpected DDM refinement')


def require_fingerprints(record):
    # Original frozen archives predate these fields. Never treat them as resumable jobs.
    if not record.get('input_sha256') or not record.get('state_sha256'):
        raise ValueError(
            'Missing input or weight checksum for reuse. Use a separate output directory.'
        )
    names = {record["dataset"]} if "dataset" in record else set(record["split"])
    hashes = record['input_sha256']
    if set(hashes) != names or any(
        set(parts) != {'train', 'validation'} for parts in hashes.values()
    ):
        raise ValueError("Incomplete train/validation input fingerprints")


def check_history(record, *, baseline=False, paired=False):
    epochs = record['epochs']
    history = record['history']
    limit = record['config']['training']['max_epochs']
    if (
        not 1 <= epochs <= limit
        or len(history) != epochs
        or any(row['epoch'] != i for i, row in enumerate(history, 1))
    ):
        raise ValueError('Incomplete training history')
    if not paired and record.get('stop_reason') not in (
        'max_epochs',
        'patience',
        'running',
        'requested',
    ):
        raise ValueError('Unknown stopping state')
    if record.get('stop_reason') == 'max_epochs' and epochs != limit:
        raise ValueError('Training stopped before the claimed limit')
    if baseline:
        scores = [(r['validation_selection_score'], r['epoch']) for r in history]
        saved = record['validation']['selection_score']
    elif paired:
        scores = [(r['score'], r['epoch']) for r in history if 'score' in r]
        saved = record['validation']['score']
    else:
        scores = [
            (r['validation']['selection_score'], r['epoch']) for r in history if 'validation' in r
        ]
        saved = record['validation']['mean']['selection_score']
    if (
        not scores
        or not all(math.isfinite(v) for v, _ in scores)
        or min(scores) != (saved, record['best_epoch'])
    ):
        raise ValueError('Best checkpoint disagrees with validation history')


def check_selected(record, model, *, baseline=False, paired=False):
    if record.get('parameter_count') != sum(p.numel() for p in model.parameters()):
        raise ValueError('Unexpected parameter count')
    check_state(model, record.get('state_dict'), record.get('state_sha256'))
    check_history(record, baseline=baseline, paired=paired)


def check_paired_identity(record, fresh):
    """Check immutable initialization details for both interrupted and complete runs."""
    for key in (
        'schema_version',
        'monkey',
        'group',
        'method',
        'init_seed',
        'split',
        'selection_seed',
        'replay_seeds',
        'parameter_count',
        'initial',
    ):
        if fresh[key] != record.get(key):
            raise ValueError(f"Experiment mismatch: {key}")
    initial = record.get('initial_state_dict')
    if not isinstance(initial, dict) or state_digest(initial) != state_digest(
        fresh['initial_state_dict']
    ):
        raise ValueError('Unexpected initial weights')
    if record.get('evaluation_stage') != 'validation_only' or 'test' in record:
        raise ValueError('Paired runs are validation-only')


def state_digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        x = np.asarray(value)
        h.update(f"{name}:{x.shape}:{x.dtype.str}".encode())
        h.update(x.tobytes())
    return h.hexdigest()
