"""Standalone state dictionaries with resumable optimizer, sampler and RNG."""

from pathlib import Path
import hashlib
import random
import numpy as np
import torch
from .data import datasets
from .model import GaussianDecision

SCHEMA = 'gaussian-decision-checkpoint-v1'


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('src', 'scripts') for p in sorted((root/folder).rglob('*.py'))}


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def save(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    torch.save(dict(schema=SCHEMA, **record), temporary)
    temporary.replace(path)


def load(path, device='cpu'):
    record = torch.load(Path(path), map_location=device, weights_only=False)
    if record['schema'] != SCHEMA:
        raise ValueError('Not an independent Gaussian checkpoint.')
    config = record['config']
    model = GaussianDecision(config['variant'], len(datasets(config['monkey'], config['partition'])),
                             config['integration_points']).to(device)
    model.load_state_dict(record['state_dict'])
    return model, record
