"""Read-only processed-data boundary and independently generated trial splits."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import torch
from .task import PATHS

CONTRASTS = ('1', '0.25', '0.125', '0.0625')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def datasets(monkey, partition):
    if monkey not in ('xixi', 'yaya') or partition not in ('mask', 'no_mask'):
        raise ValueError('Unknown monkey or partition.')
    if partition == 'no_mask':
        return ['Xixi5_dedup' if monkey == 'xixi' else 'Yaya20_dedup']
    prefix = 'Xixi_mask_bhv' if monkey == 'xixi' else 'Yaya_mask_mvb'
    return [f'{prefix}-c{c}_dedup' for c in CONTRASTS]


def dataset_path(root, name):
    root = Path(root)
    return root/name.split('-')[0]/f'{name}.joblib' if '_mask_' in name else root/f'{name}.joblib'


def read_frame(path):
    frame = joblib.load(path)
    required = {'trial_uid', 'node_values', 'fixation_seq', 'chosen_path', 'choice_valid', 'session_id'}
    if not required.issubset(frame):
        raise ValueError(f'Missing columns: {required-set(frame.columns)}')
    frame = frame.loc[frame.choice_valid].copy()
    if Path(path).name.startswith('Yaya_mask_'):
        frame = frame.loc[np.isclose(frame.reveal_radius, 2.4, atol=1e-9, rtol=0)].copy()
    if frame.trial_uid.duplicated().any():
        raise ValueError('Trial IDs must be unique within dataset.')
    return frame.reset_index(drop=True)


def split_manifest(frame, path, output, seed):
    source_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    ids = np.random.default_rng(seed).permutation(frame.trial_uid.to_numpy(dtype=np.int64))
    a, b = int(np.floor(.7*len(ids))), int(np.floor(.85*len(ids)))
    record = dict(schema='gaussian-decision-trial-split-v1', source=str(Path(path).resolve()),
        source_sha256=source_hash, seed=seed, valid_trials=len(ids),
        train=ids[:a].tolist(), validation=ids[a:b].tolist(), test=ids[b:].tolist())
    if Path(output).exists():
        if json.loads(Path(output).read_text()) != record:
            raise ValueError(f'Data or split changed: {output}')
    else:
        atomic_json(output, record)
    return record


@dataclass
class Batch:
    values: torch.Tensor
    fixations: torch.Tensor
    lengths: torch.Tensor
    choices: torch.Tensor

    def __len__(self):
        return len(self.lengths)

    def select(self, index):
        values, fixations, lengths, choices = (getattr(self, k)[index] for k in
                                              ('values', 'fixations', 'lengths', 'choices'))
        return Batch(values, fixations[:, :int(lengths.max())], lengths, choices)


def tensorize(frame, device):
    values = np.asarray(frame.node_values.tolist(), dtype=np.float64)
    if values.shape != (len(frame), 14) or not np.isin(values, np.arange(1, 7)).all():
        raise ValueError('Expected 14 discrete rewards in 1..6.')
    sequences = [np.asarray(x, dtype=np.int64) for x in frame.fixation_seq]
    if any(not np.isin(x, np.arange(1, 15)).all() for x in sequences):
        raise ValueError('Fixations must be nodes 1..14; center is not a fixation.')
    lengths = np.array([len(x) for x in sequences])
    fixations = np.full((len(frame), lengths.max(initial=0)), -1, dtype=np.int64)
    for i, seq in enumerate(sequences):
        fixations[i, :len(seq)] = seq
    chosen = np.asarray(frame.chosen_path.tolist())
    match = (chosen[:, None] == PATHS).all(-1)
    if not (match.sum(-1) == 1).all():
        raise ValueError('Chosen path must be legal.')
    return Batch(torch.as_tensor((values-3.5)/2.5, dtype=torch.float64, device=device),
        torch.as_tensor(fixations, device=device), torch.as_tensor(lengths, device=device),
        torch.as_tensor(match.argmax(-1), device=device))


def prepare(config, split_root, device, subsets=('train', 'validation'), limit=None):
    if 'test' in subsets:
        raise ValueError('TEST evaluation is disabled for the exploratory experiment.')
    result = []
    for name in datasets(config['monkey'], config['partition']):
        path = dataset_path(config['data_root'], name)
        frame = read_frame(path)
        manifest = split_manifest(frame, path, Path(split_root)/f'{name}.json', config['seed'])
        entry = dict(name=name, manifest=manifest)
        for subset in subsets:
            rows = frame.loc[frame.trial_uid.isin(manifest[subset])].copy()
            if limit is not None:
                rows = rows.iloc[:limit].copy()
            if not len(rows):
                raise ValueError(f'Empty {subset}: {name}')
            entry[subset] = dict(frame=rows.reset_index(drop=True), batch=tensorize(rows, device))
        result.append(entry)
    return result
