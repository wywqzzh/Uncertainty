"""Task populations, reproducible split identities and condition batches."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import joblib
import numpy as np
import torch

from uncertainty.config import default_config, settings
from uncertainty.paths import ROOT
from uncertainty.task import TaskGeometry, TrialBatch, make_geometry, prepare_trials

from .splits import check_inputs, select_trials, session_split, trial_split

_data = settings("datasets")
DATASETS = tuple(_data['datasets'])
CONTRASTS = tuple(_data['contrasts'])
GROUPS = _data['groups']
REFERENCES = _data['references']
SUBJECTS = _data['subjects']
BELIEF = settings('models/observation')
DATASET_PATHS = {
    name: ROOT / "data" / "processed" / name.split("-", 1)[0] / f"{name}.joblib"
    for name in DATASETS
    if "_mask_" in name
}
DATASET_PATHS.update(
    {
        name: ROOT / "data" / "processed" / f"{name}.joblib"
        for name in ("Xixi5_dedup", "Xixi15_dedup", "Yaya20_dedup")
    }
)
DATASET_PATHS.update(
    {
        f"Yaya_mask_bhv-c{contrast}_dedup": (
            ROOT
            / "data"
            / "processed"
            / "Yaya_mask_bhv"
            / f"Yaya_mask_bhv-c{contrast}_dedup.joblib"
        )
        for contrast in CONTRASTS
    }
)

SPLIT_SPEC = Path("configs/trial_splits.json")
SPLIT_MANIFEST = ROOT / SPLIT_SPEC


def group_datasets(group):
    return [REFERENCES[group], *[f'{GROUPS[group]}-c{c}_dedup' for c in CONTRASTS]]


def contrast_group(monkey, group):
    """No mask, c=1 and the three low contrasts, in the original condition order."""
    names = group_datasets(SUBJECTS[monkey])
    return {'no_mask': names[:1], 'c1': names[1:2], 'low': names[2:]}[group]


def load_dataset(
    dataset: str,
    config: dict,
    trial_limit: int | None = None,
    split: dict | None = None,
    *,
    subsets_to_load=None,
) -> dict:
    """Preserve split metadata, but construct held-out trials only on explicit request."""
    path = DATASET_PATHS[dataset]
    data_config = config.get("data", {})
    frame = select_trials(joblib.load(path), dataset, data_config.get("yaya_reveal_radius"))
    split_method = data_config.get("split_method", "session")
    if split_method == "trial":
        identifiers = frame.trial_uid
        if split is None:
            split = trial_split(frame, config["seed"])
    else:
        identifiers = frame.session_id.astype(str)
        if split is None:
            split = session_split(frame)
    geometry = make_geometry(**config["task"])
    subsets = {}
    if subsets_to_load is None:
        subsets_to_load = [name for name in split if name != "test"]
    for subset in subsets_to_load:
        members = split[subset]
        rows = frame.loc[identifiers.isin(members)]
        if trial_limit is not None:
            rows = rows.iloc[:trial_limit]
        trials = prepare_trials(
            [
                {
                    "trial_id": int(row.trial_uid),
                    "node_values": row.node_values,
                    "fixation_seq": row.fixation_seq,
                    "chosen_path": row.chosen_path,
                    "optimal_path": row.optimal_path,
                }
                for row in rows.itertuples(index=False)
            ],
            geometry,
        )
        subsets[subset] = {"trials": trials, "sessions": rows.session_id.astype(str).to_numpy()}
    return {
        "dataset": dataset,
        "path": path,
        "geometry": geometry,
        "split": split,
        "subsets": subsets,
    }


@dataclass
class TrialTensors:
    value_indices: torch.Tensor  # (B,14), categories 0..5
    fixations: torch.Tensor  # (B,T), nodes 1..14, padding -1
    lengths: torch.Tensor  # (B,)
    choices: torch.Tensor  # (B,), path indices 0..7

    @classmethod
    def from_trials(cls, trials: TrialBatch, geometry: TaskGeometry, value_levels):
        """Encode an already validated TrialBatch; preserve geometry path order."""
        values = torch.tensor(trials.node_values, dtype=torch.float64)
        levels = torch.as_tensor(value_levels, dtype=torch.float64)
        matches = values[..., None] == levels
        if not torch.all(matches.sum(-1) == 1):
            raise ValueError("Each node value must match one value level.")
        paths = torch.tensor(geometry.paths, dtype=torch.int64)
        chosen = torch.tensor(trials.chosen_paths, dtype=torch.int64)
        # Legal paths have already been checked by the task layer.
        matches_path = (chosen[:, None] == paths).all(-1)
        return cls(
            matches.to(torch.int64).argmax(-1),
            torch.tensor(trials.fixations, dtype=torch.int64),
            torch.tensor(trials.lengths, dtype=torch.int64),
            matches_path.to(torch.int64).argmax(-1),
        )

    def to(self, device):
        return TrialTensors(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def select(self, index):
        return TrialTensors(**{f.name: getattr(self, f.name)[index] for f in fields(self)})


def make_tensors(dataset: dict, config: dict, device: str) -> dict[str, TrialTensors]:
    levels = config["model"]["belief"]["value_levels"]
    return {
        subset: TrialTensors.from_trials(part["trials"], dataset["geometry"], levels).to(device)
        for subset, part in dataset["subsets"].items()
    }


def path_targets(trials, geometry) -> np.ndarray:
    return np.array(
        [np.flatnonzero(np.all(geometry.paths == path, axis=1))[0] for path in trials.chosen_paths]
    )


def prepare_conditions(record, subsets, device, trial_limit=None):
    prepared, tensors = {}, {}
    for dataset in record['config']['model']['joint_contrast']['datasets']:
        split = {name: record['split'][dataset][name] for name in subsets}
        prepared[dataset] = load_dataset(
            dataset,
            record['config'],
            trial_limit=trial_limit,
            split=split,
            subsets_to_load=tuple(split),
        )
        tensors[dataset] = make_tensors(prepared[dataset], record['config'], device)
    if trial_limit is None:
        check_inputs(record, prepared)
    return prepared, tensors


def frozen_split(dataset):
    """Recover the frozen identifiers from processed metadata, never from a fit.

    Hash the ordered train and validation IDs, not their sorted membership. If the
    population or its ordering changed, do not silently start another experiment.
    """
    spec = json.loads(SPLIT_MANIFEST.read_text())
    config = default_config()
    if (config['seed'], config['data']['split_method'], config['data']['yaya_reveal_radius']) != (
        spec['seed'],
        spec['method'],
        spec['yaya_reveal_radius'],
    ):
        raise ValueError('Split configuration differs from the frozen protocol')
    frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, spec['yaya_reveal_radius'])
    split = trial_split(frame, spec['seed'])
    validate_split(dataset, split, spec['sha256'][dataset])
    return split


def validate_split(dataset, split, expected):
    for name in ('train', 'validation'):
        ids = np.asarray(split[name], dtype='<i8')
        if hashlib.sha256(ids.tobytes()).hexdigest() != expected[name]:
            raise ValueError(f'{dataset}: {name} IDs differ from the frozen split')


def baseline_record(group, forgetting=True):
    """Initialize the joint protocol from task defaults and frozen trial IDs."""
    names = group_datasets(group) if group in GROUPS else [group]
    config = default_config()
    if forgetting:
        config['model']['belief']['memory_retention'] = 0.99
    contrasts = [
        name.split('-c')[1].split('_')[0] if '-c' in name else 'reference' for name in names
    ]
    config['model']['joint_contrast'] = dict(datasets=names, contrasts=contrasts)
    return dict(
        group=group,
        config=config,
        split={name: frozen_split(name) for name in names},
        fit_seed=config['seed'],
        evaluation_stage='validation_only',
        history=[],
    )


def validation_inputs(record, device, subsets=("validation",), limit=None):
    if not set(subsets) <= {"train", "validation"}:
        raise ValueError("Only training and validation inputs are supported")
    if limit is not None and limit < 1:
        raise ValueError("Expected a positive trial limit")
    cfg = record["config"]
    if cfg["model"].get("joint_contrast"):
        return prepare_conditions(record, subsets, device, trial_limit=limit)
    name = record["dataset"]
    split = {s: record["split"][s] for s in subsets}
    data = {name: load_dataset(name, cfg, trial_limit=limit, split=split)}
    if limit is None:
        check_inputs(record, data)
    return data, {name: make_tensors(data[name], cfg, device)}


def balanced_indices(sizes, batch_size, rng):
    """Equal condition batches; reshuffle smaller conditions after each pass."""
    steps = math.ceil(max(sizes) / batch_size)
    count = steps * batch_size
    orders = []
    for size in sizes:
        orders.append(
            np.concatenate([rng.permutation(size) for _ in range(math.ceil(count / size))])[:count]
        )
    for start in range(0, count, batch_size):
        yield [order[start : start + batch_size] for order in orders]
