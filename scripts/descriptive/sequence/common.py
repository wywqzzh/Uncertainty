"""Load the fixed session subsets without copying processed data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from uncertainty.categorical import CategoricalConfig, CategoricalData, parse_model_config, prepare_data
from uncertainty.task import TaskGeometry, make_geometry, prepare_trials


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def duration_sequences(frame, training, mode, subset, seed):
    """Copy actual durations or create the prespecified training-only control."""
    durations = [np.asarray(values, dtype=np.float64).copy() for values in frame.fixation_duration_ms]
    if mode == "actual":
        return durations
    if mode != "shuffled":
        raise ValueError("duration.mode must be actual or shuffled.")
    if subset == "train":
        groups = {}
        for row, trial in enumerate(frame.itertuples()):
            for step, node in enumerate(trial.fixation_seq):
                groups.setdefault((str(trial.session_id), int(node)), []).append((row, step))
        rng = np.random.default_rng(seed)
        for key in sorted(groups):
            indices = groups[key]
            values = rng.permutation([durations[row][step] for row, step in indices])
            for (row, step), value in zip(indices, values):
                durations[row][step] = value
    else:
        pools = {node: [] for node in range(1, 15)}
        for trial in training.itertuples():
            for node, value in zip(trial.fixation_seq, trial.fixation_duration_ms):
                pools[int(node)].append(float(value))
        fallback = [value for values in pools.values() for value in values]
        if not fallback:
            raise ValueError("No training durations for the shuffled control.")
        subset_code = {"validation": 1, "test": 2}[subset]
        for row, trial in enumerate(frame.itertuples()):
            for step, node in enumerate(trial.fixation_seq):
                rng = np.random.default_rng(np.random.SeedSequence([seed, subset_code, int(trial.trial_uid), step]))
                durations[row][step] = rng.choice(pools[int(node)] or fallback)
    return durations


def load_subset(
    config: Mapping[str, object],
    split: Mapping[str, object],
    subset: str,
    trial_limit: int | None = None,
) -> tuple[CategoricalData, TaskGeometry, CategoricalConfig, pd.DataFrame]:
    """Return categorical data, geometry, model and source rows for one subset.

    ``config`` contains task/model/fit. ``split`` contains dataset, project-relative
    path, sha256 and train_sessions/validation_sessions/test_sessions lists.
    Fitting callers must request only train/validation; test is for frozen replay.
    Limits select the first valid trials in source order, including empty sequences.
    Only subset labels are validated/encoded; global checks use identity metadata.
    """
    subsets = ("train", "validation", "test")
    if subset not in subsets:
        raise ValueError("subset must be train, validation or test.")
    if trial_limit is not None and (
        isinstance(trial_limit, bool) or not isinstance(trial_limit, int) or trial_limit <= 0
    ):
        raise ValueError("trial_limit must be a positive integer or None.")

    sessions: dict[str, set[str]] = {}
    assigned: set[str] = set()
    for name in subsets:
        entries = split[f"{name}_sessions"]
        if not isinstance(entries, list) or not entries or any(
            not isinstance(entry, str) or not entry for entry in entries
        ):
            raise ValueError(f"{name}_sessions must be a nonempty list of session strings.")
        sessions[name] = set(entries)
        if len(sessions[name]) != len(entries) or assigned.intersection(sessions[name]):
            raise ValueError("split sessions must be unique and disjoint.")
        assigned.update(sessions[name])

    relative = Path(split["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("split.path must be project-relative without '..'.")
    if relative.name != f"{split['dataset']}.joblib":
        raise ValueError("split.dataset must match the source filename stem.")
    path = PROJECT_ROOT / relative
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != split["sha256"]:
        raise ValueError(f"source SHA-256 mismatch: {path}")

    frame = joblib.load(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} must contain a pandas DataFrame.")
    if not pd.api.types.is_bool_dtype(frame["choice_valid"]) or frame["choice_valid"].isna().any():
        raise ValueError("choice_valid must contain nonmissing booleans.")
    frame = frame.loc[frame["choice_valid"]]
    if frame["session_id"].isna().any() or set(frame["session_id"].astype(str)) != assigned:
        raise ValueError("split sessions must completely cover the choice-valid source sessions.")
    if frame["trial_uid"].isna().any() or frame["trial_uid"].duplicated().any():
        raise ValueError("choice-valid trial_uid values must be nonmissing and unique across subsets.")
    frame = frame.loc[frame["session_id"].astype(str).isin(sessions[subset])]
    frame = frame.copy()

    geometry = make_geometry(float(config["task"]["scale"]))
    model = parse_model_config(config["model"])
    if model.duration_observation:
        duration = config["duration"]
        timed_path = PROJECT_ROOT / duration["path"]
        if hashlib.sha256(timed_path.read_bytes()).hexdigest() != duration["sha256"]:
            raise ValueError("Duration data SHA-256 mismatch.")
        timed = joblib.load(timed_path).set_index("trial_uid", drop=False)
        selected = timed.loc[frame.trial_uid].copy()
        if any(not np.array_equal(left, right)
               for left, right in zip(selected.fixation_seq, frame.fixation_seq)):
            raise ValueError("Duration data and original fixation sequences differ.")
        training = timed.loc[timed.choice_valid & timed.session_id.astype(str).isin(sessions["train"])]
        # Shuffle the full training subset before a smoke-test prefix is selected.
        frame["fixation_duration_ms"] = duration_sequences(
            selected, training, duration["mode"], subset, int(duration["seed"]))
    if trial_limit is not None:
        frame = frame.iloc[:trial_limit]
    trials = [
        {
            "trial_id": int(row.trial_uid),
            "node_values": row.node_values,
            "fixation_seq": row.fixation_seq,
            "chosen_path": row.chosen_path,
            "optimal_path": row.optimal_path,
        }
        for row in frame.itertuples(index=False)
    ]
    batch = prepare_trials(trials, geometry)
    # Baseline also needs terminal labels for its separately fitted choice readout.
    data = replace(prepare_data(batch, model), chosen_paths=batch.chosen_paths)
    if model.duration_observation:
        durations = np.zeros(data.fixations.shape, dtype=np.float64)
        for row, values in enumerate(frame.fixation_duration_ms):
            if len(values) != data.lengths[row]:
                raise ValueError("Each fixation requires one duration.")
            durations[row, :len(values)] = values
        data = replace(data, fixation_duration_ms=durations)
    return data, geometry, model, frame
