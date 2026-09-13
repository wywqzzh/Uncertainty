"""Load the fixed session subsets without copying processed data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, replace
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from uncertainty.categorical import CategoricalConfig, CategoricalData, CategoricalParams, parse_model_config, prepare_data
from uncertainty.task import TaskGeometry, make_geometry, prepare_trials


PROJECT_ROOT = Path(__file__).resolve().parents[3]
NETWORK_KINDS = {"linear43": "linear", "mlp16": "mlp", "gru16": "gru", "gru16-time": "gru"}


def saved_parameters(mapping):
    """Read retained fits; removed parameters must be inactive, never ignored when set."""
    names = {field.name for field in fields(CategoricalParams)}
    if any(value is not None for name, value in mapping.items() if name not in names):
        raise ValueError("Result contains parameters for a removed model mechanism.")
    return CategoricalParams(**{name: value for name, value in mapping.items() if name in names})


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
    return data, geometry, model, frame
