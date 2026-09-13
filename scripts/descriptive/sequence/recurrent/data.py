"""Causal NumPy inputs from a standalone frozen belief snapshot.

Input t uses trajectory t+1 and only fixations/durations already completed.
The terminal input at t=length is for choice only; later padding is zero.
This module does not fit, import torch, or save caches.
"""

from pathlib import Path
import hashlib

import joblib
import numpy as np
import yaml

from scripts.descriptive.sequence import common
from uncertainty.categorical import CategoricalParams, run_model


DEFAULT_SNAPSHOT = Path("scripts/descriptive/sequence/configs/belief_anchor.yaml")


def load_anchor(checkpoint=None, snapshot_path=None):
    """Load YAML beliefs without opening the historical source joblib.

    Legacy checkpoints resolve to DEFAULT_SNAPSHOT only when source hashes match.
    An explicit snapshot_path overrides config.anchor, but never hash checks.
    """
    if snapshot_path is None:
        configured = None if checkpoint is None else checkpoint["config"].get("anchor")
        snapshot_path = (configured if configured and Path(configured).suffix in (".yaml", ".yml")
                         else DEFAULT_SNAPSHOT)
    path = common.PROJECT_ROOT / snapshot_path
    raw = path.read_bytes()
    snapshot = yaml.safe_load(raw)
    validate_anchor(snapshot)
    if checkpoint is not None:
        if snapshot["source"]["sha256"] != checkpoint["anchor_sha256"]:
            raise ValueError("Belief snapshot source SHA-256 differs from checkpoint anchor_sha256")
        if ("snapshot_sha256" in checkpoint
                and hashlib.sha256(raw).hexdigest() != checkpoint["snapshot_sha256"]):
            raise ValueError("Belief snapshot SHA-256 differs from checkpoint snapshot_sha256")
        if "split" in checkpoint and snapshot["split"] != checkpoint["split"]:
            raise ValueError("Belief snapshot split differs from checkpoint")
    return snapshot


def make_inputs(data, run, durations=None):
    """Return float64 (N,T+1,43/45); durations, if given, have shape (N,T).

    Columns: raw means [0:14], normalized node entropies [14:28], previous
    node one-hot [28:43] (center=0); optional last/cumulative completed
    durations [43:45], each log1p(ms/100). Lengths determine masks only.
    """
    fixations = np.asarray(data.fixations)
    lengths = np.asarray(data.lengths)
    if fixations.ndim != 2:
        raise ValueError("fixations must have shape (N,T)")
    n, t = fixations.shape
    if (lengths.shape != (n,) or not np.isfinite(lengths).all()
            or np.any(lengths != np.floor(lengths)) or np.any(lengths < 0) or np.any(lengths > t)):
        raise ValueError("lengths must be integers in [0,T]")
    means = np.asarray(run.value_trajectory, dtype=np.float64)
    entropy = np.asarray(run.uncertainty_trajectory, dtype=np.float64)
    if means.shape != (n, t + 2, 14) or entropy.shape != means.shape:
        raise ValueError("Replay means/entropy must have shape (N,T+2,14)")
    active = np.arange(t + 1)[None, :] <= lengths[:, None]
    previous = np.column_stack((np.zeros(n, dtype=np.int64), fixations))
    rows, steps = np.nonzero(active)
    nodes = previous[rows, steps]
    if (not np.isfinite(nodes).all() or np.any(nodes != np.floor(nodes))
            or np.any(nodes < 0) or np.any(nodes > 14) or np.any(nodes[steps > 0] == 0)):
        raise ValueError("Previous fixation must be 1..14, with center only at the first input")
    inputs = np.zeros((n, t + 1, 43 if durations is None else 45), dtype=np.float64)
    inputs[:, :, :14] = np.where(active[:, :, None], means[:, 1:], 0.)
    inputs[:, :, 14:28] = np.where(active[:, :, None], entropy[:, 1:], 0.)
    inputs[rows, steps, 28 + nodes.astype(np.int64)] = 1.
    if durations is not None:
        durations = np.asarray(durations, dtype=np.float64)
        if durations.shape != (n, t):
            raise ValueError("durations must have shape (N,T)")
        observed = np.arange(t)[None, :] < lengths[:, None]
        if not np.isfinite(durations[observed]).all() or np.any(durations[observed] <= 0):
            raise ValueError("Observed durations must be finite and positive")
        completed = np.zeros((n, t + 1), dtype=np.float64)
        completed[:, 1:] = np.where(observed, durations, 0.)
        inputs[:, :, 43] = np.where(active, np.log1p(completed / 100.), 0.)
        inputs[:, :, 44] = np.where(active, np.log1p(np.cumsum(completed, axis=1) / 100.), 0.)
    if not np.isfinite(inputs).all():
        raise ValueError("Active belief/time features must be finite")
    return inputs


def validate_anchor(anchor):
    """Validate pure belief structure and provenance before any dataset I/O."""
    if not isinstance(anchor, dict) or anchor.get("schema_version") != "sequence-belief-v1":
        raise ValueError("Anchor must use schema sequence-belief-v1")
    if set(anchor) != {"schema_version", "source", "split", "task", "model", "params"}:
        raise ValueError("Belief snapshot must contain only source, split, task, model and params")
    source = anchor["source"]
    path = Path(source["path"])
    digest = source["sha256"]
    if (path.is_absolute() or ".." in path.parts or not path.parts
            or not isinstance(source["seed"], int) or isinstance(source["seed"], bool)
            or not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Invalid belief source path, seed or SHA-256")
    for section in ("model", "params"):
        if any(any(word in key for word in ("choice", "attention", "duration"))
               or key == "beta_path_gain" for key in anchor[section]):
            raise ValueError("Belief snapshot cannot contain choice, attention or duration mechanisms")
    CategoricalParams(**anchor["params"])
    for value in anchor["params"].values():
        if value is not None and not np.isfinite(np.asarray(value, dtype=np.float64)).all():
            raise ValueError("Belief parameters must be finite")


def load_durations(frame, shape, timed_config):
    """Read actual durations by UID after hashing; never attach them to replay."""
    if timed_config.get("mode", "actual") != "actual":
        raise ValueError("Recurrent time inputs require actual durations")
    relative = Path(timed_config["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Timed path must be project-relative without '..'")
    path = common.PROJECT_ROOT / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != timed_config["sha256"]:
        raise ValueError("Duration data SHA-256 mismatch")
    timed = joblib.load(path).set_index("trial_uid", verify_integrity=True)
    selected = timed.loc[frame.trial_uid, ["session_id", "fixation_seq", "fixation_duration_ms"]]
    if not np.array_equal(selected.session_id.astype(str), frame.session_id.astype(str)):
        raise ValueError("Duration sessions differ from baseline rows")
    durations = np.zeros(shape, dtype=np.float64)
    for row, (saved, expected, values) in enumerate(zip(selected.fixation_seq, frame.fixation_seq,
                                                       selected.fixation_duration_ms, strict=True)):
        if not np.array_equal(saved, expected):
            raise ValueError(f"Duration fixation sequence mismatch: UID={frame.trial_uid.iloc[row]}")
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (len(expected),):
            raise ValueError(f"Duration length mismatch: UID={frame.trial_uid.iloc[row]}")
        durations[row, :len(values)] = values
    return durations


def prepare_subset(anchor_payload, subset, timed_config=None, *, allow_test=False):
    """Return inputs, targets, lengths, choice_targets, trial_ids, sessions, data,
    geometry. Targets are (N,T), zero-based 0..13 with padding -1; choices
    are zero-based indices into geometry.paths. Test requires allow_test=True.
    The same supplied anchor evaluation parameters are replayed for all models.
    """
    if subset not in ("train", "validation", "test"):
        raise ValueError("subset must be train, validation or test")
    if subset == "test" and allow_test is not True:
        raise ValueError("Test inputs require explicit allow_test=True for final evaluation")
    validate_anchor(anchor_payload)
    config, split = anchor_payload, anchor_payload["split"]
    params = CategoricalParams(**anchor_payload["params"])
    data, geometry, model, frame = common.load_subset(config, split, subset)
    sessions = frame.session_id.astype(str).to_numpy(copy=True)
    durations = None if timed_config is None else load_durations(frame, data.fixations.shape, timed_config)
    run = run_model(data, geometry, model, params)
    inputs = make_inputs(data, run, durations)
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    targets = np.full(data.fixations.shape, -1, dtype=np.int64)
    targets[active] = data.fixations[active] - 1
    matches = np.all(data.chosen_paths[:, None, :] == geometry.paths[None, :, :], axis=2)
    if not np.all(matches.sum(axis=1) == 1):
        raise ValueError("Each chosen path must match exactly one geometry path")
    return {"inputs": inputs, "targets": targets, "lengths": data.lengths.copy(),
            "choice_targets": np.argmax(matches, axis=1).astype(np.int64),
            "trial_ids": data.trial_ids.copy(), "sessions": sessions, "data": data, "geometry": geometry}
