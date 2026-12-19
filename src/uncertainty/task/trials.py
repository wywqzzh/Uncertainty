"""Validated array representation for observed task trials."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from uncertainty.task.geometry import TaskGeometry, legal_targets


@dataclass(frozen=True)
class TrialBatch:
    """Padded observed trials using task node IDs 1..14 and padding -1."""

    node_values: np.ndarray
    fixations: np.ndarray
    lengths: np.ndarray
    chosen_paths: np.ndarray
    optimal_paths: np.ndarray
    trial_ids: np.ndarray

    @property
    def trial_count(self) -> int:
        return int(self.node_values.shape[0])

    @property
    def max_fixations(self) -> int:
        return int(self.fixations.shape[1])


def _readonly(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def validate_node(node_id: int, geometry: TaskGeometry) -> int:
    """Validate an observable task node ID; center node 0 is excluded."""
    node = int(node_id)
    if node < 1 or node > geometry.node_count:
        raise ValueError(f"node must be in [1, {geometry.node_count}], got {node}.")
    return node


def validate_path(path: Iterable[int], geometry: TaskGeometry) -> tuple[int, int, int]:
    """Validate and normalize one of the task's legal paths."""
    nodes = tuple(int(node) for node in path)
    if len(nodes) != int(geometry.paths.shape[1]):
        raise ValueError(f"path must contain three nodes, got {nodes!r}.")
    if nodes not in {tuple(int(node) for node in row) for row in geometry.paths}:
        raise ValueError(f"path is not legal: {nodes!r}.")
    return nodes


def prepare_trials(
    trials: Sequence[Mapping[str, object]],
    geometry: TaskGeometry,
) -> TrialBatch:
    """Validate trial mappings and convert them once to padded NumPy arrays."""
    trial_count = len(trials)
    sequences: list[tuple[int, ...]] = []
    for trial in trials:
        sequence = tuple(validate_node(node, geometry) for node in trial["fixation_seq"])  # type: ignore[arg-type]
        sequences.append(sequence)
    max_fixations = max((len(sequence) for sequence in sequences), default=0)

    node_values = np.empty((trial_count, geometry.node_count), dtype=np.float64)
    fixations = np.full((trial_count, max_fixations), -1, dtype=np.int64)
    lengths = np.empty(trial_count, dtype=np.int64)
    chosen_paths = np.empty((trial_count, 3), dtype=np.int64)
    optimal_paths = np.empty((trial_count, 3), dtype=np.int64)
    trial_ids = np.empty(trial_count, dtype=np.int64)

    for trial_index, (trial, sequence) in enumerate(zip(trials, sequences, strict=True)):
        values = np.asarray(trial["node_values"], dtype=np.float64)
        if values.shape != (geometry.node_count,):
            raise ValueError(
                f"node_values must have shape ({geometry.node_count},), got {values.shape}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("node_values must contain only finite values.")
        node_values[trial_index] = values
        lengths[trial_index] = len(sequence)
        if sequence:
            fixations[trial_index, : len(sequence)] = sequence
        chosen_paths[trial_index] = validate_path(trial["chosen_path"], geometry)  # type: ignore[arg-type]
        optimal_paths[trial_index] = validate_path(trial["optimal_path"], geometry)  # type: ignore[arg-type]
        trial_ids[trial_index] = int(trial["trial_id"])

    batch = TrialBatch(
        node_values=_readonly(node_values, np.float64),
        fixations=_readonly(fixations, np.int64),
        lengths=_readonly(lengths, np.int64),
        chosen_paths=_readonly(chosen_paths, np.int64),
        optimal_paths=_readonly(optimal_paths, np.int64),
        trial_ids=_readonly(trial_ids, np.int64),
    )
    validate_batch(batch, geometry)
    return batch


def validate_batch(batch: TrialBatch, geometry: TaskGeometry) -> None:
    """Validate shape, numbering, padding, paths, and trial identity."""
    trial_count = batch.node_values.shape[0]
    if batch.node_values.shape != (trial_count, geometry.node_count):
        raise ValueError("node_values has an invalid shape.")
    if batch.fixations.ndim != 2 or batch.fixations.shape[0] != trial_count:
        raise ValueError("fixations must have shape (N, T).")
    if batch.lengths.shape != (trial_count,) or batch.trial_ids.shape != (trial_count,):
        raise ValueError("lengths and trial_ids must have shape (N,).")
    if batch.chosen_paths.shape != (trial_count, 3) or batch.optimal_paths.shape != (
        trial_count,
        3,
    ):
        raise ValueError("chosen_paths and optimal_paths must have shape (N, 3).")
    if not np.all(np.isfinite(batch.node_values)):
        raise ValueError("node_values must contain only finite values.")
    if np.unique(batch.trial_ids).size != trial_count:
        raise ValueError("trial_ids must be unique.")
    for trial_index in range(trial_count):
        length = int(batch.lengths[trial_index])
        if length < 0 or length > batch.fixations.shape[1]:
            raise ValueError(f"invalid fixation length at trial {trial_index}: {length}.")
        active = batch.fixations[trial_index, :length]
        padding = batch.fixations[trial_index, length:]
        if np.any(active < 1) or np.any(active > geometry.node_count):
            raise ValueError(f"invalid fixation node at trial {trial_index}.")
        if np.any(padding != -1):
            raise ValueError(f"fixation padding must be -1 at trial {trial_index}.")
        validate_path(batch.chosen_paths[trial_index], geometry)
        validate_path(batch.optimal_paths[trial_index], geometry)


def transition_events(trials):
    """Return trial, target ordinal (one-based), source, alternatives and observed column."""

    nodes = trials.fixations
    trial, t = np.nonzero(np.arange(1, nodes.shape[1]) < trials.lengths[:, None])
    current = nodes[trial, t]
    following = nodes[trial, t + 1]
    if np.any(
        (current < 1) | (current > 14) | (following < 1) | (following > 14) | (current == following)
    ):
        raise ValueError("Expected distinct consecutive nodes in 1..14")
    targets = legal_targets(14)[current - 1]
    choice = (targets == following[:, None]).argmax(axis=1)
    return dict(trial=trial, step=t + 2, current=current, targets=targets, choice=choice)


__all__ = [
    "TrialBatch",
    "prepare_trials",
    "validate_batch",
    "validate_node",
    "validate_path",
    'transition_events',
]
