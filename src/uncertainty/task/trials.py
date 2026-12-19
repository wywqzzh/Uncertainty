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


def _readonly(values, dtype) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def validate_node(node_id: int, geometry: TaskGeometry) -> int:
    """有效注视只含 1～14。允许 MATLAB 输出的整数浮点值，排除中心和填充。"""
    if isinstance(node_id, (bool, np.bool_)) or node_id not in range(1, geometry.node_count + 1):
        raise ValueError(f"Invalid fixation node: {node_id!r}")
    return int(node_id)


def validate_path(path: Iterable[int], geometry: TaskGeometry) -> tuple[int, int, int]:
    """直接匹配任务的八条路径，同时检查长度、节点编号和父子关系。"""
    nodes = list(path)
    if nodes not in geometry.paths.tolist():
        raise ValueError(f"Invalid task path: {nodes!r}")
    return tuple(map(int, nodes))


def prepare_trials(trials: Sequence[Mapping], geometry: TaskGeometry) -> TrialBatch:
    """从预处理后的记录构造只读批次。长度和填充由此处生成，无需再逐条回查。"""
    n = len(trials)
    lengths = np.array([len(t["fixation_seq"]) for t in trials], dtype=np.int64)
    fixations = np.full((n, lengths.max(initial=0)), -1, dtype=np.int64)
    for i, trial in enumerate(trials):
        fixations[i, : lengths[i]] = [validate_node(j, geometry) for j in trial["fixation_seq"]]

    values = np.array([t["node_values"] for t in trials], dtype=np.float64).reshape(
        n, geometry.node_count
    )
    if not np.isfinite(values).all():
        raise ValueError("Expected one finite value per node")

    def paths(key):
        return _readonly([validate_path(t[key], geometry) for t in trials], np.int64).reshape(n, 3)

    return TrialBatch(
        node_values=_readonly(values, np.float64),
        fixations=_readonly(fixations, np.int64),
        lengths=_readonly(lengths, np.int64),
        chosen_paths=paths("chosen_path"),
        optimal_paths=paths("optimal_path"),
        trial_ids=_readonly([t["trial_id"] for t in trials], np.int64),
    )


def validate_batch(batch: TrialBatch, geometry: TaskGeometry) -> None:
    """从外部直接装载的批次（如参数恢复实验）须核对长度、填充和节点编号。"""
    n = batch.trial_count
    nodes, lengths = batch.fixations, batch.lengths
    values = batch.node_values
    if values.shape != (n, geometry.node_count) or not np.isfinite(values).all():
        raise ValueError("Expected one finite value per node")
    if (
        nodes.ndim != 2
        or nodes.shape[0] != n
        or lengths.shape != (n,)
        or batch.trial_ids.shape != (n,)
    ):
        raise ValueError("Inconsistent trial dimensions")
    if nodes.dtype.kind not in "iu" or lengths.dtype.kind not in "iu":
        raise ValueError("Fixation nodes and lengths must use integer arrays.")
    if np.any((lengths < 0) | (lengths > nodes.shape[1])):
        raise ValueError("Invalid fixation length")
    active = np.arange(nodes.shape[1]) < lengths[:, None]
    if not np.where(active, (nodes >= 1) & (nodes <= geometry.node_count), nodes == -1).all():
        raise ValueError("Invalid fixation node or padding")
    for paths in (batch.chosen_paths, batch.optimal_paths):
        if paths.shape != (n, 3):
            raise ValueError("Expected one three-node path per trial")
        matches = (paths[:, None, :] == geometry.paths).all(axis=-1)
        if not matches.any(axis=1).all():
            raise ValueError("Invalid task path")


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
    "transition_events",
]
