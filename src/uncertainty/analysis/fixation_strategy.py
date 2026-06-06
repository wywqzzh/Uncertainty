# -*- coding: utf-8 -*-
"""Fixation strategy diagnostics for value, uncertainty, and path disambiguation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from uncertainty.model.task import LEGAL_PATHS, NODE_COUNT, PATH_COUNT, as_fixation_list
from uncertainty.model.utils import as_float64_vector


PATH_SETS = tuple(frozenset(int(node) for node in path) for path in LEGAL_PATHS)
DEFAULT_GAP_BINS = (0.0, 1.0, 2.0, 3.0, 4.0, np.inf)
DEFAULT_GAP_LABELS = ("0-1", "1-2", "2-3", "3-4", "4+")


def high_value_percentile(values: np.ndarray, chosen_index: int) -> float:
    """Return percentile of ``values[chosen_index]`` where larger values score higher.

    Ties receive the mid-rank percentile. The result is in ``[0, 1]``; values
    near 1 mean the chosen item is among the largest candidates.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {arr.shape}.")
    index = int(chosen_index)
    if index < 0 or index >= arr.shape[0]:
        raise ValueError(f"chosen_index must be in [0, {arr.shape[0] - 1}], got {index}.")
    chosen = float(arr[index])
    finite = arr[np.isfinite(arr)]
    if finite.size == 0 or not np.isfinite(chosen):
        return float("nan")
    less = float(np.sum(finite < chosen))
    equal = float(np.sum(finite == chosen))
    return float((less + 0.5 * equal) / float(finite.size))


def _as_2d_float_array(value: Any, name: str, width: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"{name} must have shape (T, {width}), got {arr.shape}.")
    return arr


def _top_two_paths(path_scores: np.ndarray, name: str = "path_scores") -> tuple[int, int, float]:
    scores = as_float64_vector(path_scores, PATH_COUNT, name)
    order = np.argsort(-scores, kind="stable")
    first = int(order[0])
    second = int(order[1])
    return first, second, float(scores[first] - scores[second])


def _true_path_rewards(node_rewards: np.ndarray) -> np.ndarray:
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    return np.asarray(
        [sum(float(rewards[int(node) - 1]) for node in path) for path in LEGAL_PATHS],
        dtype=np.float64,
    )


def _path_relation(chosen_node: int, best_path_idx: int, second_path_idx: int) -> tuple[str, bool]:
    node = int(chosen_node)
    best = PATH_SETS[int(best_path_idx)]
    second = PATH_SETS[int(second_path_idx)]
    in_best = node in best
    in_second = node in second
    if in_best and in_second:
        return "shared", False
    if in_best:
        return "best_only", True
    if in_second:
        return "second_only", True
    return "neither", False


def _in_top_two_path_union(chosen_node: int, best_path_idx: int, second_path_idx: int) -> bool:
    node = int(chosen_node)
    top_two_nodes = PATH_SETS[int(best_path_idx)] | PATH_SETS[int(second_path_idx)]
    return bool(node in top_two_nodes)


def _action_value_percentile(action_value_traj: Any, step_index: int, chosen_node: int) -> float:
    if action_value_traj is None:
        return float("nan")
    if step_index >= len(action_value_traj):
        return float("nan")
    item = action_value_traj[step_index]
    if not isinstance(item, dict) or "fixation_values" not in item:
        return float("nan")
    values = np.asarray(item["fixation_values"], dtype=np.float64)
    if values.shape != (NODE_COUNT,):
        return float("nan")
    return high_value_percentile(values, int(chosen_node) - 1)


def strategy_records_from_trials(
    trials: Iterable[dict[str, Any]],
    *,
    dataset: str,
    source: str,
) -> pd.DataFrame:
    """Expand trial trajectories into one row per executed fixation.

    Required trial fields are ``node_rewards``, ``fixation_seq``, ``mu_traj``,
    ``sigma_traj`` and ``mu_path_traj``. ``action_value_traj`` is optional and
    is used only for optimal-agent replay payloads.
    """
    rows: list[dict[str, Any]] = []
    for trial_index, trial in enumerate(trials):
        rewards = as_float64_vector(trial["node_rewards"], NODE_COUNT, "node_rewards")
        fixation_seq = as_fixation_list(trial["fixation_seq"])
        mu_traj = _as_2d_float_array(trial["mu_traj"], "mu_traj", NODE_COUNT)
        sigma_traj = _as_2d_float_array(trial["sigma_traj"], "sigma_traj", NODE_COUNT)
        mu_path_traj = _as_2d_float_array(trial["mu_path_traj"], "mu_path_traj", PATH_COUNT)
        action_value_traj = trial.get("action_value_traj")
        trial_uid = int(trial.get("trial_uid", trial.get("trial_id", trial_index + 1)))
        true_path_rewards = _true_path_rewards(rewards)
        true_best_idx, true_second_idx, true_path_gap = _top_two_paths(
            true_path_rewards,
            "true_path_rewards",
        )

        usable_steps = min(len(fixation_seq), mu_traj.shape[0], sigma_traj.shape[0], mu_path_traj.shape[0])
        for step_index in range(usable_steps):
            chosen_node = int(fixation_seq[step_index])
            chosen_idx = chosen_node - 1
            best_idx, second_idx, path_gap = _top_two_paths(mu_path_traj[step_index], "mu_path")
            path_relation, discriminative = _path_relation(chosen_node, best_idx, second_idx)
            top_two_path = _in_top_two_path_union(chosen_node, best_idx, second_idx)
            true_path_relation, true_discriminative = _path_relation(
                chosen_node,
                true_best_idx,
                true_second_idx,
            )
            true_top_two_path = _in_top_two_path_union(
                chosen_node,
                true_best_idx,
                true_second_idx,
            )
            rows.append(
                {
                    "dataset": dataset,
                    "source": source,
                    "trial_uid": trial_uid,
                    "trial_index": int(trial_index),
                    "step": int(step_index + 1),
                    "chosen_node": chosen_node,
                    "value": float(rewards[chosen_idx]),
                    "value_percentile": high_value_percentile(rewards, chosen_idx),
                    "mu_chosen": float(mu_traj[step_index, chosen_idx]),
                    "sigma_chosen": float(sigma_traj[step_index, chosen_idx]),
                    "uncertainty_percentile": high_value_percentile(sigma_traj[step_index], chosen_idx),
                    "action_value_percentile": _action_value_percentile(
                        action_value_traj, step_index, chosen_node,
                    ),
                    "best_path_index": best_idx,
                    "second_path_index": second_idx,
                    "path_gap": path_gap,
                    "path_relation": path_relation,
                    "discriminative": int(discriminative),
                    "top_two_path": int(top_two_path),
                    "true_best_path_index": true_best_idx,
                    "true_second_path_index": true_second_idx,
                    "true_path_gap": true_path_gap,
                    "true_path_relation": true_path_relation,
                    "true_discriminative": int(true_discriminative),
                    "true_top_two_path": int(true_top_two_path),
                }
            )
    return pd.DataFrame(rows)


def summarize_metric_by_step(records: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return mean/SE summary of one event-level metric by dataset/source/step."""
    required = {"dataset", "source", "step", metric}
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(f"records is missing required columns: {missing}")
    rows: list[dict[str, Any]] = []
    for keys, group in records.groupby(["dataset", "source", "step"], sort=True):
        values = np.asarray(group[metric], dtype=np.float64)
        values = values[np.isfinite(values)]
        n = int(values.size)
        mean = float(np.mean(values)) if n else np.nan
        se = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else (0.0 if n == 1 else np.nan)
        dataset, source, step = keys
        rows.append(
            {
                "dataset": dataset,
                "source": source,
                "step": int(step),
                "metric": metric,
                "mean": mean,
                "se": se,
                "n": n,
            }
        )
    return pd.DataFrame(rows)


def summarize_disambiguation_by_gap(
    records: pd.DataFrame,
    *,
    gap_column: str = "path_gap",
    discriminative_column: str = "discriminative",
    bin_edges: tuple[float, ...] = DEFAULT_GAP_BINS,
    bin_labels: tuple[str, ...] = DEFAULT_GAP_LABELS,
) -> pd.DataFrame:
    """Summarize fixation probability across fixed path-gap value bins.

    ``discriminative_column`` is kept as the argument name for backwards
    compatibility, but callers can pass any 0/1 event column. For the current
    strategy figure we pass ``top_two_path`` or ``true_top_two_path``, meaning
    "the fixation landed on either of the two competing paths."
    """
    required = {"dataset", "source", gap_column, discriminative_column}
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(f"records is missing required columns: {missing}")
    if len(bin_edges) < 2:
        raise ValueError("bin_edges must contain at least two values.")
    if len(bin_labels) != len(bin_edges) - 1:
        raise ValueError("bin_labels length must equal len(bin_edges) - 1.")

    rows: list[dict[str, Any]] = []
    for dataset, dataset_records in records.groupby("dataset", sort=True):
        finite = dataset_records.loc[np.isfinite(dataset_records[gap_column])].copy()
        if finite.empty:
            continue
        finite["path_gap_bin"] = pd.cut(
            finite[gap_column],
            bins=list(bin_edges),
            labels=list(bin_labels),
            right=False,
            include_lowest=True,
        )
        finite = finite.loc[finite["path_gap_bin"].notna()].copy()
        if finite.empty:
            continue
        for keys, group in finite.groupby(["source", "path_gap_bin"], observed=True, sort=False):
            source, gap_bin = keys
            values = np.asarray(group[discriminative_column], dtype=np.float64)
            n = int(values.size)
            p = float(np.mean(values)) if n else np.nan
            se = float(np.sqrt(max(p * (1.0 - p), 0.0) / n)) if n else np.nan
            rows.append(
                {
                    "dataset": dataset,
                    "source": source,
                    "path_gap_bin": str(gap_bin),
                    "p_fixation": p,
                    "p_discriminative": p,
                    "se": se,
                    "n": n,
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "high_value_percentile",
    "strategy_records_from_trials",
    "summarize_disambiguation_by_gap",
    "summarize_metric_by_step",
]
