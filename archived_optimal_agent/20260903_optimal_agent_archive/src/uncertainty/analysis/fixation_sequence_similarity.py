# -*- coding: utf-8 -*-
"""Trial-paired fixation sequence similarity metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


def as_node_sequence(value: Any) -> list[int]:
    """Return a fixation sequence as a list of integer node ids."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return [int(node) for node in value]


def unique_jaccard(real: Sequence[int], candidate: Sequence[int]) -> float:
    """Compare which unique nodes were fixated, ignoring order and repeats."""
    real_set = set(int(node) for node in real)
    candidate_set = set(int(node) for node in candidate)
    union = real_set | candidate_set
    if not union:
        return 1.0
    return float(len(real_set & candidate_set) / len(union))


def multiset_overlap(real: Sequence[int], candidate: Sequence[int]) -> float:
    """Compare fixation content while preserving repeated visits but not order."""
    real_counts = Counter(int(node) for node in real)
    candidate_counts = Counter(int(node) for node in candidate)
    nodes = set(real_counts) | set(candidate_counts)
    if not nodes:
        return 1.0
    shared = sum(min(real_counts[node], candidate_counts[node]) for node in nodes)
    total = sum(max(real_counts[node], candidate_counts[node]) for node in nodes)
    return float(shared / total) if total else 1.0


def lcs_length(real: Sequence[int], candidate: Sequence[int]) -> int:
    """Return longest-common-subsequence length for two short fixation sequences."""
    a = [int(node) for node in real]
    b = [int(node) for node in candidate]
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for node_a in a:
        current = [0] * (len(b) + 1)
        for idx_b, node_b in enumerate(b, start=1):
            if node_a == node_b:
                current[idx_b] = previous[idx_b - 1] + 1
            else:
                current[idx_b] = max(previous[idx_b], current[idx_b - 1])
        previous = current
    return int(previous[-1])


def lcs_similarity(real: Sequence[int], candidate: Sequence[int]) -> float:
    """Compare sequences with a relaxed order constraint and unequal lengths."""
    denominator = max(len(real), len(candidate))
    if denominator == 0:
        return 1.0
    return float(lcs_length(real, candidate) / denominator)


def compute_sequence_similarity_rows(
    *,
    dataset: str,
    real_sequences: Mapping[int, Sequence[int]],
    candidate_sequences: Mapping[int, Sequence[int]],
    source: str,
) -> list[dict[str, Any]]:
    """Compute all sequence metrics for trial ids present in both inputs."""
    rows: list[dict[str, Any]] = []
    shared_trial_uids = sorted(set(real_sequences).intersection(candidate_sequences))
    for trial_uid in shared_trial_uids:
        real = as_node_sequence(real_sequences[trial_uid])
        candidate = as_node_sequence(candidate_sequences[trial_uid])
        real_len = int(len(real))
        candidate_len = int(len(candidate))
        rows.append(
            {
                "dataset": str(dataset),
                "source": str(source),
                "trial_uid": int(trial_uid),
                "unique_jaccard": unique_jaccard(real, candidate),
                "multiset_overlap": multiset_overlap(real, candidate),
                "lcs_similarity": lcs_similarity(real, candidate),
                "real_len": real_len,
                "candidate_len": candidate_len,
                "len_ratio": float(candidate_len / real_len) if real_len else np.nan,
                "len_delta": int(candidate_len - real_len),
            }
        )
    return rows


def summarize_sequence_similarity(records: pd.DataFrame) -> pd.DataFrame:
    """Return dataset/source mean summaries for the sequence metrics."""
    metrics = ("unique_jaccard", "multiset_overlap", "lcs_similarity", "len_ratio")
    rows: list[dict[str, Any]] = []
    for (dataset, source), group in records.groupby(["dataset", "source"], sort=True):
        row: dict[str, Any] = {
            "dataset": str(dataset),
            "source": str(source),
            "n_trials": int(len(group)),
            "mean_real_len": float(np.mean(group["real_len"])) if len(group) else np.nan,
            "mean_candidate_len": float(np.mean(group["candidate_len"])) if len(group) else np.nan,
        }
        for metric in metrics:
            values = np.asarray(group[metric], dtype=np.float64)
            values = values[np.isfinite(values)]
            row[f"mean_{metric}"] = float(np.mean(values)) if values.size else np.nan
            row[f"median_{metric}"] = float(np.median(values)) if values.size else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "as_node_sequence",
    "compute_sequence_similarity_rows",
    "lcs_length",
    "lcs_similarity",
    "multiset_overlap",
    "summarize_sequence_similarity",
    "unique_jaccard",
]
