# -*- coding: utf-8 -*-
"""Fixation transition metrics for real-vs-simulated behavior comparisons."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from uncertainty.model.task import LEFT_NODE_IDS, NODE_COUNT, RIGHT_NODE_IDS, as_fixation_list


TRANSITION_TYPE_ORDER = ("child", "parent", "sibling", "same", "cousin", "cross")

PARENT_BY_NODE = {
    1: 0,
    2: 0,
    3: 1,
    4: 1,
    5: 2,
    6: 2,
    7: 3,
    8: 3,
    9: 4,
    10: 4,
    11: 5,
    12: 5,
    13: 6,
    14: 6,
}

SIDE_BY_NODE = {
    **{int(node): "left" for node in LEFT_NODE_IDS},
    **{int(node): "right" for node in RIGHT_NODE_IDS},
}


def classify_transition(current_node: int, next_node: int) -> str:
    """Classify one transition between task nodes into the six tree relations.

    The relation is interpreted from the current fixation to the next fixation.
    ``parent`` and ``child`` are direct tree-edge relations. ``sibling`` means
    the two nodes share the same non-center parent. ``cross`` means the next
    fixation jumps to the opposite left/right subtree. Remaining same-side
    transitions are grouped as ``cousin``.
    """
    current = int(current_node)
    next_ = int(next_node)
    if current < 1 or current > NODE_COUNT:
        raise ValueError(f"current_node must be in [1, {NODE_COUNT}], got {current}.")
    if next_ < 1 or next_ > NODE_COUNT:
        raise ValueError(f"next_node must be in [1, {NODE_COUNT}], got {next_}.")

    if current == next_:
        return "same"

    current_parent = PARENT_BY_NODE[current]
    next_parent = PARENT_BY_NODE[next_]
    if current_parent != 0 and next_ == current_parent:
        return "parent"
    if next_parent == current:
        return "child"
    if current_parent != 0 and current_parent == next_parent:
        return "sibling"
    if SIDE_BY_NODE[current] != SIDE_BY_NODE[next_]:
        return "cross"
    return "cousin"


def iter_fixation_transitions(fixation_seq: Iterable[int]) -> Iterable[tuple[int, int, str]]:
    """Yield ``(current_node, next_node, transition_type)`` for adjacent fixations."""
    nodes = as_fixation_list(fixation_seq)
    for current, next_ in zip(nodes[:-1], nodes[1:]):
        yield int(current), int(next_), classify_transition(current, next_)


def transition_records_from_sequences(
    fixation_sequences: Iterable[Iterable[int]],
    *,
    dataset: str,
    source: str,
) -> pd.DataFrame:
    """Expand fixation sequences into one row per adjacent transition."""
    rows: list[dict[str, Any]] = []
    for trial_index, fixation_seq in enumerate(fixation_sequences):
        for current_node, next_node, transition_type in iter_fixation_transitions(fixation_seq):
            rows.append(
                {
                    "dataset": dataset,
                    "source": source,
                    "trial_index": int(trial_index),
                    "current_node": int(current_node),
                    "next_node": int(next_node),
                    "transition_type": transition_type,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "source",
            "trial_index",
            "current_node",
            "next_node",
            "transition_type",
        ],
    )


def summarize_transition_types(
    fixation_sequences: Iterable[Iterable[int]],
    *,
    dataset: str,
    source: str,
    n_trials: int | None = None,
) -> pd.DataFrame:
    """Return global transition-type counts and percentages for one dataset/source."""
    records = transition_records_from_sequences(fixation_sequences, dataset=dataset, source=source)
    total = int(len(records))
    counts = (
        records["transition_type"].value_counts().to_dict()
        if total > 0
        else {}
    )
    trial_count = int(n_trials) if n_trials is not None else int(records["trial_index"].nunique())
    rows = []
    for transition_type in TRANSITION_TYPE_ORDER:
        count = int(counts.get(transition_type, 0))
        proportion = float(count / total) if total > 0 else 0.0
        rows.append(
            {
                "dataset": dataset,
                "source": source,
                "transition_type": transition_type,
                "count": count,
                "proportion": proportion,
                "percentage": 100.0 * proportion,
                "n_transitions": total,
                "n_trials": trial_count,
            }
        )
    return pd.DataFrame(rows)


def summarize_transition_types_by_current_node(
    fixation_sequences: Iterable[Iterable[int]],
    *,
    dataset: str,
    source: str,
) -> pd.DataFrame:
    """Return transition-type percentages separately for each current node."""
    records = transition_records_from_sequences(fixation_sequences, dataset=dataset, source=source)
    rows: list[dict[str, Any]] = []
    for current_node in range(1, NODE_COUNT + 1):
        node_records = records.loc[records["current_node"] == current_node]
        total = int(len(node_records))
        counts = (
            node_records["transition_type"].value_counts().to_dict()
            if total > 0
            else {}
        )
        for transition_type in TRANSITION_TYPE_ORDER:
            count = int(counts.get(transition_type, 0))
            proportion = float(count / total) if total > 0 else 0.0
            rows.append(
                {
                    "dataset": dataset,
                    "source": source,
                    "current_node": int(current_node),
                    "transition_type": transition_type,
                    "count": count,
                    "proportion": proportion,
                    "percentage": 100.0 * proportion,
                    "n_transitions_from_current": total,
                }
            )
    return pd.DataFrame(rows)


def compare_transition_type_summaries(long_summary: pd.DataFrame) -> pd.DataFrame:
    """Build a real-vs-simulated wide comparison table from long summaries."""
    required = {"dataset", "source", "transition_type", "count", "percentage", "n_transitions", "n_trials"}
    missing = sorted(required.difference(long_summary.columns))
    if missing:
        raise ValueError(f"long_summary is missing required columns: {missing}")

    real = long_summary.loc[long_summary["source"] == "real"].copy()
    sim = long_summary.loc[long_summary["source"] == "simulated"].copy()
    merged = real.merge(
        sim,
        on=["dataset", "transition_type"],
        how="outer",
        suffixes=("_real", "_simulated"),
    )
    for column in (
        "count_real",
        "count_simulated",
        "percentage_real",
        "percentage_simulated",
        "n_transitions_real",
        "n_transitions_simulated",
        "n_trials_real",
        "n_trials_simulated",
    ):
        merged[column] = merged[column].fillna(0.0)
    merged["percentage_delta_sim_minus_real"] = (
        np.asarray(merged["percentage_simulated"], dtype=np.float64)
        - np.asarray(merged["percentage_real"], dtype=np.float64)
    )
    type_order = {name: idx for idx, name in enumerate(TRANSITION_TYPE_ORDER)}
    merged["_transition_order"] = merged["transition_type"].map(type_order)
    merged = merged.sort_values(["dataset", "_transition_order"]).drop(columns=["_transition_order"])
    return merged.reset_index(drop=True)


__all__ = [
    "PARENT_BY_NODE",
    "SIDE_BY_NODE",
    "TRANSITION_TYPE_ORDER",
    "classify_transition",
    "compare_transition_type_summaries",
    "iter_fixation_transitions",
    "summarize_transition_types",
    "summarize_transition_types_by_current_node",
    "transition_records_from_sequences",
]
