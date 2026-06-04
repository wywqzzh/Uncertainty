# -*- coding: utf-8 -*-
"""Value-conditioned next-layer transition metrics for fixation sequences."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from uncertainty.model.task import NODE_COUNT, POSITION_CLASS_IDS, as_fixation_list
from uncertainty.model.utils import as_float64_vector


LAYER_NODES = {
    1: tuple(int(node) for node in POSITION_CLASS_IDS[0]),
    2: tuple(int(node) for node in POSITION_CLASS_IDS[1]),
    3: tuple(int(node) for node in POSITION_CLASS_IDS[2] + POSITION_CLASS_IDS[3]),
}

SOURCE_ORDER = ("real", "fitted_agent", "optimal_agent")

NODE_TO_LAYER = {
    int(node): int(layer)
    for layer, nodes in LAYER_NODES.items()
    for node in nodes
}


def _node_layer(node: int) -> int | None:
    return NODE_TO_LAYER.get(int(node))


def continuation_records_from_trials(
    trials: Iterable[dict[str, Any]],
    *,
    dataset: str,
    source: str,
) -> pd.DataFrame:
    """Expand trials into value-conditioned next-layer transition events.

    One event is emitted for every adjacent fixation pair ``t -> t + 1`` when
    the current fixation lands on a Layer 1 or Layer 2 node. ``continued`` keeps
    the historical column name, but now equals 1 only when the next fixation
    advances to the next tree layer: Layer 1 -> Layer 2 or Layer 2 -> Layer 3.
    """
    rows: list[dict[str, Any]] = []
    for trial_index, trial in enumerate(trials):
        rewards = as_float64_vector(trial["node_rewards"], NODE_COUNT, "node_rewards")
        fixation_seq = as_fixation_list(trial["fixation_seq"])
        trial_uid = int(trial.get("trial_uid", trial.get("trial_id", trial_index + 1)))
        for fixation_index in range(max(len(fixation_seq) - 1, 0)):
            node = int(fixation_seq[fixation_index])
            next_node = int(fixation_seq[fixation_index + 1])
            layer = _node_layer(node)
            next_layer = _node_layer(next_node)
            if layer not in (1, 2):
                continue
            goes_next_layer = next_layer == layer + 1
            rows.append(
                {
                    "dataset": dataset,
                    "source": source,
                    "trial_uid": trial_uid,
                    "trial_index": int(trial_index),
                    "fixation_index": int(fixation_index),
                    "layer": int(layer),
                    "node": int(node),
                    "next_node": int(next_node),
                    "next_layer": next_layer,
                    "value": float(rewards[node - 1]),
                    "continued": int(goes_next_layer),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "dataset",
            "source",
            "trial_uid",
            "trial_index",
            "fixation_index",
            "layer",
            "node",
            "next_node",
            "next_layer",
            "value",
            "continued",
        ],
    )


def summarize_value_continuation(
    records: pd.DataFrame,
    *,
    value_levels: Iterable[float] | None = None,
) -> pd.DataFrame:
    """Summarize P(next fixation advances one tree layer) by source/layer/value."""
    required = {"dataset", "source", "layer", "value", "continued"}
    missing = sorted(required.difference(records.columns))
    if missing:
        raise ValueError(f"records is missing required columns: {missing}")
    if records.empty:
        return pd.DataFrame(
            columns=[
                "dataset",
                "source",
                "layer",
                "value",
                "p_continue",
                "se",
                "n",
            ]
        )

    if value_levels is None:
        values = sorted(float(value) for value in records["value"].dropna().unique())
    else:
        values = sorted(float(value) for value in value_levels)

    datasets = list(dict.fromkeys(str(item) for item in records["dataset"]))
    sources = [source for source in SOURCE_ORDER if source in set(records["source"])]
    extra_sources = [
        str(source)
        for source in dict.fromkeys(records["source"])
        if str(source) not in SOURCE_ORDER
    ]
    sources.extend(extra_sources)

    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        dataset_records = records.loc[records["dataset"] == dataset]
        for source in sources:
            source_records = dataset_records.loc[dataset_records["source"] == source]
            for layer in (1, 2):
                layer_records = source_records.loc[source_records["layer"] == layer]
                for value in values:
                    group = layer_records.loc[layer_records["value"] == value]
                    n = int(len(group))
                    if n > 0:
                        p = float(np.mean(np.asarray(group["continued"], dtype=np.float64)))
                        se = float(np.sqrt(max(p * (1.0 - p), 0.0) / n))
                    else:
                        p = np.nan
                        se = np.nan
                    rows.append(
                        {
                            "dataset": dataset,
                            "source": source,
                            "layer": int(layer),
                            "value": float(value),
                            "p_continue": p,
                            "se": se,
                            "n": n,
                        }
                    )
    return pd.DataFrame(rows)


__all__ = [
    "LAYER_NODES",
    "NODE_TO_LAYER",
    "SOURCE_ORDER",
    "continuation_records_from_trials",
    "summarize_value_continuation",
]
