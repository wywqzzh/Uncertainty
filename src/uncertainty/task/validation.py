# -*- coding: utf-8 -*-
"""Task node numbering and path validation helpers."""

from __future__ import annotations

from typing import Iterable

from .constants import DIST_MATRIX_DIM, NODE_COUNT


def as_fixation_list(fixation_seq: Iterable[int]) -> list[int]:
    """Return fixation sequence as valid external node ids in 1..14."""
    seq = [int(node) for node in fixation_seq]
    invalid = [node for node in seq if node < 1 or node > NODE_COUNT]
    if invalid:
        raise ValueError(f"fixation_seq contains invalid node ids: {invalid}.")
    return seq


def node_to_internal(external_node: int) -> int:
    """Convert external node id 1..14 to internal array index 0..13."""
    node = int(external_node)
    if node < 1 or node > NODE_COUNT:
        raise ValueError(f"external_node must be in [1, {NODE_COUNT}], got {node}.")
    return node - 1


def node_to_external(internal_index: int) -> int:
    """Convert internal array index 0..13 to external node id 1..14."""
    idx = int(internal_index)
    if idx < 0 or idx >= NODE_COUNT:
        raise ValueError(f"internal_index must be in [0, {NODE_COUNT - 1}], got {idx}.")
    return idx + 1


def normalize_path(path: Iterable[int]) -> tuple[int, int, int]:
    """Normalize a chosen path-like object into a length-3 node tuple."""
    normalized = tuple(int(node) for node in path)
    if len(normalized) != 3:
        raise ValueError(f"chosen_path must have length 3, got {normalized}.")
    return normalized


def validate_fixation_node(fixation_node: int) -> int:
    """Validate a geometry fixation index, where 0 is center O and 1..14 are nodes."""
    node = int(fixation_node)
    upper = DIST_MATRIX_DIM - 1
    if node < 0 or node > upper:
        raise ValueError(f"fixation_node must be in [0, {upper}], got {node}.")
    return node


__all__ = [
    "as_fixation_list",
    "node_to_external",
    "node_to_internal",
    "normalize_path",
    "validate_fixation_node",
]
