# -*- coding: utf-8 -*-
"""Geometry and path definitions for the 14-node tree task."""

from __future__ import annotations

import numpy as np
from scipy.spatial import distance_matrix as scipy_distance_matrix

from .constants import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT

LEGAL_PATHS = [
    (1, 3, 7),
    (1, 3, 8),
    (1, 4, 9),
    (1, 4, 10),
    (2, 5, 11),
    (2, 5, 12),
    (2, 6, 13),
    (2, 6, 14),
]

LEFT_NODE_IDS = (1, 3, 4, 7, 8, 9, 10)
RIGHT_NODE_IDS = (2, 5, 6, 11, 12, 13, 14)

POSITION_CLASS_IDS = (
    (1, 2),
    (3, 4, 5, 6),
    (7, 10, 11, 14),
    (8, 9, 12, 13),
)

if len(LEGAL_PATHS) != PATH_COUNT:
    raise ValueError(f"LEGAL_PATHS length ({len(LEGAL_PATHS)}) != PATH_COUNT ({PATH_COUNT}).")


def build_geometry(l: float = 1.0) -> dict:
    """Build the fixed task geometry.

    External task nodes are numbered 1..14.  The center fixation point O is
    only represented in geometry arrays as index 0.
    """
    if l <= 0.0:
        raise ValueError(f"l must be positive, got {l}.")

    edge_length = float(l)
    a_coord = 1.0 + np.sqrt(3.0) / 2.0
    cos15 = np.cos(np.radians(15.0))
    sin15 = np.sin(np.radians(15.0))
    cos75 = np.cos(np.radians(75.0))
    sin75 = np.sin(np.radians(75.0))

    node_coords = np.array(
        [
            [-1.0, 0.0],
            [1.0, 0.0],
            [-a_coord, 0.5],
            [-a_coord, -0.5],
            [a_coord, 0.5],
            [a_coord, -0.5],
            [-(a_coord + cos15), 0.5 - sin15],
            [-(a_coord + cos75), 0.5 + sin75],
            [-(a_coord + cos75), -(0.5 + sin75)],
            [-(a_coord + cos15), -(0.5 - sin15)],
            [a_coord + cos75, 0.5 + sin75],
            [a_coord + cos15, 0.5 - sin15],
            [a_coord + cos15, -(0.5 - sin15)],
            [a_coord + cos75, -(0.5 + sin75)],
        ],
        dtype=np.float64,
    ) * edge_length

    if node_coords.shape[0] != NODE_COUNT:
        raise ValueError(f"node_coords has {node_coords.shape[0]} nodes, expected {NODE_COUNT}.")

    center_coord = np.array([[0.0, 0.0]], dtype=np.float64)
    all_coords = np.vstack([center_coord, node_coords])
    dist_matrix = scipy_distance_matrix(all_coords, all_coords).astype(np.float64)

    if dist_matrix.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix shape is {dist_matrix.shape}, "
            f"expected ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM})."
        )

    path_indices = np.array(
        [[i - 1, j - 1, k - 1] for (i, j, k) in LEGAL_PATHS],
        dtype=np.int32,
    )
    side_left_mask = np.array(
        [1.0 if node_id in LEFT_NODE_IDS else 0.0 for node_id in range(1, NODE_COUNT + 1)],
        dtype=np.float64,
    )
    position_class_index = np.empty(NODE_COUNT, dtype=np.int64)
    for class_idx, node_group in enumerate(POSITION_CLASS_IDS):
        for node_id in node_group:
            position_class_index[node_id - 1] = class_idx

    return {
        "l": edge_length,
        "node_coords": node_coords,
        "all_coords": all_coords,
        "dist_matrix": dist_matrix,
        "legal_paths": list(LEGAL_PATHS),
        "path_indices": path_indices,
        "side_left_mask": side_left_mask,
        "position_class_index": position_class_index,
    }


__all__ = [
    "LEGAL_PATHS",
    "LEFT_NODE_IDS",
    "POSITION_CLASS_IDS",
    "RIGHT_NODE_IDS",
    "build_geometry",
]
