from __future__ import annotations

import numpy as np
from scipy.spatial import distance_matrix as scipy_distance_matrix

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


def build_geometry(l: float = 1.0) -> dict:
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

    center_coord = np.array([[0.0, 0.0]], dtype=np.float64)
    all_coords = np.vstack([center_coord, node_coords])
    dist_matrix = scipy_distance_matrix(all_coords, all_coords).astype(np.float64)

    path_indices = np.array([[node - 1 for node in path] for path in LEGAL_PATHS], dtype=np.int64)
    side_left_mask = np.array(
        [1.0 if (idx + 1) in LEFT_NODE_IDS else 0.0 for idx in range(14)], dtype=np.float64
    )
    position_class_index = np.full(14, 3, dtype=np.int64)
    for class_idx, node_ids in enumerate(POSITION_CLASS_IDS):
        for node_id in node_ids:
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
