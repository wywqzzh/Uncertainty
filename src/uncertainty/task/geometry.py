"""Geometry of the fixed 14-node tree task."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TaskGeometry:
    """All node-indexed task structure, including center node 0."""

    coordinates: np.ndarray
    distances: np.ndarray
    descendants: np.ndarray
    paths: np.ndarray
    side: np.ndarray

    @property
    def node_count(self) -> int:
        return int(self.coordinates.shape[0] - 1)

    @property
    def path_count(self) -> int:
        return int(self.paths.shape[0])


def _readonly(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def make_geometry(scale: float, layout: str = "tilted") -> TaskGeometry:
    """Build the center (0), task nodes (1..14), paths, and feature geometry."""
    edge = float(scale)
    if not np.isfinite(edge) or edge <= 0.0:
        raise ValueError(f"scale must be finite and positive, got {scale!r}.")

    a = 1.0 + np.sqrt(3.0) / 2.0
    cos15, sin15 = np.cos(np.deg2rad(15.0)), np.sin(np.deg2rad(15.0))
    cos75, sin75 = np.cos(np.deg2rad(75.0)), np.sin(np.deg2rad(75.0))
    task_coordinates = np.array(
        [
            [-1.0, 0.0], [1.0, 0.0],
            [-a, 0.5], [-a, -0.5], [a, 0.5], [a, -0.5],
            [-(a + cos15), 0.5 - sin15],
            [-(a + cos75), 0.5 + sin75],
            [-(a + cos75), -(0.5 + sin75)],
            [-(a + cos15), -(0.5 - sin15)],
            [a + cos75, 0.5 + sin75],
            [a + cos15, 0.5 - sin15],
            [a + cos15, -(0.5 - sin15)],
            [a + cos75, -(0.5 + sin75)],
        ],
        dtype=np.float64,
    ) * edge
    if layout == "bhv":
        task_coordinates[6:] = edge * np.array([
            [-a, 1.5], [-a - 1, .5], [-a - 1, -.5], [-a, -1.5],
            [a, 1.5], [a + 1, .5], [a + 1, -.5], [a, -1.5],
        ])
    elif layout != "tilted":
        raise ValueError("layout must be 'tilted' or 'bhv'.")
    coordinates = np.vstack((np.zeros((1, 2), dtype=np.float64), task_coordinates))
    delta = coordinates[:, None, :] - coordinates[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))

    paths = np.array(
        [
            [1, 3, 7], [1, 3, 8], [1, 4, 9], [1, 4, 10],
            [2, 5, 11], [2, 5, 12], [2, 6, 13], [2, 6, 14],
        ],
        dtype=np.int64,
    )
    parents = np.array([-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=np.int64)
    descendants: list[set[int]] = [set() for _ in range(coordinates.shape[0])]
    for node in range(1, coordinates.shape[0]):
        stack = [child for child in range(1, coordinates.shape[0]) if parents[child] == node]
        while stack:
            child = stack.pop()
            descendants[node].add(child)
            stack.extend(
                grandchild
                for grandchild in range(1, coordinates.shape[0])
                if parents[grandchild] == child
            )

    descendant_matrix = np.zeros((coordinates.shape[0], coordinates.shape[0]), dtype=np.bool_)
    for source in range(1, coordinates.shape[0]):
        for target in descendants[source]:
            descendant_matrix[source, target] = True
    side = np.zeros(coordinates.shape[0], dtype=np.float64)
    side[[1, 3, 4, 7, 8, 9, 10]] = 1.0
    return TaskGeometry(
        coordinates=_readonly(coordinates, np.float64),
        distances=_readonly(distances, np.float64),
        descendants=_readonly(descendant_matrix, np.bool_),
        paths=_readonly(paths, np.int64),
        side=_readonly(side, np.float64),
    )


__all__ = ["TaskGeometry", "make_geometry"]
