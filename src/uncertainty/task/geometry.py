"""Geometry of the fixed 14-node tree task."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TaskGeometry:
    """All node-indexed task structure, including center node 0."""

    coordinates: np.ndarray
    distances: np.ndarray
    tree_distances: np.ndarray
    descendants: np.ndarray
    ancestors: np.ndarray
    same_level: np.ndarray
    paths: np.ndarray
    path_mask: np.ndarray
    side: np.ndarray
    node_class: np.ndarray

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


def make_geometry(scale: float) -> TaskGeometry:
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
    path_mask = np.zeros((paths.shape[0], coordinates.shape[0]), dtype=np.bool_)
    for path_index, path in enumerate(paths):
        path_mask[path_index, path] = True

    parents = np.array([-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], dtype=np.int64)
    adjacency = [[] for _ in range(coordinates.shape[0])]
    for child in range(1, coordinates.shape[0]):
        parent = int(parents[child])
        adjacency[child].append(parent)
        adjacency[parent].append(child)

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
    ancestor_matrix = descendant_matrix.T.copy()

    depths = np.full(coordinates.shape[0], -1, dtype=np.int64)
    depths[0] = 0
    for node in range(1, coordinates.shape[0]):
        depths[node] = depths[parents[node]] + 1
    same_level = depths[:, None] == depths[None, :]
    np.fill_diagonal(same_level, False)
    same_level[0] = False
    same_level[:, 0] = False

    tree_distances = np.zeros((coordinates.shape[0], coordinates.shape[0]), dtype=np.float64)
    for source in range(1, coordinates.shape[0]):
        graph_distance = np.full(coordinates.shape[0], -1, dtype=np.int64)
        graph_distance[source] = 0
        queue = [source]
        for node in queue:
            for neighbor in adjacency[node]:
                if graph_distance[neighbor] < 0:
                    graph_distance[neighbor] = graph_distance[node] + 1
                    queue.append(neighbor)
        for target in range(coordinates.shape[0]):
            if target == source:
                continue
            sign = 1.0 if target in descendants[source] else -1.0
            tree_distances[source, target] = sign * float(graph_distance[target])

    side = np.zeros(coordinates.shape[0], dtype=np.float64)
    side[[1, 3, 4, 7, 8, 9, 10]] = 1.0
    node_class = np.full(coordinates.shape[0], -1, dtype=np.int64)
    for class_index, nodes in enumerate(((1, 2), (3, 4, 5, 6), (7, 10, 11, 14), (8, 9, 12, 13))):
        node_class[list(nodes)] = class_index

    return TaskGeometry(
        coordinates=_readonly(coordinates, np.float64),
        distances=_readonly(distances, np.float64),
        tree_distances=_readonly(tree_distances, np.float64),
        descendants=_readonly(descendant_matrix, np.bool_),
        ancestors=_readonly(ancestor_matrix, np.bool_),
        same_level=_readonly(same_level, np.bool_),
        paths=_readonly(paths, np.int64),
        path_mask=_readonly(path_mask, np.bool_),
        side=_readonly(side, np.float64),
        node_class=_readonly(node_class, np.int64),
    )


def relative_direction_features() -> tuple[np.ndarray, np.ndarray]:
    """Return (vertical, horizontal) source-to-target features for the display layout.

    Display rows/columns are ordinal labels, not the legacy metric coordinates.
    Node 0 is the center; positive features mean up/right, with ties set to zero.
    """
    height = np.array([0, 0, 0, 1, -1, 1, -1, 2, 1, -1, -2, 2, 1, -1, -2])
    column = np.array([0, -1, 1, -2, -2, 2, 2, -2, -3, -3, -2, 2, 3, 3, 2])
    vertical = 0.5 * np.sign(height[None, :] - height[:, None])
    horizontal = 0.5 * np.sign(column[None, :] - column[:, None])
    return _readonly(vertical, np.float64), _readonly(horizontal, np.float64)


def centered_distances(geometry: TaskGeometry, current_node: int) -> np.ndarray:
    """Return centered distances from one location to task nodes 1..14."""
    node = int(current_node)
    if node < 0 or node > geometry.node_count:
        raise ValueError(f"current_node must be in [0, {geometry.node_count}], got {node}.")
    values = np.asarray(geometry.distances[node, 1:], dtype=np.float64)
    return values - float(np.mean(values))


def centered_tree_distances(geometry: TaskGeometry, current_node: int) -> np.ndarray:
    """Return centered signed tree distances to task nodes 1..14."""
    node = int(current_node)
    if node < 0 or node > geometry.node_count:
        raise ValueError(f"current_node must be in [0, {geometry.node_count}], got {node}.")
    values = np.asarray(geometry.tree_distances[node, 1:], dtype=np.float64)
    return values - float(np.mean(values))


__all__ = ["TaskGeometry", "centered_distances", "centered_tree_distances", "make_geometry"]
