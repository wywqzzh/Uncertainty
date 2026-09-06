from __future__ import annotations

import itertools
import unittest

import numpy as np

from uncertainty.categorical import path_choice_probabilities
from uncertainty.task import make_geometry


def enumerate_probabilities(beliefs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    supports = [np.flatnonzero(row) for row in beliefs]
    states = np.array(list(itertools.product(*supports)), dtype=np.int64)
    weights = np.prod(beliefs[np.arange(14)[None, :], states], axis=1)
    scores = (states[:, paths - 1] + 1).sum(axis=2)
    winners = scores == scores.max(axis=1, keepdims=True)
    return (winners * (weights / winners.sum(axis=1))[:, None]).sum(axis=0)


class PathProbabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = make_geometry(1.0).paths

    def test_uniform_and_all_known_ties(self) -> None:
        for beliefs in (np.full((14, 6), 1 / 6), np.eye(6)[np.zeros(14, dtype=int)]):
            np.testing.assert_allclose(
                path_choice_probabilities(beliefs, self.paths), np.full(8, 1 / 8),
                rtol=0, atol=1e-14,
            )

    def test_unique_winners_follow_geometry_path_order(self) -> None:
        for path_index, path in enumerate(self.paths):
            values = np.zeros(14, dtype=int)
            values[path - 1] = 5
            np.testing.assert_array_equal(
                path_choice_probabilities(np.eye(6)[values], self.paths),
                np.eye(8)[path_index],
            )

    def test_three_way_tie_is_not_split_by_subtree(self) -> None:
        values = np.zeros(14, dtype=int)
        values[[6, 7, 10]] = 5
        np.testing.assert_allclose(
            path_choice_probabilities(np.eye(6)[values], self.paths),
            [1 / 3, 1 / 3, 0, 0, 1 / 3, 0, 0, 0], rtol=0, atol=1e-14,
        )

    def test_sparse_beliefs_match_full_enumeration(self) -> None:
        rng = np.random.default_rng(301)
        for _ in range(5):
            beliefs = np.zeros((14, 6))
            for node in range(14):
                categories = rng.choice(6, size=2, replace=False)
                beliefs[node, categories] = rng.dirichlet([0.7, 0.7])
            np.testing.assert_allclose(
                path_choice_probabilities(beliefs, self.paths),
                enumerate_probabilities(beliefs, self.paths), rtol=0, atol=1e-12,
            )

    def test_shared_nodes_with_six_categories_match_enumeration(self) -> None:
        rng = np.random.default_rng(302)
        beliefs = np.eye(6)[rng.integers(0, 6, size=14)]
        beliefs[:6] = rng.dirichlet(np.ones(6), size=6)
        np.testing.assert_allclose(
            path_choice_probabilities(beliefs, self.paths),
            enumerate_probabilities(beliefs, self.paths), rtol=0, atol=1e-12,
        )

    def test_marginalizing_a_known_node_restores_path_probabilities(self) -> None:
        rng = np.random.default_rng(304)
        beliefs = rng.dirichlet(np.ones(6), size=14)
        expected = path_choice_probabilities(beliefs, self.paths)
        for node in range(14):
            marginalized = np.zeros(8)
            temporary = beliefs.copy()
            for value in range(6):
                temporary[node] = np.eye(6)[value]
                marginalized += beliefs[node, value] * path_choice_probabilities(
                    temporary, self.paths
                )
            np.testing.assert_allclose(
                marginalized, expected, rtol=0, atol=1e-12,
            )

    def test_path_order_is_read_from_geometry(self) -> None:
        rng = np.random.default_rng(305)
        beliefs = rng.dirichlet(np.ones(6), size=14)
        expected = path_choice_probabilities(beliefs, self.paths)
        for order in (
            [1, 0, 3, 2, 5, 4, 7, 6],
            [2, 3, 0, 1, 6, 7, 4, 5],
            [4, 5, 6, 7, 0, 1, 2, 3],
        ):
            np.testing.assert_allclose(
                path_choice_probabilities(beliefs, self.paths[order]), expected[order],
                rtol=0, atol=1e-12,
            )

    def test_dense_beliefs_and_inputs_unchanged(self) -> None:
        rng = np.random.default_rng(303)
        for _ in range(10):
            beliefs = rng.dirichlet(np.full(6, 0.3), size=14)
            before = beliefs.copy()
            result = path_choice_probabilities(beliefs, self.paths)
            self.assertEqual(result.shape, (8,))
            self.assertTrue(np.all(np.isfinite(result)))
            self.assertTrue(np.all(result >= 0))
            self.assertAlmostEqual(result.sum(), 1.0, places=14)
            np.testing.assert_array_equal(beliefs, before)


if __name__ == "__main__":
    unittest.main()
