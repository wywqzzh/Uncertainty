from __future__ import annotations

import itertools
import unittest

import numpy as np

from uncertainty.categorical import node_path_joint_probabilities, path_mutual_information
from uncertainty.task import make_geometry


def enumerate_joint(beliefs: np.ndarray, paths: np.ndarray) -> np.ndarray:
    supports = [np.flatnonzero(row) for row in beliefs]
    states = np.array(list(itertools.product(*supports)), dtype=np.int64)
    weights = np.prod(beliefs[np.arange(14)[None, :], states], axis=1)
    scores = (states[:, paths - 1] + 1).sum(axis=2)
    winners = scores == scores.max(axis=1, keepdims=True)
    path_mass = winners * (weights / winners.sum(axis=1))[:, None]
    joint = np.zeros((14, 6, 8))
    for node in range(14):
        np.add.at(joint[node], states[:, node], path_mass)
    return joint


def entropy(probabilities: np.ndarray) -> float:
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)) / np.log(8))


class PathInformationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.paths = make_geometry(1.0).paths

    def test_unique_winners_follow_geometry_path_order(self) -> None:
        for path_index, path in enumerate(self.paths):
            values = np.zeros(14, dtype=int)
            values[path - 1] = 5
            beliefs = np.eye(6)[values]
            np.testing.assert_allclose(
                node_path_joint_probabilities(beliefs, self.paths),
                beliefs[:, :, None] * np.eye(8)[path_index],
                rtol=0,
                atol=1e-14,
            )
            np.testing.assert_allclose(path_mutual_information(beliefs, self.paths), 0, atol=1e-14)

    def test_known_eight_way_and_asymmetric_three_way_ties(self) -> None:
        for leaves, expected in (
            ([], np.full(8, 1 / 8)),
            ([6, 7, 10], np.array([1 / 3, 1 / 3, 0, 0, 1 / 3, 0, 0, 0])),
        ):
            values = np.zeros(14, dtype=int)
            values[leaves] = 5
            beliefs = np.eye(6)[values]
            np.testing.assert_allclose(
                node_path_joint_probabilities(beliefs, self.paths),
                beliefs[:, :, None] * expected,
                rtol=0,
                atol=1e-14,
            )
            np.testing.assert_allclose(path_mutual_information(beliefs, self.paths), 0, atol=1e-14)

    def test_uncertain_node_can_determine_the_winning_side(self) -> None:
        beliefs = np.eye(6)[np.zeros(14, dtype=int)]
        beliefs[0] = [0.5, 0, 0, 0, 0, 0.5]
        beliefs[1] = [0, 0, 1, 0, 0, 0]
        information = path_mutual_information(beliefs, self.paths)
        self.assertAlmostEqual(information[0], 1 / 3, places=14)
        np.testing.assert_allclose(information[1:], 0, atol=1e-14)

    def test_uncertain_but_irrelevant_node_has_zero_information(self) -> None:
        beliefs = np.eye(6)[np.zeros(14, dtype=int)]
        beliefs[0] = [0, 0, 0, 0, 0, 1]
        beliefs[1] = [0.5, 0.5, 0, 0, 0, 0]
        np.testing.assert_allclose(path_mutual_information(beliefs, self.paths), 0, atol=1e-14)

    def test_sparse_beliefs_match_full_joint_enumeration(self) -> None:
        rng = np.random.default_rng(301)
        for _ in range(4):
            beliefs = np.zeros((14, 6))
            for node in range(14):
                categories = rng.choice(6, size=2, replace=False)
                beliefs[node, categories] = rng.dirichlet([0.7, 0.7])
            expected = enumerate_joint(beliefs, self.paths)
            np.testing.assert_allclose(
                node_path_joint_probabilities(beliefs, self.paths),
                expected,
                rtol=0,
                atol=1e-12,
            )
            path_entropy = entropy(expected[0].sum(axis=0))
            expected_information = np.zeros(14)
            for node in range(14):
                expected_information[node] = path_entropy
                for value in np.flatnonzero(beliefs[node]):
                    expected_information[node] -= beliefs[node, value] * entropy(
                        expected[node, value] / beliefs[node, value]
                    )
            np.testing.assert_allclose(
                path_mutual_information(beliefs, self.paths),
                expected_information,
                rtol=0,
                atol=1e-12,
            )

    def test_shared_nodes_with_six_categories_match_enumeration(self) -> None:
        rng = np.random.default_rng(302)
        beliefs = np.eye(6)[rng.integers(0, 6, size=14)]
        beliefs[:6] = rng.dirichlet(np.ones(6), size=6)
        np.testing.assert_allclose(
            node_path_joint_probabilities(beliefs, self.paths),
            enumerate_joint(beliefs, self.paths),
            rtol=0,
            atol=1e-12,
        )

    def test_mixed_known_nodes_preserve_complete_joint_tables(self) -> None:
        rng = np.random.default_rng(306)
        for uncertain in ([0], [2, 6, 7], [0, 3, 8, 10]):
            beliefs = np.eye(6)[rng.integers(0, 6, size=14)]
            beliefs[uncertain] = rng.dirichlet(np.ones(6), size=len(uncertain))
            expected = enumerate_joint(beliefs, self.paths)
            np.testing.assert_allclose(
                node_path_joint_probabilities(beliefs, self.paths),
                expected,
                rtol=0,
                atol=1e-12,
            )
            marginal = expected[0].sum(axis=0)
            information = np.zeros(14)
            for node in range(14):
                denominator = beliefs[node, :, None] * marginal[None, :]
                positive = expected[node] > 0
                information[node] = np.sum(
                    expected[node][positive] * np.log(expected[node][positive] / denominator[positive])
                ) / np.log(8)
            np.testing.assert_allclose(
                path_mutual_information(beliefs, self.paths),
                information,
                rtol=0,
                atol=1e-12,
            )

    def test_dense_marginals_bounds_and_inputs_unchanged(self) -> None:
        rng = np.random.default_rng(303)
        for concentration in (0.005, 0.1, 1, 10):
            beliefs = rng.dirichlet(np.full(6, concentration), size=14)
            before = beliefs.copy()
            joint = node_path_joint_probabilities(beliefs, self.paths)
            self.assertEqual(joint.shape, (14, 6, 8))
            self.assertTrue(np.all(np.isfinite(joint)))
            self.assertTrue(np.all(joint >= 0))
            np.testing.assert_allclose(joint.sum(axis=2), beliefs, rtol=0, atol=1e-12)
            path_probabilities = joint[0].sum(axis=0)
            np.testing.assert_allclose(
                joint.sum(axis=1),
                np.tile(path_probabilities, (14, 1)),
                rtol=0,
                atol=1e-12,
            )
            information = path_mutual_information(beliefs, self.paths)
            self.assertTrue(np.all(np.isfinite(information)))
            self.assertTrue(np.all(information >= 0))
            upper = np.minimum(entropy(path_probabilities), [entropy(row) for row in beliefs])
            self.assertTrue(np.all(information <= upper + 1e-12))
            np.testing.assert_array_equal(beliefs, before)

    def test_uniform_beliefs_give_uniform_path_marginal(self) -> None:
        beliefs = np.full((14, 6), 1 / 6)
        joint = node_path_joint_probabilities(beliefs, self.paths)
        np.testing.assert_allclose(joint.sum(axis=1), np.full((14, 8), 1 / 8), atol=1e-14)
        self.assertTrue(np.all(path_mutual_information(beliefs, self.paths) > 0))

    def test_path_order_and_node_ids_are_read_from_geometry(self) -> None:
        rng = np.random.default_rng(305)
        beliefs = rng.dirichlet(np.ones(6), size=14)
        expected = node_path_joint_probabilities(beliefs, self.paths)
        for order in (
            [1, 0, 3, 2, 5, 4, 7, 6],
            [2, 3, 0, 1, 6, 7, 4, 5],
            [4, 5, 6, 7, 0, 1, 2, 3],
        ):
            np.testing.assert_allclose(
                node_path_joint_probabilities(beliefs, self.paths[order]),
                expected[:, :, order],
                rtol=0,
                atol=1e-12,
            )
        permutation = rng.permutation(14)
        relabeled = np.empty_like(beliefs)
        relabeled[permutation] = beliefs
        joint = node_path_joint_probabilities(relabeled, permutation[self.paths - 1] + 1)
        np.testing.assert_allclose(joint[permutation], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            path_mutual_information(relabeled, permutation[self.paths - 1] + 1)[permutation],
            path_mutual_information(beliefs, self.paths),
            rtol=0,
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
