"""Shared task geometry and external trial numbering."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from uncertainty.task import make_geometry, prepare_trials
from uncertainty.task.trials import (
    transition_events,
    validate_batch,
    validate_node,
    validate_path,
)


class TaskTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.0)

    def test_nodes_are_never_truncated_to_a_legal_path(self):
        self.assertEqual(validate_path([1.0, np.int32(3), np.float64(7)], self.geometry), (1, 3, 7))
        for value in (1.9, np.float32(1.5), np.nan, np.inf, True, np.bool_(True), "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_node(value, self.geometry)
        with self.assertRaises(ValueError):
            validate_path([1.4, 3.6, 7.5], self.geometry)

    def test_external_batch_has_the_same_path_and_padding_rules(self):
        trial = dict(
            trial_id=1,
            node_values=np.ones(14),
            fixation_seq=[1, 3],
            chosen_path=[1, 3, 7],
            optimal_path=[1, 3, 8],
        )
        batch = prepare_trials([trial, dict(trial, trial_id=2, fixation_seq=[])], self.geometry)
        validate_batch(batch, self.geometry)
        np.testing.assert_array_equal(batch.fixations[1], [-1, -1])
        with self.assertRaises(ValueError):
            validate_batch(replace(batch, lengths=np.array([1, 0])), self.geometry)
        invalid = [1, 3, 9]
        with self.assertRaises(ValueError):
            prepare_trials([dict(trial, chosen_path=invalid)], self.geometry)
        with self.assertRaises(ValueError):
            validate_batch(replace(batch, chosen_paths=np.array([invalid, invalid])), self.geometry)

    def test_transition_events_skip_first_fixation_and_padding(self):
        trials = SimpleNamespace(
            fixations=np.array([[-1, -1, -1], [1, -1, -1], [14, 3, 7]]), lengths=np.array([0, 1, 3])
        )
        events = transition_events(trials)
        np.testing.assert_array_equal(events["trial"], [2, 2])
        np.testing.assert_array_equal(events["step"], [2, 3])
        np.testing.assert_array_equal(events["current"], [14, 3])
        np.testing.assert_array_equal(events["targets"][np.arange(2), events["choice"]], [3, 7])
        self.assertEqual(events["targets"].shape, (2, 13))
        self.assertTrue(np.all(np.diff(events["targets"], axis=1) > 0))
        self.assertFalse((events["current"][:, None] == events["targets"]).any())
        trials.fixations[2, 1] = 14
        with self.assertRaisesRegex(ValueError, "distinct"):
            transition_events(trials)

    def test_empty_sequence_has_no_transition(self):
        trials = SimpleNamespace(fixations=np.empty((1, 0), dtype=int), lengths=np.array([0]))
        self.assertEqual(transition_events(trials)["targets"].shape, (0, 13))

    def test_geometry_uses_one_consistent_fifteen_node_index(self):
        geometry = self.geometry
        self.assertEqual(geometry.coordinates.shape, (15, 2))
        for name in ("distances", "descendants"):
            self.assertEqual(getattr(geometry, name).shape, (15, 15))
        self.assertEqual(geometry.paths.shape, (8, 3))
        np.testing.assert_array_equal(np.diag(geometry.distances), 0.0)
        np.testing.assert_allclose(geometry.distances, geometry.distances.T)
        np.testing.assert_array_equal(geometry.paths[0], [1, 3, 7])
        np.testing.assert_array_equal(geometry.paths[-1], [2, 6, 14])

    def test_geometry_encodes_binary_tree_relationships(self):
        geometry = self.geometry
        np.testing.assert_array_equal(np.flatnonzero(geometry.descendants[1]), [3, 4, 7, 8, 9, 10])
        np.testing.assert_array_equal(np.flatnonzero(geometry.descendants[3]), [7, 8])
        np.testing.assert_array_equal(geometry.side[geometry.paths[:4]], np.ones((4, 3)))
        np.testing.assert_array_equal(geometry.side[geometry.paths[4:]], np.zeros((4, 3)))
        self.assertFalse(np.any(geometry.descendants[0]))

    def test_bhv_geometry_matches_extraction_layout_and_preserves_paths(self):
        geometry = make_geometry(2.0, layout="bhv")
        a = 1.0 + np.sqrt(3.0) / 2.0
        leaves = np.array(
            [
                [-a, 1.5],
                [-a - 1.0, 0.5],
                [-a - 1.0, -0.5],
                [-a, -1.5],
                [a, 1.5],
                [a + 1.0, 0.5],
                [a + 1.0, -0.5],
                [a, -1.5],
            ]
        )
        np.testing.assert_allclose(geometry.coordinates[7:], 2.0 * leaves)
        self.assertEqual(geometry.distances[8, 9], 2.0)
        np.testing.assert_array_equal(geometry.paths, self.geometry.paths)
        np.testing.assert_array_equal(
            make_geometry(1.0).coordinates, make_geometry(1.0, layout="bhv").coordinates
        )

    def test_screen_geometry_has_equal_edges_and_actual_leaf_alignment(self):
        geometry = make_geometry(5.0)
        parents = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
        np.testing.assert_allclose(geometry.distances[parents, np.arange(1, 15)], 5.0)
        self.assertEqual(geometry.coordinates[7, 0], geometry.coordinates[10, 0])
        self.assertEqual(geometry.distances[7, 10], 15.0)
        self.assertEqual(geometry.distances[8, 9], 5.0)
        for parent, vertical, horizontal in ((3, 7, 8), (4, 10, 9), (5, 11, 12), (6, 14, 13)):
            first = geometry.coordinates[vertical] - geometry.coordinates[parent]
            second = geometry.coordinates[horizontal] - geometry.coordinates[parent]
            self.assertEqual(float(first @ second), 0.0)

    def test_incorrect_historical_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "tilted fits require refitting"):
            make_geometry(1.0, layout="tilted")

    def test_trial_batch_keeps_external_node_ids_and_minus_one_padding(self):
        trials = [
            {
                "trial_id": 1,
                "node_values": np.arange(14) % 6 + 1,
                "fixation_seq": [1, 3, 7, 8],
                "chosen_path": (1, 3, 7),
                "optimal_path": (1, 3, 7),
            },
            {
                "trial_id": 2,
                "node_values": np.arange(14) % 6 + 1,
                "fixation_seq": [2, 5, 12],
                "chosen_path": (2, 6, 14),
                "optimal_path": (2, 6, 14),
            },
        ]
        batch = prepare_trials(trials, self.geometry)
        np.testing.assert_array_equal(batch.fixations[0], [1, 3, 7, 8])
        np.testing.assert_array_equal(batch.fixations[1], [2, 5, 12, -1])
        self.assertEqual(batch.node_values.shape, (2, 14))
        with self.assertRaises(ValueError):
            validate_batch(replace(batch, fixations=batch.fixations + 0.25), self.geometry)
        with self.assertRaises(ValueError):
            validate_batch(replace(batch, lengths=batch.lengths + 0.25), self.geometry)


if __name__ == "__main__":
    unittest.main()
