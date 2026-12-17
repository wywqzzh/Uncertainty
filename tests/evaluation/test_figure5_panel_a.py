"""Check empirical STOP counts on short observed and simulated sequences."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from paper.figure5.panel_a import count_belief_stops, count_stops, rates


class TestStopByReward(unittest.TestCase):
    def test_belief_uses_all_paths_and_only_the_current_step(self):
        # At the first fixation an unvisited path has mean 15. At the next
        # fixation it drops below the other path, whose mean stays at 9.
        def states(truth, previous, active, u, condition):
            self.assertTrue((previous[:, 0] == 0).all())
            self.assertTrue((previous[~active] == 0).all())
            self.assertEqual(condition, 2)
            levels = torch.full((*previous.shape, 1, 14), 2)
            levels[:, 1, 0, [1, 4, 10]] = 4
            levels[:, 2:, 0, [1, 4, 10]] = 0
            return torch.nn.functional.one_hot(levels, 6).double(), None

        model = SimpleNamespace(
            method="expected",
            states=states,
            path=SimpleNamespace(path_nodes=torch.tensor([[0, 2, 6], [1, 4, 10]])),
            belief=SimpleNamespace(value_levels=torch.arange(1, 7)),
        )
        gaze = np.array([[[1, 3], [1, -1]], [[-1, -1], [3, 7]]])
        lengths = np.array([[2, 1], [0, 2]])
        values = np.ones((2, 14))
        for batch in [1, 3]:
            counts = count_belief_stops(gaze, lengths, values, model, 2, batch_size=batch)
            np.testing.assert_array_equal(counts[:, 0], [[1, 1], [1, 1]])
            np.testing.assert_array_equal(counts[:, -1], [[0, 1], [1, 2]])
            self.assertEqual(counts[:, 1:-1].sum(), 0)
        steps = count_belief_stops(gaze, lengths, values, model, 2, by_step=True)
        np.testing.assert_array_equal(steps.sum(axis=1), counts)
        np.testing.assert_array_equal(steps[:, 0, -1], [[0, 1], [1, 2]])
        np.testing.assert_array_equal(steps[:, 1, 0], [[1, 1], [1, 1]])

    def test_current_prefix_and_best_completed_path(self):
        paths = np.array([[1, 3, 7], [1, 3, 8], [2, 5, 11]])
        values = np.ones((2, 14))
        values[0, [0, 2, 6, 7]] = [2, 3, 1, 6]
        # The first path is complete at step 3. It remains best through a revisit.
        # Completing a lower-valued path later does not lower the maximum.
        gaze = np.array([[[7, 1, 3, 3, 8, 2, 5, 11], [3, 7, 7, -1, -1, -1, -1, -1]]])
        counts = count_stops(gaze, np.array([[8, 3]]), values, paths)
        np.testing.assert_array_equal(counts[0, :, 1], [2, 0, 0, 4, 0])
        np.testing.assert_array_equal(counts[0, :, 0], [0, 0, 0, 1, 0])
        self.assertEqual(counts[1].sum(), 0)

    def test_simulations_stop_independently_and_ignore_padding(self):
        gaze = np.array([[[1, 3, 7, -1]], [[7, 3, 1, 1]], [[-1, -1, -1, -1]]])
        lengths = np.array([[3], [4], [0]])
        counts = count_stops(gaze, lengths, np.full((1, 14), 5), np.array([[1, 3, 7]]))
        np.testing.assert_array_equal(counts[0, -1], [2, 3])
        steps = count_stops(gaze, lengths, np.full((1, 14), 5), np.array([[1, 3, 7]]), by_step=True)
        np.testing.assert_array_equal(steps[0, :, -1], [[0, 0], [0, 0], [1, 2], [1, 1]])
        self.assertAlmostEqual(rates(counts)[0, -1], 2 / 3)
        self.assertTrue(np.isnan(rates(counts)[0, 0]))
