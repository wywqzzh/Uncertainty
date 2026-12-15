"""Risk-set averages must discard each path after its own first passage."""

import unittest

import numpy as np

from analysis.evidence.evidence import aligned_terms, bridge_distance, summarize
from paper.figure5.active_evidence import active_terms


class ActiveEvidenceTests(unittest.TestCase):
    def paths(self):
        distance = np.full((2, 2, 3, 8), 2.0)
        distance[0, :, 1, 0] = 0.0
        distance[1, :, 2, 0] = 0.0
        return dict(
            distance=distance,
            lengths=np.array([0, 1]),
            choices=np.array([0, 0]),
            duration=np.array([[0.25, 0.75], [0.25, 0.75]]),
            truncated=np.array([False, False]),
        )

    def test_tasks_exit_and_empty_tail_is_nan_not_a_boundary_plateau(self):
        numerator, weights = active_terms(self.paths(), 2.0, np.array([0.0, 1.0, 2.0]))
        np.testing.assert_array_equal(weights, [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        np.testing.assert_array_equal(numerator[0, 1:], 0.0)
        rows = summarize(numerator, weights, np.array([0.0, 1.0, 2.0]), "active", "Inferred")
        chosen = rows.loc[rows.signal.eq("Chosen")]
        np.testing.assert_array_equal(chosen.tasks, [2, 1, 0])
        np.testing.assert_array_equal(chosen.expected_tasks, [2.0, 1.0, 0.0])
        self.assertTrue(np.isnan(chosen.iloc[-1]["mean"]))

    def test_posterior_draws_exit_before_the_trial_average_is_formed(self):
        paths = {key: value[:1] for key, value in self.paths().items()}
        numerator, weight = active_terms(paths, 2.0, np.array([0.5]))
        self.assertEqual(weight[0, 0], 0.5)
        expected = 1.0 - bridge_distance(np.array(2.0), np.array(0.0), np.array(0.75), np.array(0.5)) / 2.0
        self.assertAlmostEqual(numerator[0, 0, 0] / weight[0, 0], expected)
        stopped, _ = aligned_terms(paths, 2.0, np.array([0.5]), "stopped")
        self.assertGreater(stopped[0, 0, 0], expected)

    def test_simulation_seeds_remain_one_cluster_per_original_task(self):
        numerator, weight = active_terms(self.paths(), 2.0, np.array([0.0, 0.1]))
        expected = summarize(numerator, weight, np.array([0.0, 0.1]), "active", "Simulated")
        combined = sum(numerator / 3 for _ in range(3))
        counts = sum(weight / 3 for _ in range(3))
        actual = summarize(combined, counts, np.array([0.0, 0.1]), "active", "Simulated")
        np.testing.assert_allclose(
            actual[["mean", "sem", "tasks", "expected_tasks"]],
            expected[["mean", "sem", "tasks", "expected_tasks"]],
        )

    def test_truncated_simulation_is_not_a_fake_terminal_observation(self):
        paths = self.paths()
        paths["truncated"][0] = True
        numerator, weight = active_terms(paths, 2.0, np.array([0.0, 0.1, 2.0]))
        np.testing.assert_array_equal(weight[0], 0.0)
        np.testing.assert_array_equal(numerator[0], 0.0)


if __name__ == "__main__":
    unittest.main()
