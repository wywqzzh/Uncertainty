"""Numerical checks for the paper's eight-path stopped evidence figures."""

import unittest

import numpy as np

from analysis.evidence.evidence import aligned_terms
from paper.figure5.analyze import path_curves, representative_lengths


class Figure5Tests(unittest.TestCase):
    def paths(self):
        distance = np.full((2, 2, 4, 8), np.nan)
        distance[:, :, 0] = 2.0
        distance[0, :, 1] = 1.5
        distance[0, :, 2] = 1.0
        distance[0, :, 2, 3] = 0.0
        distance[1, :, 1] = 1.0
        distance[1, :, 1, 7] = 0.0
        return dict(
            distance=distance,
            lengths=np.array([1, 0]),
            choices=np.array([3, 7]),
            duration=np.array([[0.25, 0.75], [0.2, 0.8]]),
            truncated=np.zeros(2, dtype=bool),
        )

    def test_eight_paths_match_independently_aggregated_chosen_and_others(self):
        paths = self.paths()
        grid = np.arange(31) / 10
        values = path_curves(paths, 2.0, grid)
        numerator, weight = aligned_terms(paths, 2.0, grid, "stopped")
        chosen = values[np.arange(2), :, paths["choices"]]
        other = (values.sum(-1) - chosen) / 7
        np.testing.assert_allclose(chosen, numerator[..., 0] / weight, atol=1e-13)
        np.testing.assert_allclose(other, numerator[..., 1] / weight, atol=1e-13)
        np.testing.assert_array_equal(chosen[:, -1], 1.0)
        np.testing.assert_allclose(values[:, 0], 0.0, atol=1e-13)
        self.assertTrue(np.isfinite(values).all())

    def test_draws_are_stopped_before_averaging_instead_of_warping_mean_duration(self):
        paths = self.paths()
        result = path_curves(paths, 2.0, np.array([0.5]))[1, 0, 7]
        # One member has stopped while the other remains below B.
        self.assertLess(result, 1.0)
        self.assertGreater(result, 0.5)
        paths["duration"][1] = 0.5
        self.assertEqual(path_curves(paths, 2.0, np.array([0.5]))[1, 0, 7], 1.0)

    def test_censored_simulation_is_not_forced_to_the_boundary(self):
        paths = self.paths()
        paths["truncated"][0] = True
        values = path_curves(paths, 2.0, np.array([0.0, 1.0, 2.0]))
        self.assertTrue(np.isnan(values[0]).all())
        self.assertTrue(np.isfinite(values[1]).all())

    def test_exact_length_groups_depend_only_on_observed_counts(self):
        lengths = np.array([0, 1, 2, 2, 3, 4, 4, 5, 20])
        np.testing.assert_array_equal(representative_lengths(lengths), [2, 3, 4])
        np.testing.assert_array_equal(representative_lengths(lengths[::-1]), [2, 3, 4])
        np.testing.assert_array_equal(representative_lengths(np.ones(10)), [1])


if __name__ == "__main__":
    unittest.main()
