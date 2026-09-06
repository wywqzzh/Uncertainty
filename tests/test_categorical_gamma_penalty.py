import unittest

import numpy as np

from scripts.descriptive.categorical.plot_gamma_penalty import penalty_intervals


class GammaPenaltyTests(unittest.TestCase):
    def test_exact_crossing_skips_never_optimal_candidate(self):
        intervals = penalty_intervals(np.array([1., 2., 3.]), np.array([3., 2.8, 1.]))
        self.assertEqual(intervals, [(0., 1., 2), (1., np.inf, 0)])

    def test_equal_losses_choose_smallest_gamma_for_positive_penalty(self):
        self.assertEqual(penalty_intervals(np.array([1., 2.]), np.array([3., 3.])),
                         [(0., np.inf, 0)])

    def test_intervals_match_direct_minimization(self):
        rng = np.random.default_rng(72)
        gammas = np.array([.2, 1, 3, 5, 10, 20, 40, 70, 100])
        for _ in range(20):
            losses = rng.uniform(1, 3, len(gammas))
            intervals = penalty_intervals(gammas, losses)
            self.assertEqual(intervals[0][0], 0.)
            self.assertEqual(intervals[-1][1], np.inf)
            for lower, upper, index in intervals:
                weight = (lower + upper) / 2 if np.isfinite(upper) else lower + 1
                self.assertEqual(np.argmin(losses + weight * gammas), index)
            # Changing from mean NLL to total NLL only rescales lambda.
            scaled = penalty_intervals(gammas, losses * 25072)
            for a, b in zip(intervals, scaled):
                np.testing.assert_allclose(np.array(a[:2]) * 25072, b[:2])
                self.assertEqual(a[2], b[2])


if __name__ == "__main__":
    unittest.main()
