"""Exact strict improvement and one next-fixation vote per trial."""

from itertools import product
import unittest

import numpy as np

from paper.figure5.competitive_path import PATHS, improvement, probabilities, top_two


class TestCompetitivePath(unittest.TestCase):
    def test_improvement_against_joint_enumeration(self):
        b = np.zeros((14, 6))
        b[:, :2] = np.random.default_rng(17).dirichlet([2, 3], size=14)
        pi = probabilities(b, 0)
        self.assertTrue(np.isnan(pi[0]))
        for j, other in enumerate(PATHS[1:], start=1):
            ids = np.union1d(PATHS[0], other)
            exact = 0.0
            for rewards in product(range(2), repeat=len(ids)):
                values = dict(zip(ids, rewards))
                if sum(values[n] for n in other) > sum(values[n] for n in PATHS[0]):
                    exact += np.prod([b[n - 1, values[n]] for n in ids])
            self.assertAlmostEqual(pi[j], exact)

    def test_ties_are_not_improvements(self):
        b = np.full((14, 6), 1 / 6)
        self.assertAlmostEqual(improvement(b, PATHS[0], PATHS[1]), 15 / 36)
        b[6:8] = np.eye(6)[2]
        self.assertEqual(improvement(b, PATHS[0], PATHS[1]), 0)

    def test_top_two_exclude_reference_even_when_it_has_highest_score(self):
        pi = np.array([1, 0, 0.9, 0.8, 0, 0, 0, 0])
        np.testing.assert_array_equal(top_two(pi, 0), [2, 3])

    def test_cutoff_tie_cannot_create_three_competitors(self):
        pi = np.array([np.nan, 0.7, 0.9, 0.7, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            top_two(pi, 0)
