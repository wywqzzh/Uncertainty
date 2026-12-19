"""Check the two highest-ranked alternatives at discovery."""

import unittest

import numpy as np

from scripts.figure5.competitive_path import top_two


class TestCompetitivePath(unittest.TestCase):
    def test_top_two_exclude_reference_even_when_it_has_highest_score(self):
        pi = np.array([1, 0, 0.9, 0.8, 0, 0, 0, 0])
        np.testing.assert_array_equal(top_two(pi, 0), [2, 3])

    def test_cutoff_tie_cannot_create_three_competitors(self):
        pi = np.array([np.nan, 0.7, 0.9, 0.7, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            top_two(pi, 0)
