from unittest import TestCase

import numpy as np
import pandas as pd

from scripts.figure4.phase_regression import (
    coefficient_curve,
    contrast,
    leaf_gap,
    stars,
)
from scripts.figure4.clustered import interval


class PhaseRegressionTest(TestCase):
    def test_curve_center_and_confidence_limits(self):
        row = pd.Series(interval(-0.35, np.array([0.01, -0.02, 0.01, 0.0])))
        x, heights = coefficient_curve(row)
        self.assertEqual(x[heights.argmax()], row.estimate)
        self.assertAlmostEqual(heights.max(), 1.0)
        self.assertIn(row.low, x)
        self.assertIn(row.high, x)

    def test_downstream_is_left_minus_right_maximum(self):
        values = [1] * 6 + [2, 6, 4, 3, 3, 4, 1, 2]
        self.assertEqual(leaf_gap(values, 4, 3), -2)
        self.assertEqual(leaf_gap(values, 5, 6), 2)
        self.assertEqual(leaf_gap(values, 7, 8), 0)

    def test_coefficient_contrasts_include_cluster_covariance(self):
        b = pd.Series(dict(gap=0.6, change_gap=-0.8))
        v = pd.DataFrame(dict(gap=[0.2, -0.1, -0.1], change_gap=[-0.1, 0.05, 0.05]))
        a = contrast(b, v, "gap", "Choice")
        self.assertAlmostEqual(a["estimate"], -0.2)
        self.assertAlmostEqual(a["se"], np.linalg.norm([0.1, -0.05, -0.05]))
        self.assertAlmostEqual(contrast(b, v, "gap", "Difference")["estimate"], -0.8)
        self.assertEqual([stars(p) for p in [0.0009, 0.002, 0.02, 0.06]], ["***", "**", "*", ""])
