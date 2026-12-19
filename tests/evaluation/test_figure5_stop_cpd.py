"""Grouped validation CPD checks for the Figure 5 supplement."""

import unittest

import numpy as np
import pandas as pd

from scripts.analysis.figure5.supp.stop_cpd import LABELS, deviance_reduction, reduced


class TestStopCPD(unittest.TestCase):
    def test_group_deletion_preserves_an_intercept_and_other_terms(self):
        x = pd.DataFrame(
            {
                "time_1_1": [1, 0],
                "time_1_2": [0, 1],
                "node_2": [0, 1],
                "node_3": [1, 0],
                "complete_1": [0, 1],
                "complete_2": [1, 0],
                "root_revisit": [1, 0],
                "revisit": [1, 1],
                "best": [2, 3],
                "best_path": [1, 0],
            }
        )
        self.assertEqual(len(LABELS), 15)
        for key in ("time", "node", "complete"):
            out = reduced(x, key)
            self.assertFalse(out.columns.str.startswith(key + "_").any())
            self.assertIn("root_revisit", out)
            if key == "time":
                self.assertTrue(out.intercept.eq(1).all())
            else:
                self.assertEqual(out.shape[1], len(x.columns) - 2)
        self.assertIn("best_path", reduced(x, "best"))
        self.assertIn("root_revisit", reduced(x, "revisit"))

    def test_loss_ratio_preserves_negative_gains_and_cancels_common_scaling(self):
        full, without = np.array([9.0, 12.0]), np.array([10.0, 10.0])
        np.testing.assert_allclose(deviance_reduction(full, without), [10.0, -20.0])
        np.testing.assert_allclose(deviance_reduction(full.sum(), without.sum()), -5.0)
        np.testing.assert_allclose(deviance_reduction(full.mean(), without.mean()), -5.0)
