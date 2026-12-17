"""Synthetic checks for progress-standardized mask STOP curves."""

import unittest

import numpy as np

from paper.figure5.panels_ab import CONTRASTS, pooled_counts


class TestMaskPooling(unittest.TestCase):
    def test_weights_by_decision_and_clusters_across_conditions(self):
        parts = []
        for n, contrast in enumerate(CONTRASTS, start=1):
            counts = np.zeros((2, 2, 1, 5, 2), dtype=int)
            counts[:, 0, ..., 0] = 1
            counts[:, 0, ..., 1] = n
            counts[:, 1] = 128 * counts[:, 0]
            parts.append(("Xixi", contrast, "task", ["day1", "day2"], counts, 128, 1234))
        table, _ = pooled_counts(parts, "seen", repeats=100)
        self.assertTrue(table.sessions.eq(2).all())
        self.assertTrue(table.tasks.eq(8).all())
        np.testing.assert_allclose(table[["estimate", "low", "high"]], 8 / 20)

    def test_shared_monkey_weights_and_common_support(self):
        parts = []
        for contrast in CONTRASTS:
            counts = np.zeros((2, 2, 4, 5, 2), dtype=int)
            # At step 1 nobody stops. At step 2 everyone stops. The distribution
            # over steps differs between sources and also between reward bins.
            counts[:, 0, 0, :, 1] = [2, 5, 5, 4, 4]
            counts[:, 0, 1, :, :] = 2
            counts[:, 1, 0, :, 1] = 128
            counts[:, 1, 1, :, :] = 512
            # Exclude step 3 for missing simulations and 4 for missing observations.
            counts[:, :, 2:, :, :] = 8
            counts[:, 1, 2, 4] = 0
            counts[:, 0, 3, 2] = 0
            parts.append(("Xixi", contrast, "task", ["day1", "day2"], counts, 128, 1234))
        table, cells = pooled_counts(parts, "best", repeats=100)
        np.testing.assert_allclose(table[["estimate", "low", "high"]], 1 / 3)
        self.assertGreater(table.raw_estimate.nunique(), 1)
        self.assertTrue(table.strata.eq(8).all())
        self.assertTrue(cells.included.eq(cells.step.le(2)).all())
        np.testing.assert_allclose(cells.groupby(["source", "bin"]).weight.sum(), 1)
        np.testing.assert_allclose(cells[cells.step.eq(1)].weight, 2 / 3 / 4)
        np.testing.assert_allclose(cells[cells.step.gt(2)].weight, 0)

    def test_no_mask_cannot_replace_any_mask_condition(self):
        parts = [("Xixi", c) for c in ("reference", *CONTRASTS[1:])]
        with self.assertRaises(ValueError):
            pooled_counts(parts, "best")
