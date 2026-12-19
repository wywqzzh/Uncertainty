import unittest

import numpy as np
import pandas as pd

from scripts.analysis.figure4.step4_model_sensitivity import contrasts
from scripts.analysis.figure4.supp.search_sensitivity import sibling_sensitivity
from scripts.plot.figure4.c_model_sensitivity import WEIGHT_CMAP, WEIGHT_NORM, level_matrix


class SiblingWeightsTest(unittest.TestCase):
    def test_target_rows_and_source_columns(self):
        part = pd.DataFrame(
            [(1, 3, -1), (2, 2, 2), (3, 3, 3), (1, 1, 1), (1, 2, 0), (2, 3, 4)],
            columns=["target", "source", "weight"],
        )
        np.testing.assert_allclose(
            level_matrix(part), [[3, np.nan, np.nan], [4, 2, np.nan], [-1, 0, 1]]
        )
        with self.assertRaises(ValueError):
            level_matrix(part.iloc[:-1])

    def test_symmetric_blue_white_red_scale(self):
        np.testing.assert_allclose(WEIGHT_NORM([-8, 0, 8]), [0, 0.5, 1])
        negative, zero, positive = WEIGHT_CMAP(WEIGHT_NORM([-1, 0, 1]))
        self.assertGreater(negative[2], negative[0])
        np.testing.assert_allclose(zero[:3], 1)
        self.assertGreater(positive[0], positive[2])

    def test_level_structure_and_orientation(self):
        weight = np.zeros((14, 43))
        # Input 7 is in the subtree of candidate 3, whose sibling is 4.
        weight[2, 6], weight[3, 6] = 1.5, -0.5
        weight[2, 20], weight[3, 20] = -2, 1
        weight[:, 28:] = np.arange(14)[:, None]
        rows = contrasts(weight)
        self.assertEqual(len(rows), 2 * (2 + 4 + 8 + 4 + 8 + 8))
        self.assertFalse(rows.duplicated(["block", "node", "feature_node"]).any())
        branch = rows[(rows.node == 3) & (rows.source == 3)]
        self.assertEqual(set(branch.feature_node), {7, 8})
        self.assertEqual(set(branch.sibling), {4})
        self.assertAlmostEqual(branch[branch.block == "value"].relative_weight.mean(), 1)
        self.assertAlmostEqual(branch[branch.block == "entropy"].relative_weight.mean(), -1.5)

    def test_self_and_softmax_invariance(self):
        rng = np.random.default_rng(14)
        w = rng.normal(size=(14, 43))
        rows = contrasts(w)
        shifted = contrasts(w + rng.normal(size=(1, 43)))
        np.testing.assert_allclose(rows.relative_weight, shifted.relative_weight, atol=1e-14)
        for block in ("value", "entropy"):
            ref = sibling_sensitivity(w, entropy=block == "entropy")
            own = rows[(rows.block == block) & (rows.target == rows.source)]
            np.testing.assert_allclose(own.relative_weight, ref.sensitivity)
