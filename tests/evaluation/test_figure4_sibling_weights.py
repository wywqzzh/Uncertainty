import unittest

import numpy as np

from paper.figure4.sibling_weights import contrasts
from paper.figure4.search import sibling_sensitivity


class SiblingWeightsTest(unittest.TestCase):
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
