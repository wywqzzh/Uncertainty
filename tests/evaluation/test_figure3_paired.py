"""Cross-check Figure 3 inference against explicit prediction swaps."""

import unittest
from itertools import product

import numpy as np

from scripts.analysis.figure3.step1_prediction_comparison import auc_blocks, holm, swap_pvalues
from uncertainty.evaluation.metrics import score_stop as metrics


class PairedFigureTest(unittest.TestCase):
    def test_swapping_whole_sessions_matches_recomputing_both_aucs(self):
        lengths = np.array([0, 1, 2, 2, 3, 4])
        groups = np.array([0, 0, 1, 2, 3, 3])
        p = np.random.default_rng(8).integers(1, 6, (2, 6, 5)) / 6
        a, b = np.log(np.stack([1 - p, p], axis=-1))
        _, totals, effects = auc_blocks(a, b, lengths, groups)
        deltas = []
        for signs in product([1, -1], repeat=4):
            keep = np.array(signs)[groups, None, None] == 1
            left = metrics(np.where(keep, a, b), lengths)
            right = metrics(np.where(keep, b, a), lengths)
            delta = [left[key] - right[key] for key in ("auc", "same_step_auc")]
            np.testing.assert_allclose(
                signs @ effects / (4 * totals.sum((1, 2))), delta, atol=1e-14
            )
            deltas.append(delta)
        extreme = (np.abs(deltas) >= np.abs(deltas[0]) - 1e-14).mean(0)
        np.testing.assert_allclose(swap_pvalues(effects)[0], extreme)

    def test_ties_and_holm(self):
        p, count, method = swap_pvalues(np.array([[1, 0], [1, 0], [1, 0]]))
        self.assertEqual((count, method), (8, "exact"))
        np.testing.assert_allclose(p, [0.25, 1])
        np.testing.assert_allclose(holm(np.array([0.05, 0.01, 0.9, 0.011])), [0.1, 0.04, 0.9, 0.04])
