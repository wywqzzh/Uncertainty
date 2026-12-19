import unittest
from types import SimpleNamespace

import numpy as np

from scripts.analysis.shared.stop_auc import auc_rows, pair_counts
from uncertainty.evaluation.metrics import score_stop as metrics
from uncertainty.evaluation.metrics import stop_auc_pairs


class PaperStopAUCTest(unittest.TestCase):
    def test_no_pairs_when_all_trials_stop_immediately(self):
        groups = np.arange(3)
        scores = np.zeros(3)
        lengths = np.zeros(3, dtype=int)
        logp = np.full((3, 1, 2), -np.log(2))
        result = metrics(logp, lengths)
        self.assertTrue(np.isnan(result["auc"]))
        self.assertTrue(np.isnan(result["same_step_auc"]))
        np.testing.assert_array_equal(pair_counts(logp, lengths, groups), 0)
        np.testing.assert_array_equal(stop_auc_pairs(scores, lengths == 0, groups, 3), 0)

    def test_constant_and_time_only_scores(self):
        lengths = np.array([0, 1, 2, 3])
        ids = np.arange(4)
        val = dict(trials=SimpleNamespace(trial_ids=ids, lengths=lengths), sessions=np.ones(4))
        for slope in (0, 0.1):
            p = np.broadcast_to(0.1 + slope * ids, (4, 4))
            logp = np.log(np.stack([1 - p, p], axis=2))
            cache = dict(trial_ids=ids, lengths=lengths, stop_log_probabilities=logp)
            pooled, integrated = auc_rows(val, cache, repeats=200)
            self.assertEqual(pooled["unit"], "trial")
            self.assertEqual(pooled["pairs"], 24)
            self.assertEqual(integrated["pairs"], 6)
            self.assertEqual(integrated["rate"], 0.5)
            self.assertEqual(integrated["low"], 0.5)
            self.assertEqual(integrated["high"], 0.5)
            if slope:
                self.assertGreater(pooled["rate"], 0.5)
            else:
                self.assertEqual(pooled["rate"], 0.5)

    def test_session_weights_match_explicit_resampling(self):
        lengths = np.array([0, 1, 1, 3, 4])
        groups = np.array([0, 0, 1, 2, 2])
        p = np.arange(25).reshape(5, 5) % 7 / 10 + 0.1
        logp = np.log(np.stack([1 - p, p], axis=2))
        counts = pair_counts(logp, lengths, groups)
        w = np.array([2, 0, 1])
        idx = np.repeat(np.arange(len(lengths)), w[groups])
        expected = metrics(logp[idx], lengths[idx])
        wins, totals = (w @ counts @ w).T
        np.testing.assert_allclose(wins / totals, [expected["auc"], expected["same_step_auc"]])
