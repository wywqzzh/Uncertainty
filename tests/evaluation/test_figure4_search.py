"""Synthetic checks for one-step and downstream reward guidance."""

from unittest import TestCase

import numpy as np

from scripts.analysis.figure4.supp.search_sensitivity import (
    forks,
    matched,
    resampling,
    sibling_sensitivity,
    standardize,
    unadjusted,
)


class InformedSearchTests(TestCase):
    # At 2, node 5 wins immediately (4>3) and node 6 wins downstream (6>2).
    values = np.array([[1, 1, 3, 1, 4, 3, 2, 5, 1, 1, 2, 1, 5, 6]])

    def test_sensitivity_matches_sibling_log_odds_change(self):
        rng = np.random.default_rng(15)
        weights = rng.normal(size=(14, 43))
        x = rng.normal(size=43)
        values = sibling_sensitivity(weights)
        self.assertEqual(values.level.tolist(), [1] * 2 + [2] * 4 + [3] * 8)
        self.assertEqual(values.sibling.tolist(), [2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13])
        for row in values.itertuples():
            j, sibling = row.node - 1, row.sibling - 1
            after = x.copy()
            after[j] += 0.4  # One reward unit in the normalized readout.
            before_p, after_p = np.exp(weights @ x), np.exp(weights @ after)
            change = np.log(after_p[j] / after_p[sibling]) - np.log(before_p[j] / before_p[sibling])
            self.assertAlmostEqual(change, 0.4 * row.sensitivity)

    def test_sensitivity_keeps_negative_effects(self):
        weights = np.zeros((14, 43))
        weights[6, 6], weights[7, 6] = 0.5, 1.5
        weights[7, 7], weights[6, 7] = 5.0, 2.0
        values = sibling_sensitivity(weights)
        np.testing.assert_allclose(values.sensitivity[6:8], [-1, 3])
        self.assertAlmostEqual(values.loc[values.level == 3, "sensitivity"].mean(), 0.25)

    def test_first_entry_repeats_and_previous_descendant(self):
        fx = np.array([[[2, 2, 6, 14, 6, 13]], [[11, 2, 6, 13, -1, -1]]])
        rows = forks(fx, np.array([[6], [4]]), self.values)
        # Looking at 11 does not disqualify 2 → 6 when neither 5 nor 6 has been seen.
        pooled = rows["one_step"]
        self.assertEqual(pooled.parent.tolist(), [2, 6, 2, 6])
        self.assertEqual(pooled.hit.tolist(), [0, 1, 0, 0])
        self.assertEqual(pooled.step.tolist(), [2, 3, 2, 3])
        self.assertEqual(rows["local"].hit.tolist(), [1, 0])
        self.assertEqual(rows["local"].step.tolist(), [3, 3])
        # The second trajectory had already visited a leaf below 5.
        self.assertEqual(rows["downstream"].step.tolist(), [2])
        self.assertEqual(rows["downstream"].target_a.tolist(), [2])
        self.assertEqual(rows["downstream"].target_b.tolist(), [6])
        self.assertEqual(rows["downstream"].hit.tolist(), [1])
        self.assertEqual(rows["intermediate"].hit.tolist(), [0])

    def test_one_step_excludes_either_seen_sibling_and_counts_events(self):
        fx = np.array([[[5, 2, 6], [6, 2, 6], [2, 5, 11], [2, 6, -1]]])
        frame = forks(fx, np.array([[3, 3, 3, 2]]), self.values.repeat(4, 0))["one_step"]
        self.assertEqual(frame.trial.tolist(), [2, 2, 3])
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        rates = unadjusted(frame, np.array([0, 0, 0, 1]), weights)
        self.assertEqual((rates["hits"], rates["events"]), (2, 3))
        self.assertAlmostEqual(rates["estimate"], 2 / 3)
        self.assertAlmostEqual(rates["low"], 0.025)
        self.assertAlmostEqual(rates["high"], 0.975)

    def test_ties_skips_and_no_gaze(self):
        fx = np.array([[[4, 10]], [[1, 7]], [[-1, -1]], [[2, -1]]])
        for output in forks(fx, np.array([[2], [2], [0], [1]]), self.values).values():
            self.assertTrue(output.empty)

    def test_position_balance_and_unequal_stratum_sizes(self):
        # One model always looks at the same location, including a 9:1 imbalance.
        raw = np.array([[[[[9.0, 0.0]], [[1.0, 1.0]]], [[[2.0, 2.0]], [[2.0, 2.0]]]]])
        np.testing.assert_allclose(standardize(raw), [[(0.9 * 0.5 + 1) / 1.9]])
        # A stratum with one orientation absent has no weight.
        raw[0, 1, 1] = 0
        np.testing.assert_allclose(standardize(raw), [[0.5]])

    def test_matching_uses_only_observed_pairs_and_both_orientations(self):
        n = 24
        fx = np.tile([[[3, 7]]], (1, n, 1))
        vals = self.values.repeat(n, 0)
        vals[:5, 6:8] = [5, 2]
        vals[-1, 6:8] = [6, 1]
        frame = forks(fx, np.full((1, n), 2), vals)["local"]
        draws = frame.copy()
        draws["hit"] = 0.6
        counts, strata, rates = matched(
            {"monkey": frame, "belief_search": draws}, np.arange(n), np.ones((1, n))
        )
        self.assertEqual(strata, 1)
        np.testing.assert_equal(counts, [23, 23])
        np.testing.assert_allclose(rates, [[0.5, 0.6]])

    def test_same_parent_controls_are_reciprocal(self):
        fx = np.tile([[[2, 5]]], (1, 3, 1))
        v = self.values.repeat(3, 0)
        v[1, [4, 5]] = v[1, [5, 4]]
        v[2, 10:14] = [5, 6, 2, 1]
        e = forks(fx, np.full((1, 3), 2), v)
        self.assertEqual(e["one_step"].stratum.nunique(), 1)
        i, d = e["intermediate"], e["downstream"]
        self.assertEqual(i.stratum[0], i.stratum[1])
        self.assertNotEqual(i.stratum[0], i.stratum[2])
        self.assertEqual(d.stratum[0], d.stratum[2])
        self.assertNotEqual(d.stratum[0], d.stratum[1])

    def test_too_little_overlap_does_not_give_extreme_probabilities(self):
        f = np.tile([[[3, 7]]], (1, 4, 1))
        vals = self.values.repeat(4, 0)
        vals[0, 6:8] = [5, 2]
        events = forks(f, np.full((1, 4), 2), vals)["local"]
        n, _, p = matched(
            {"monkey": events, "belief_search": events}, np.arange(4), np.ones((5, 4))
        )
        self.assertEqual(n[0], 4)
        self.assertTrue(np.isnan(p).all())

    def test_session_resampling_aligned_across_contrasts(self):
        parts = {
            "1": {"sessions": ["day1", "day2", "day1"]},
            "0.0625": {"sessions": ["day2", "day1"]},
        }
        a, b = resampling(parts, 1234, 10)
        np.testing.assert_array_equal(a[3][:, a[2][[1, 2]]], b[3][:, b[2]])
        np.testing.assert_array_equal(a[3][:, a[2][0]], a[3][:, a[2][2]])
