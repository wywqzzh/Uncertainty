"""Free-run denominators, visible-history features, common support and censoring."""

import unittest

import numpy as np
import pandas as pd

from paper.figure4.analyze import (
    MODELS,
    SOURCES_ORDER,
    bootstrap_pvalue,
    correct_residual_tests,
    coverage_curve,
    matched_curve,
    observable_tables,
    quality_summary,
)
from paper.figures2_6.common import NON_DDM


class Figure4Tests(unittest.TestCase):
    def frame(self, sequences):
        return pd.DataFrame(
            [
                dict(
                    trial_uid=i,
                    session_id=str(i % 2),
                    fixation_seq=seq,
                    node_values=np.arange(14) % 6 + 1,
                    chosen_path=[1, 3, 7],
                )
                for i, seq in enumerate(sequences)
            ]
        )

    def test_coverage_uses_own_at_risk_trials_and_includes_terminal_visit(self):
        frame = self.frame([[], [1], [1, 3, 1]])
        states, _ = observable_tables(frame, "real")
        result = coverage_curve(states, draws=20)
        self.assertEqual([r["n"] for r in result], [2, 1, 1])
        self.assertEqual([r["mean"] for r in result], [1.0, 2.0, 2.0])
        self.assertEqual([r["x"] for r in result], [1, 2, 3])

    def test_features_use_only_visits_so_far_and_direct_children(self):
        states, _ = observable_tables(self.frame([[1, 7, 3, 7, 2]]), "real")
        # A jump from root directly to a leaf is not a direct-child transition.
        self.assertEqual(states.loc[states.step.eq(1), "down"].iloc[0], 0)
        self.assertEqual(states.loc[states.step.eq(3), "down"].iloc[0], 1)
        np.testing.assert_array_equal(states.complete_paths, [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(states.last_new, [0, 1, 1, 1, 0, 1])
        np.testing.assert_array_equal(states.side_coverage, [0, 1, 2, 3, 3, 1])
        other = self.frame([[1, 7, 3, 14]])
        revised, _ = observable_tables(other, "real")
        np.testing.assert_array_equal(
            states.best_complete_reward.iloc[:4], revised.best_complete_reward.iloc[:4]
        )

    def test_cap_is_censoring_only_when_saved_truncation_is_true(self):
        states, trials = observable_tables(
            self.frame([[1, 3], [2, 5]]), "forgetting", 1234, np.array([True, False])
        )
        self.assertEqual(trials.truncated.tolist(), [True, False])
        self.assertEqual(states.loc[states.censored_terminal, "trial_uid"].tolist(), [0])
        np.testing.assert_allclose(trials.weight, 1 / 3)

    def test_quality_averages_seed_repeats_within_task_and_counts_ties(self):
        frame = self.frame([[], [1]])
        frame["node_values"] = [np.ones(14, dtype=int), np.ones(14, dtype=int)]
        _, real = observable_tables(frame, "real")
        np.testing.assert_array_equal(real.top1, [1, 1])
        np.testing.assert_array_equal(real.top2, [1, 1])
        repeats = pd.concat([real.assign(source="forgetting", seed=s) for s in range(3)])
        repeats.loc[(repeats.trial_uid == 1) & (repeats.seed > 0), "top1"] = 0
        results = quality_summary(pd.concat([real, repeats]), draws=20)
        model = next(r for r in results if r["source"] == "forgetting" and r["metric"] == "top1")
        self.assertAlmostEqual(model["mean"], 2 / 3)
        self.assertEqual(model["n"], 2)

    def test_non_ddm_has_one_saved_repeat_and_full_task_weight(self):
        states, trials = observable_tables(self.frame([[1, 3], [2, 5]]), NON_DDM, seed=1234)
        np.testing.assert_array_equal(trials.weight, 1.0)
        np.testing.assert_array_equal(states.weight, 1.0)
        result = quality_summary(trials, draws=20)
        self.assertTrue(all(row["n"] == 2 for row in result))

    def matched_rows(self):
        rows = []
        for source in SOURCES_ORDER:
            for level in (1, 2):
                sizes = [9, 1] if source == "real" else [1, 9]
                for stratum, n in enumerate(sizes):
                    for i in range(n):
                        rows.append(
                            dict(
                                source=source,
                                level=level,
                                stratum=stratum,
                                y=float(stratum),
                                weight=1.0,
                                trial_uid=len(rows),
                                session_id=str(i % 2),
                            )
                        )
        return pd.DataFrame(rows)

    def test_matching_uses_real_target_weights_for_all_sources_and_levels(self):
        results, support = matched_curve(self.matched_rows(), "y", "level", [1, 2], ["stratum"], draws=20)
        np.testing.assert_allclose([r["mean"] for r in results], 0.1)
        np.testing.assert_allclose([r["real_coverage"] for r in results], 1)
        np.testing.assert_allclose([r["target_weight"] for r in support], [0.9, 0.1])

    def test_missing_model_stratum_removed_for_every_source_and_reward(self):
        rows = self.matched_rows()
        rows = rows.loc[~(rows.source.eq("forgetting") & rows.stratum.eq(1) & rows.level.eq(2))]
        results, support = matched_curve(rows, "y", "level", [1, 2], ["stratum"], draws=20)
        np.testing.assert_allclose([r["mean"] for r in results], 0)
        np.testing.assert_allclose([r["real_coverage"] for r in results], 0.9)
        self.assertEqual(len(support), 1)
        # No common support is missing, not a fabricated zero-probability curve.
        rows = rows.loc[~rows.source.eq("forgetting")]
        results, support = matched_curve(rows, "y", "level", [1, 2], ["stratum"], draws=20)
        self.assertTrue(all(np.isnan(r["mean"]) for r in results))
        self.assertEqual(support, [])

    def test_paired_residual_interval_cancels_shared_task_variation(self):
        rows = []
        for trial in range(12):
            for source in SOURCES_ORDER:
                for level in (1, 2):
                    rows.append(
                        dict(
                            trial_uid=trial,
                            session_id=str(trial % 3),
                            source=source,
                            level=level,
                            stratum=0,
                            weight=1.0,
                            y=0.2 + 0.03 * trial + (0.1 if source == "real" else 0),
                        )
                    )
        rows = pd.DataFrame(rows)
        absolute, _ = matched_curve(rows, "y", "level", [1, 2], ["stratum"], draws=200)
        differences, _ = matched_curve(rows, "y", "level", [1, 2], ["stratum"], draws=200, differences=True)
        self.assertTrue(all(r["upper"] > r["lower"] for r in absolute))
        np.testing.assert_allclose([r["mean"] for r in differences], 0.1)
        np.testing.assert_allclose([r["lower"] for r in differences], 0.1)
        np.testing.assert_allclose([r["upper"] for r in differences], 0.1)
        self.assertEqual(len(differences), len(MODELS) * 2)
        self.assertTrue(all(r["n"] == 12 for r in differences))
        for row in differences:
            self.assertAlmostEqual(row["mean"], row["real_mean"] - row["model_mean"])

    def test_paired_residual_with_no_support_is_missing_not_zero(self):
        rows = self.matched_rows().loc[lambda r: ~r.source.eq("forgetting")]
        differences, support = matched_curve(
            rows, "y", "level", [1, 2], ["stratum"], draws=20, differences=True
        )
        self.assertEqual(len(differences), len(MODELS) * 2)
        self.assertTrue(all(np.isnan(r["mean"]) for r in differences))
        self.assertEqual(support, [])

    def test_bootstrap_pvalue_is_two_sided_and_never_zero(self):
        samples = np.array([-0.1, 0.2, 0.3, 0.4, 0.5, np.nan])
        self.assertAlmostEqual(bootstrap_pvalue(samples), 2 * (1 + 1) / (5 + 1))
        self.assertEqual(bootstrap_pvalue(samples), bootstrap_pvalue(-samples))
        self.assertEqual(bootstrap_pvalue(np.zeros(20)), 1.0)
        self.assertAlmostEqual(bootstrap_pvalue(np.ones(100000)), 2 / 100001)
        self.assertTrue(np.isnan(bootstrap_pvalue(np.array([np.nan]))))

    def test_holm_family_includes_only_displayed_finite_cells(self):
        rows = pd.DataFrame(dict(n=[50, 40, 60, 19, 30], p_value=[0.0001, 0.012, 0.04, 0.000001, np.nan]))
        tests = correct_residual_tests(rows)
        np.testing.assert_allclose(tests.p_holm.iloc[:3], [0.0003, 0.024, 0.04])
        self.assertTrue(tests.p_holm.iloc[3:].isna().all())
        self.assertEqual(tests.significant.tolist(), [True, True, True, False, False])
        self.assertTrue(tests.family_size.eq(3).all())

    def test_extra_pvalue_draws_leave_original_interval_unchanged(self):
        rows = self.matched_rows()
        rows['y'] = 0.05 * (rows.trial_uid % 5) + 0.1 * rows.source.eq('real')
        before, _ = matched_curve(rows, 'y', 'level', [1, 2], ['stratum'], draws=50, differences=True)
        after, _ = matched_curve(
            rows, 'y', 'level', [1, 2], ['stratum'], draws=50, differences=True, test_draws=1000
        )
        for left, right in zip(before, after):
            for column in ('mean', 'lower', 'upper', 'n', 'bootstrap_valid'):
                self.assertEqual(left[column], right[column])
            self.assertGreater(right['p_bootstrap_valid'], right['bootstrap_valid'])
            self.assertLessEqual(right['p_bootstrap_valid'], 1000)
            self.assertTrue(0 < right['p_value'] <= 1)


if __name__ == "__main__":
    unittest.main()
