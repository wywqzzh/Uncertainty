"""Checks for the substantive Fig. 1 denominators and resampling unit."""

import unittest

import numpy as np
import pandas as pd

from paper.figure1.analyze import bootstrap_conditions, psychometric_table, trial_metrics


class FigureOneStatisticsTest(unittest.TestCase):
    def test_tied_paths_and_zero_visits(self):
        rows = pd.DataFrame(
            {
                "trial_uid": [1, 2],
                "session_id": ["a", "a"],
                "node_values": [(1,) * 14, (1,) * 6 + (6,) + (1,) * 7],
                "chosen_path": [(2, 6, 14), (1, 3, 8)],
                "fixation_seq": [(), (1, 3)],
            }
        )
        result = trial_metrics(rows)
        self.assertEqual(result.optimal.tolist(), [1, 0])
        self.assertEqual(result.top2.tolist(), [1, 1])
        self.assertEqual(result.optimal_path_count.tolist(), [8, 1])
        self.assertEqual(result.regret.tolist(), [0, 5])
        self.assertEqual(result.length.tolist(), [0, 2])
        self.assertEqual(result.reward_gap.tolist(), [0, 5])

    def test_session_weighting_and_paired_resampling(self):
        rows = pd.DataFrame(
            {
                "session_id": ["a", "b", "b", "b"] * 2,
                "condition": ["c1"] * 4 + ["c0.25"] * 4,
                "optimal": [0, 1, 1, 1] * 2,
                "top2": [1, 1, 1, 1] * 2,
                "length": [1, 3, 3, 3] * 2,
            }
        )
        result, boot = bootstrap_conditions(rows, 200, np.random.default_rng(1))
        self.assertTrue((result.loc[result.metric.eq("optimal"), "mean"] == 0.75).all())
        self.assertTrue((result.loc[result.metric.eq("length"), "mean"] == 2.5).all())
        np.testing.assert_array_equal(boot[("c1", "optimal")], boot[("c0.25", "optimal")])
        self.assertEqual(set(result.bootstrap_unit), {"session"})

    def test_single_session_reference_is_explicit(self):
        rows = pd.DataFrame(
            {
                "session_id": ["aggregate"] * 4,
                "condition": ["reference"] * 4,
                "optimal": [0, 1, 1, 1],
                "top2": [1, 1, 1, 1],
                "length": [0, 2, 3, 5],
            }
        )
        result, boot = bootstrap_conditions(rows, 200, np.random.default_rng(2))
        self.assertEqual(set(result.bootstrap_unit), {"trial (single stored session)"})
        self.assertGreater(np.std(boot[("reference", "length")]), 0)

    def test_psychometric_preserves_integer_gaps_and_empirical_rates(self):
        rows = []
        for monkey in ("Xixi", "Yaya"):
            for condition in ("c1", "c0.25"):
                for gap, outcomes in [(1, [1] * 16 + [0] * 4), (2, [1] * 8 + [0] * 12), (3, [1] * 5)]:
                    rows.extend(
                        dict(
                            monkey=monkey,
                            condition=condition,
                            reward_gap=gap,
                            optimal=value,
                            optimal_path_count=1,
                            session_id=str(i % 2),
                        )
                        for i, value in enumerate(outcomes)
                    )
        result = psychometric_table(pd.DataFrame(rows), 100, 1234)
        part = result.loc[result.monkey.eq("Xixi") & result.condition.eq("c1")]
        np.testing.assert_array_equal(part.reward_gap, [1, 2, 3])
        np.testing.assert_allclose(part["mean"], [0.8, 0.4, 1.0])
        self.assertEqual(part.displayed.tolist(), [True, True, False])
        np.testing.assert_allclose(part.chance, 1 / 8)
        for monkey in ("Xixi", "Yaya"):
            left = result.loc[result.monkey.eq(monkey) & result.condition.eq("c1")]
            right = result.loc[result.monkey.eq(monkey) & result.condition.eq("c0.25")]
            np.testing.assert_allclose(left[["lower", "upper"]], right[["lower", "upper"]])

    def test_top2_is_cumulative_and_includes_second_place_ties(self):
        values = [1] * 14
        values[6:10] = [6, 5, 5, 4]
        rows = pd.DataFrame(
            dict(
                trial_uid=[1, 2, 3, 4],
                session_id=["a"] * 4,
                node_values=[tuple(values)] * 4,
                fixation_seq=[()] * 4,
                chosen_path=[(1, 3, 7), (1, 3, 8), (1, 4, 9), (1, 4, 10)],
            )
        )
        result = trial_metrics(rows)
        self.assertEqual(result.optimal.tolist(), [1, 0, 0, 0])
        self.assertEqual(result.top2.tolist(), [1, 1, 1, 0])
        self.assertTrue(result.second_reward.eq(7).all())
        self.assertTrue(result.top2_path_count.eq(3).all())


if __name__ == "__main__":
    unittest.main()
