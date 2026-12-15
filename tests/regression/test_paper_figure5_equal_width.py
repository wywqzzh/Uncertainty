"""Fixed evidence-value bins and preservation of Figure5c inference."""

import unittest

import numpy as np
import pandas as pd

from paper.figure5.equal_width import BIN_EDGES, summarize


class EqualWidthCompetitionTests(unittest.TestCase):
    def states(self):
        return pd.DataFrame(
            dict(
                trial_uid=np.arange(7),
                session_id="s",
                source="Observed",
                seed=-1,
                step=1,
                maximum=[-1.0, -0.75, -0.55, 0.05, 0.05, 0.9, 1.0],
                gap=0.125,
                stop=[0, 1, 0, 1, 0, 1, 1],
                leader_chosen=[1, 0, 0, 1, 0, 1, 0],
                censored=False,
            )
        )

    def test_bins_are_shared_value_intervals_and_x_is_midpoint(self):
        states = self.states()
        before = states.copy(deep=True)
        curves, support = summarize(states)
        rows = curves.loc[curves.metric.eq("stopping")].set_index("bin")
        np.testing.assert_array_equal(rows.n, [2, 1, 0, 2, 0, 2])
        np.testing.assert_allclose(rows.x, (BIN_EDGES["stopping"][:-1] + BIN_EDGES["stopping"][1:]) / 2)
        self.assertEqual(rows.loc[0, "mean"], 0.5)
        self.assertEqual(rows.loc[5, "mean"], 1.0)
        self.assertTrue(np.isnan(rows.loc[2, "mean"]))
        self.assertNotEqual(rows.loc[0, "x"], rows.loc[0, "x_mean"])
        self.assertEqual(support.outside_events.sum(), 0)
        pd.testing.assert_frame_equal(states, before)

    def test_outside_values_are_counted_and_never_clipped_into_outer_bins(self):
        states = self.states()
        outside = states.iloc[:1].assign(trial_uid=99, maximum=1.01, gap=1.51)
        curves, support = summarize(pd.concat([states, outside], ignore_index=True))
        np.testing.assert_array_equal(support.outside_events, [1, 1])
        np.testing.assert_array_equal(support.outside_tasks, [1, 1])
        self.assertEqual(curves.loc[curves.metric.eq("stopping"), "events"].sum(), len(states))
        np.testing.assert_allclose(np.diff(BIN_EDGES["stopping"]), 1 / 3)
        np.testing.assert_allclose(np.diff(BIN_EDGES["choice"]), 0.25)

    def test_repeated_seeds_keep_task_cluster_uncertainty(self):
        original = self.states().assign(source="Simulated", seed=1234)
        repeated = pd.concat([original.assign(seed=s) for s in (1234, 1235, 1236)], ignore_index=True)
        first, _ = summarize(original)
        second, _ = summarize(repeated)
        np.testing.assert_allclose(
            first[["mean", "se", "lower", "upper", "n"]],
            second[["mean", "se", "lower", "upper", "n"]],
            equal_nan=True,
        )

    def test_censored_choice_and_initial_ties_match_original_eligibility(self):
        states = self.states()
        censored = states.iloc[:2].assign(
            trial_uid=99,
            source="Simulated",
            seed=1234,
            step=[1, 2],
            maximum=0.05,
            leader_chosen=1,
            censored=[False, True],
        )
        initial = states.iloc[:1].assign(trial_uid=100, step=0)
        tied = states.iloc[:1].assign(trial_uid=101, gap=0.0)
        curves, _ = summarize(pd.concat([states, censored, initial, tied], ignore_index=True))
        self.assertEqual(
            curves.loc[curves.metric.eq("choice") & curves.source.eq("Observed"), "events"].sum(), 7
        )
        self.assertFalse((curves.metric.eq("choice") & curves.source.eq("Simulated")).any())
        self.assertEqual(
            curves.loc[curves.metric.eq("stopping") & curves.source.eq("Simulated"), "events"].sum(), 1
        )


if __name__ == "__main__":
    unittest.main()
