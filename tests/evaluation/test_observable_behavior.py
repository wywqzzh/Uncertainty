"""Independent small examples for model-free behavioral comparisons."""

import unittest

import numpy as np
import pandas as pd

from analysis.behavior.contrast_summary import trial_metrics
from analysis.behavior.observable import (
    aggregate_curves,
    bootstrap_weights,
    event_tables,
    fixation_count_curve,
    matched_curve,
    standardized_means,
)
from uncertainty.task import make_geometry


class ObservableBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.0)

    def frame(self, sequence=(1, 3, 7, 2, 1), values=None, choice=1):
        values = [1] * 14 if values is None else values
        return pd.DataFrame(
            [
                dict(
                    trial_uid=101,
                    session_id="a",
                    node_values=tuple(values),
                    fixation_seq=tuple(sequence),
                    chosen_path=tuple(self.geometry.paths[choice]),
                    is_optimal=False,
                    chosen_path_value=-999.0,
                    optimal_path_value=999.0,
                )
            ]
        )

    def test_prefix_coverage_revisits_and_next_fixation(self):
        states, trials = event_tables(self.frame(), "real")
        self.assertEqual(states.step.tolist(), list(range(6)))
        self.assertEqual(states.unique_nodes.tolist(), [0, 1, 2, 3, 4, 4])
        self.assertEqual(states.complete_paths.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(states.last_new.tolist(), [0, 1, 1, 1, 1, 0])
        self.assertEqual(states.stop.tolist(), [0, 0, 0, 0, 0, 1])
        self.assertTrue(np.isnan(states.best_complete_reward.iloc[2]))
        self.assertEqual(states.best_complete_reward.iloc[3], 3.0)
        self.assertEqual(states.descend.iloc[1], 1.0)  # 1 -> 3
        self.assertEqual(states.descend.iloc[2], 1.0)  # 3 -> 7
        self.assertEqual(states.switch_side.iloc[3], 1.0)  # 7 -> 2
        self.assertEqual(states.next_new.iloc[4], 0.0)  # 2 -> already visited 1
        self.assertTrue(states.loc[states.step.isin([0, 5]), "descend"].isna().all())
        self.assertEqual(trials.attention_imbalance.iloc[0], 3)
        self.assertEqual(trials.early_attention_imbalance.iloc[0], 2)

    def test_shared_nodes_only_complete_a_path_when_all_three_are_visited(self):
        states, _ = event_tables(self.frame(sequence=(1, 3, 7, 8)), "real")
        self.assertEqual(states.complete_paths.tolist(), [0, 0, 0, 1, 2])

    def test_rewards_and_ties_are_recomputed_not_taken_from_cached_fields(self):
        _, tied = event_tables(self.frame(), "real")
        self.assertEqual(tied.optimal.iloc[0], 1)
        self.assertEqual(tied.regret.iloc[0], 0.0)
        self.assertEqual(tied.gap_bin.iloc[0], "0 (tie)")
        values = [1] * 14
        values[6] = 6
        _, suboptimal = event_tables(self.frame(values=values, choice=1), "real")
        self.assertEqual(suboptimal.max_reward.iloc[0], 8.0)
        self.assertEqual(suboptimal.chosen_reward.iloc[0], 3.0)
        self.assertEqual(suboptimal.optimal.iloc[0], 0)
        self.assertEqual(suboptimal.regret.iloc[0], 5.0)
        self.assertEqual(suboptimal.gap_bin.iloc[0], "3+")

    def test_zero_fixations_and_simulation_cap(self):
        states, trials = event_tables(self.frame(sequence=()), "real")
        self.assertEqual(len(states), 1)
        self.assertEqual(states.stop.iloc[0], 1)
        self.assertEqual(states.unique_nodes.iloc[0], 0)
        self.assertTrue(np.isnan(trials.early_attention_imbalance.iloc[0]))
        _, model_trials = event_tables(self.frame(sequence=(1, 2, 1)), "model", max_fixations=3)
        self.assertTrue(model_trials.at_simulation_cap.iloc[0])
        _, real_trials = event_tables(self.frame(sequence=(1, 2, 1)), "real", max_fixations=3)
        self.assertFalse(real_trials.at_simulation_cap.iloc[0])

    def test_reward_top2_includes_all_paths_tied_at_second_place(self):
        values = [1] * 14
        values[6:9] = [6, 5, 5]
        frame = pd.concat(
            [self.frame(values=values, choice=index) for index in range(4)], ignore_index=True
        )
        metrics = trial_metrics(frame, "real")
        self.assertEqual(metrics.top1.tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(metrics.top2.tolist(), [1.0, 1.0, 1.0, 0.0])
        np.testing.assert_allclose(metrics.second_reward, 7.0)
        _, tied = event_tables(self.frame(values=[1] * 14), "real")
        self.assertEqual(tied.optimal.iloc[0], 1)
        all_tied = trial_metrics(self.frame(values=[1] * 14), "real")
        self.assertEqual(all_tied.top2.iloc[0], 1.0)

    def test_common_support_weights_and_bootstrap_support_changes(self):
        counts = np.array([[5.0] * 6, [10.0] * 6, [100.0, 100.0, 100.0, 100.0, 100.0, 0.0]])
        rates = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1], [1.0] * 6])
        sums = counts * rates
        means, weights = standardized_means(sums, counts)
        np.testing.assert_allclose(weights, [1 / 3, 2 / 3, 0.0])
        np.testing.assert_allclose(means, (rates[0] + 2 * rates[1]) / 3)
        missing = counts.copy()
        missing[1, -1] = 0.0
        means, weights = standardized_means(sums[None], missing[None])
        np.testing.assert_allclose(weights, [[1.0, 0.0, 0.0]])
        np.testing.assert_allclose(means, rates[:1])
        means, weights = standardized_means(np.zeros((2, 3, 6)), np.zeros((2, 3, 6)))
        self.assertTrue(np.isnan(means).all())
        self.assertFalse(weights.any())

    def test_fixation_count_probabilities_use_all_trials_and_keep_tail(self):
        trials = pd.DataFrame(
            [
                dict(source=source, session_id=session, length=length)
                for source in ("real", "model")
                for session, length in (("a", 0), ("a", 2), ("b", 2), ("b", 31))
            ]
        )
        # Resamples select session a, session b, or both sessions.
        weights = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        result = pd.DataFrame(fixation_count_curve(trials, ["a", "b"], weights))
        for source in ("real", "model"):
            part = result.loc[result.source == source].set_index("x")
            self.assertEqual(part.index.tolist(), list(range(32)))
            np.testing.assert_allclose(part.loc[[0, 2, 31], "mean"], [0.25, 0.5, 0.25])
            self.assertEqual(part.loc[1, "mean"], 0.0)
            self.assertAlmostEqual(part["mean"].sum(), 1.0)
            self.assertTrue(part.n.eq(4).all())
            self.assertTrue(part.n_sessions.eq(2).all())
            self.assertAlmostEqual(part.loc[0, "lower"], 0.0125)
            self.assertAlmostEqual(part.loc[0, "upper"], 0.4875)

    def test_matched_estimator_removes_group_composition_difference(self):
        data = []
        cells = [
            ("a", "real", "low", 1, 0.0),
            ("a", "real", "high", 4, 1.0),
            ("a", "model", "low", 2, 1.0),
            ("a", "model", "high", 3, 0.0),
            ("b", "real", "low", 5, 1.0),
            ("b", "real", "high", 1, 0.0),
            ("b", "model", "low", 2, 0.0),
            ("b", "model", "high", 2, 1.0),
        ]
        for session, source, group, n, value in cells:
            data.extend(
                dict(session_id=session, stratum=session, source=source, group=group, outcome=value)
                for _ in range(n)
            )
        data.extend(
            dict(session_id="a", stratum="unsupported", source="real", group="low", outcome=1.0)
            for _ in range(100)
        )
        rows = pd.DataFrame(data)
        weights = bootstrap_weights(["a", "b"], samples=100, seed=7)
        result, support = matched_curve(
            rows, "example", "outcome", "group", ["low", "high"], ["stratum"], ["a", "b"], weights
        )
        result = pd.DataFrame(result)
        np.testing.assert_allclose(result["mean"], 0.5)
        self.assertTrue(result.bootstrap_valid.eq(100).all())
        self.assertTrue(result.strata.eq(2).all())
        real_low = result.loc[(result.source == "real") & (result.x == "low")].iloc[0]
        self.assertEqual(real_low.n, 6)
        self.assertEqual(real_low.raw_n, 106)
        support = pd.DataFrame(support)
        np.testing.assert_allclose(support.groupby(["source", "x"]).weight.sum(), 1.0)
        repeated, _ = matched_curve(
            rows, "example", "outcome", "group", ["low", "high"], ["stratum"], ["a", "b"], weights
        )
        pd.testing.assert_frame_equal(result, pd.DataFrame(repeated))

    def test_hazard_uses_risk_set_and_excludes_cap_action(self):
        long = self.frame(sequence=(1, 2, 1))
        zero = self.frame(sequence=())
        zero["trial_uid"] = 102
        frame = pd.concat([long, zero], ignore_index=True)
        state_parts, trial_parts = [], []
        for source in ("real", "model"):
            states, trials = event_tables(frame, source, max_fixations=3)
            state_parts.append(states)
            trial_parts.append(trials)
        curves, _ = aggregate_curves(
            pd.concat(state_parts), pd.concat(trial_parts), bootstrap_samples=20, seed=7, max_fixations=3
        )
        hazard = curves.loc[(curves.analysis == "hazard") & (curves.source == "real")]
        self.assertEqual(hazard.x.tolist(), [0, 1, 2])
        np.testing.assert_allclose(hazard["mean"], [0.5, 0.0, 0.0])
        self.assertEqual(hazard.n.tolist(), [2, 1, 1])
        coverage = curves.loc[(curves.analysis == "coverage") & (curves.source == "model")]
        self.assertIn(3, coverage.x.tolist())
        endpoint = curves.loc[(curves.analysis == "regret_cdf") & (curves.x == 15)]
        self.assertTrue(endpoint["mean"].eq(1.0).all())

    def test_full_gaze_curve_uses_exact_differences_and_pools_only_tails(self):
        frames = []
        differences = (-12, *range(-8, 9), 12)
        for session_index, session in enumerate(("a", "b")):
            for repeat in range(10):
                for index, difference in enumerate(differences):
                    sequence = [1 if difference > 0 else 2] * abs(difference) if difference else [1, 2]
                    choose_left = difference > 0 or (difference == 0 and session_index == 0)
                    frame = self.frame(sequence=sequence, choice=0 if choose_left else 4)
                    frame["trial_uid"] = session_index * 10000 + repeat * 100 + index
                    frame["session_id"] = session
                    frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        state_parts, trial_parts = [], []
        for source in ("real", "model"):
            states, trials = event_tables(frame, source)
            state_parts.append(states)
            trial_parts.append(trials)
        curves, _ = aggregate_curves(
            pd.concat(state_parts), pd.concat(trial_parts), bootstrap_samples=20, seed=7
        )
        full = curves.loc[
            (curves.analysis == "gaze_choice") & (curves.series == "full") & (curves.source == "real")
        ].set_index("x")
        self.assertEqual(full.index.tolist(), list(range(-8, 9)))
        self.assertEqual(full.n.tolist(), [40, *([20] * 15), 40])
        np.testing.assert_allclose(full["mean"], [*([0.0] * 8), 0.5, *([1.0] * 8)])
        early = curves.loc[
            (curves.analysis == "gaze_choice") & (curves.series == "early2") & (curves.source == "real")
        ]
        self.assertEqual(early.x.tolist(), ["right", "balanced", "left"])

    def test_sparse_full_gaze_bins_do_not_disable_other_bins(self):
        records = []
        for difference in (-1, 0, 1, 8):
            for index in range(1 if difference == 8 else 20):
                sequence = [1 if difference > 0 else 2] * abs(difference) if difference else [1, 2]
                record = self.frame(sequence=sequence, choice=0 if difference >= 0 else 4).iloc[0].to_dict()
                record.update(trial_uid=len(records), session_id=str(index % 2))
                records.append(record)
        frame = pd.DataFrame(records)
        state_parts, trial_parts = [], []
        for source in ("real", "model"):
            states, trials = event_tables(frame, source)
            state_parts.append(states)
            trial_parts.append(trials)
        curves, _ = aggregate_curves(pd.concat(state_parts), pd.concat(trial_parts), bootstrap_samples=20)
        full = curves.loc[
            (curves.analysis == "gaze_choice") & (curves.series == "full") & (curves.source == "real")
        ].set_index("x")
        self.assertTrue(full.loc[[-1, 0, 1], "mean"].notna().all())
        self.assertTrue(full.loc[[-1, 0, 1], "n"].eq(20).all())
        self.assertEqual(full.loc[8, "raw_n"], 1)
        self.assertEqual(full.loc[8, "n"], 0)
        self.assertTrue(np.isnan(full.loc[8, "mean"]))


if __name__ == "__main__":
    unittest.main()
