"""Check TEST denominators, first-passage NLL, and paired resampling for Fig.3."""

import unittest

import numpy as np
import pandas as pd

from paper.figure3.analyze import fixation_comparison, fixation_steps, gain_steps, select_example, summarize
from uncertainty.models.transition import TransitionModel


class Figure3Tests(unittest.TestCase):
    def rows(self):
        return pd.DataFrame(
            dict(
                trial_uid=[1, 2, 3],
                session_id=["a", "b", "c"],
                length=[0, 1, 3],
                fixation_nll=[0.0, 1.0, 6.0],
                stop_nll=[0.3, 0.5, 2.2],
                choice_nll=[1.0, 2.0, 3.0],
                fixation_hits=[0, 1, 1],
                continue_hits=[0, 0, 2],
                terminal_hits=[1, 0, 1],
                choice_hits=[1, 0, 1],
            )
        )

    def test_event_vs_trial_denominators_include_zero_visit_terminal(self):
        metrics, _ = summarize(self.rows())
        self.assertEqual(metrics["fixation_top1"]["mean"], 0.5)
        self.assertEqual(metrics["continue_specificity"]["mean"], 0.5)
        self.assertAlmostEqual(metrics["terminal_recall"]["mean"], 2 / 3)
        self.assertAlmostEqual(metrics["stop_top1"]["mean"], 4 / 7)
        self.assertEqual(metrics["stop_top1"]["denominator"], 7)
        self.assertAlmostEqual(metrics["choice_top1"]["mean"], 2 / 3)
        self.assertAlmostEqual(metrics["score"]["mean"], 7 / 4 + 3 / 3 + 6 / 3)

    def test_stopping_time_loss_sums_survival_and_terminal_before_averaging(self):
        rows = self.rows()
        hazards = [np.array([0.8]), np.array([0.2, 0.6]), np.array([0.1, 0.2, 0.3, 0.7])]
        rows["stop_nll"] = [-np.log(1 - h[:-1]).sum() - np.log(h[-1]) for h in hazards]
        metrics, _ = summarize(rows)
        expected = -np.log(0.8 * 0.8 * 0.6 * 0.9 * 0.8 * 0.7 * 0.7) / 3
        self.assertAlmostEqual(metrics["stop_nll"]["mean"], expected)

    def test_model_difference_bootstrap_is_paired(self):
        rows = self.rows()
        _, before = summarize(rows)
        rows["stop_nll"] += 0.25
        _, after = summarize(rows)
        np.testing.assert_allclose(after["stop_nll"] - before["stop_nll"], 0.25)
        # A bootstrap draw containing only the zero-visit task has no event NLL.
        np.testing.assert_array_equal(np.isnan(after["score"]), np.isnan(before["score"]))
        finite = np.isfinite(before["score"])
        np.testing.assert_allclose(after["score"][finite] - before["score"][finite], 0.25)

    def test_step_accuracy_uses_only_trials_with_that_target(self):
        frame = self.rows().assign(fixation_seq=[[], [1], [2, 3, 4]])
        probabilities = np.zeros((3, 3, 14))
        probabilities[1, 0, 0] = 1
        probabilities[2, 0, 0] = 1
        probabilities[2, 1, 2] = 1
        probabilities[2, 2, 3] = 1
        points = fixation_steps(frame, probabilities)
        np.testing.assert_allclose([p["mean"] for p in points], [0.5, 1, 1])
        self.assertEqual([p["n"] for p in points], [2, 1, 1])
        probabilities[0] = 999  # entirely padded trial
        probabilities[1, 1:] = 999  # padded states following its first visit
        self.assertEqual(points, fixation_steps(frame, probabilities))

    def test_example_rule_is_independent_of_row_order_and_predictive_success(self):
        frame = pd.DataFrame(
            dict(
                trial_uid=[99, 40, 30, 20, 10],
                session_id=["s"] * 5,
                fixation_seq=[[], [1, 2], [1] * 4, [2] * 4, [3] * 10],
            )
        )
        index, audit = select_example(frame)
        self.assertEqual(frame.trial_uid.iloc[index], 20)
        self.assertEqual(audit.selected.sum(), 1)
        self.assertFalse(audit.selected.iloc[0])
        shuffled = frame.sample(frac=1, random_state=42)
        index, _ = select_example(shuffled)
        self.assertEqual(shuffled.trial_uid.iloc[index], 20)

    def test_transition_gain_pairs_actual_targets_and_masks_first_visit_and_padding(self):
        frame = pd.DataFrame(
            dict(
                trial_uid=[9, 3, 4, 5],
                session_id=["a", "b", "c", "d"],
                fixation_seq=[[], [1], [1, 2, 3], [2, 3, 4]],
            )
        )
        transition = np.zeros((14, 14))
        transition[:, 0] = 1
        transition[0] = np.eye(14)[1]
        transition[1] = np.eye(14)[2]
        model = TransitionModel(transition)
        probabilities = np.zeros((4, 3, 14))
        probabilities[2, 1, 1] = 1
        probabilities[2, 2, 3] = 1
        probabilities[3, 1, 3] = 1
        probabilities[3, 2, 3] = 1
        events = fixation_comparison(frame, probabilities, model)
        self.assertEqual(events.trial_uid.tolist(), [4, 4, 5, 5])
        self.assertEqual(events.step.tolist(), [2, 3, 2, 3])
        self.assertEqual(events.previous_fixation.tolist(), [1, 2, 2, 3])
        self.assertEqual(events.target.tolist(), [2, 3, 3, 4])
        self.assertEqual(events.difference.tolist(), [0, -1, -1, 1])
        points = gain_steps(events)
        np.testing.assert_allclose([p["mean"] for p in points], [-0.5, 0])
        for point in points:
            self.assertEqual(point["n"], 2)
            self.assertAlmostEqual(point["mean"], point["model_accuracy"] - point["baseline_accuracy"])
        self.assertEqual([p["step"] for p in gain_steps(events, max_step=2)], [2])
        # Opposite errors cancel on average but paired sampling uncertainty remains.
        self.assertLess(points[1]["lower"], 0)
        self.assertGreater(points[1]["upper"], 0)
        probabilities[:, 0] = np.nan
        probabilities[0] = np.nan
        probabilities[1, 1:] = np.nan
        pd.testing.assert_frame_equal(events, fixation_comparison(frame, probabilities, model))


if __name__ == "__main__":
    unittest.main()
