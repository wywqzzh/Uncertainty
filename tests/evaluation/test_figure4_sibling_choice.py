from unittest import TestCase

import numpy as np

from scripts.analysis.figure4.step1_extract_decisions import FORKS, decisions, trajectory_events


class SiblingChoiceTests(TestCase):
    def test_turns_are_tree_relative(self):
        self.assertEqual(
            FORKS, {1: (4, 3), 2: (5, 6), 3: (8, 7), 4: (10, 9), 5: (11, 12), 6: (13, 14)}
        )
        for parent, (left, right) in FORKS.items():
            values = np.ones(14)
            values[left - 1] = 6
            for chosen in (left, right):
                (event,) = decisions([parent, chosen], values)
                self.assertEqual(event["picked_left"], int(chosen == left))
                self.assertEqual(event["gap"], 5)
                self.assertEqual(event["status"], "both_new")

    def test_parent_repeat_return_and_ties(self):
        rows = list(decisions([3, 1, 1, 4, 1, 3, 7], np.ones(14)))
        self.assertEqual([r["status"] for r in rows], ["left_new", "both_seen", "both_new"])
        self.assertEqual([r["picked_left"] for r in rows], [1, 0, 0])
        self.assertEqual([r["step"] for r in rows], [3, 5, 6])
        self.assertTrue(rows[0]["immediate"])
        self.assertTrue(all(r["gap"] == 0 for r in rows))
        self.assertFalse(list(decisions([1, 7, 2], np.ones(14))))

    def test_simulated_histories_stay_separate_and_ignore_padding(self):
        gaze = np.array([[[3, 1, 4, 10], [1, 3, 7, 3]], [[4, 1, 3, 7], [1, 3, 7, 3]]])
        lengths = np.array([[3, 0], [3, 2]])
        events = trajectory_events(gaze, lengths, np.ones((2, 14)))
        self.assertEqual(events.draw.tolist(), [0, 1, 1])
        self.assertEqual(events.trial.tolist(), [0, 0, 1])
        self.assertEqual(events.status.tolist(), ["left_new", "right_new", "both_new"])
        self.assertEqual(events.picked_left.tolist(), [1, 0, 0])
