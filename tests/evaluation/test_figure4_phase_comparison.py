from unittest import TestCase

import pandas as pd

from scripts.analysis.figure4.step1_extract_decisions import FORKS, trial_events
from scripts.analysis.figure4.step2_sibling_comparison import grouped, middle_bin


class PhaseComparisonTest(TestCase):
    def test_each_gaze_uses_its_prefix_and_choice_uses_terminal_counts(self):
        left, right = FORKS[3]
        events = list(trial_events([3, left, 3, left, 3, right], [1, 3, right], list(range(1, 15))))
        self.assertEqual([e["step"] for e in events], [1, 3, 5, 6, 6])
        self.assertEqual([e["visits_left"] for e in events[:3]], [0, 1, 2])
        self.assertEqual([e["visits_right"] for e in events[:3]], [0, 0, 0])
        self.assertEqual([e["level"] for e in events[-2:]], [2, 3])
        self.assertEqual(events[-1]["visits_right"], 1)
        self.assertEqual(events[-1]["picked_left"], 0)
        self.assertEqual(events[-1]["gap"], left - right)
        self.assertEqual(grouped(pd.DataFrame(events), False).group.iloc[-1], "right_less")

    def test_zero_fixations_preserve_choice(self):
        rows = list(trial_events([], [2, 6, 14], [1] * 14))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["phase"] == "Choice" and r["step"] == 0 for r in rows))

    def test_directional_pooling_omits_ties(self):
        points = pd.DataFrame(
            dict(
                monkey="Xixi",
                phase="Choice",
                panel="b_belief_entropy",
                bucket=[0, 0, 0, 1],
                group=["left_high", "right_high", "similar", "left_high"],
                hits=[2, 1, 8, 4],
                n=[3, 5, 10, 4],
            )
        )
        row = middle_bin(points).iloc[0]
        self.assertEqual((row.target_hits, row.n, row.rate), (6, 8, 0.75))
