"""Summary accuracy weights events and resamples whole sessions."""

import unittest

import numpy as np

from scripts.descriptive.bayesian_dynamic_decision.summary import accuracy_interval


class SummaryTests(unittest.TestCase):
    def test_event_weighting_and_session_intervals(self):
        metrics = dict(
            sessions=np.array(["a", "a", "a", "b"]),
            trial_fixation_hits1=np.array([1, 0, 0, 1]),
            trial_fixation_count=np.array([1, 9, 0, 1]),
            trial_choice_hits1=np.array([1, 0, 0, 1]),
        )
        mean, low, high = accuracy_interval(metrics, "fixation_top1", seed=17)
        self.assertAlmostEqual(mean, 2 / 11)
        self.assertAlmostEqual(low, .1)
        self.assertAlmostEqual(high, 1.)
        mean, low, high = accuracy_interval(metrics, "choice_top1", seed=17)
        self.assertAlmostEqual(mean, .5)
        self.assertAlmostEqual(low, 1 / 3)
        self.assertAlmostEqual(high, 1.)


if __name__ == "__main__":
    unittest.main()
