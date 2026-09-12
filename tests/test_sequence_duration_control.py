"""Duration controls preserve histories and never borrow held-out durations."""

from copy import deepcopy
import unittest

import numpy as np
import pandas as pd

from scripts.descriptive.sequence.common import duration_sequences


class DurationControlTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({
            "trial_uid": [10, 11, 12, 13], "session_id": ["a", "a", "b", "b"],
            "fixation_seq": [(1, 2, 1), (1, 2), (), (1, 2)],
            "fixation_duration_ms": [(10., 20., 30.), (40., 50.), (), (60., 70.)],
        })
        self.validation = pd.DataFrame({
            "trial_uid": [20, 21, 22], "session_id": ["c"] * 3,
            "fixation_seq": [(1, 2, 3), (), (2,)],
            "fixation_duration_ms": [(900., 901., 902.), (), (903.,)],
        })

    def test_actual_is_a_copy(self):
        before = deepcopy(self.train)
        result = duration_sequences(self.train, self.train, "actual", "train", 123)
        for left, right in zip(result, self.train.fixation_duration_ms):
            np.testing.assert_array_equal(left, right)
        result[0][0] = -1.
        pd.testing.assert_frame_equal(before, self.train)

    def test_training_permutation_preserves_session_node_marginals(self):
        first = duration_sequences(self.train, self.train, "shuffled", "train", 20260912)
        second = duration_sequences(self.train, self.train, "shuffled", "train", 20260912)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        for session in ("a", "b"):
            for node in (1, 2):
                before, after = [], []
                for row, trial in enumerate(self.train.itertuples()):
                    if trial.session_id == session:
                        for step, candidate in enumerate(trial.fixation_seq):
                            if candidate == node:
                                before.append(trial.fixation_duration_ms[step])
                                after.append(first[row][step])
                self.assertEqual(sorted(before), sorted(after))
        self.assertEqual(first[2].size, 0)

    def test_validation_uses_training_pool_and_is_row_order_independent(self):
        first = duration_sequences(self.validation, self.train, "shuffled", "validation", 20260912)
        altered = self.validation.iloc[::-1].copy()
        altered["fixation_duration_ms"] = [(999999.,) * len(s) for s in altered.fixation_seq]
        second = duration_sequences(altered, self.train, "shuffled", "validation", 20260912)[::-1]
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        self.assertIn(first[0][0], (10., 30., 40., 60.))
        self.assertIn(first[0][1], (20., 50., 70.))
        self.assertIn(first[0][2], (10., 20., 30., 40., 50., 60., 70.))

    def test_subset_rng_is_separate_and_mode_validated(self):
        with self.assertRaises(ValueError):
            duration_sequences(self.train, self.train, "unknown", "train", 0)
        # A held-out node absent from training falls back to all TRAIN durations.
        result = duration_sequences(self.validation, self.train, "shuffled", "test", 20260912)
        self.assertEqual([len(x) for x in result], [3, 0, 1])
        self.assertTrue(all(value < 100. for values in result for value in values))


if __name__ == "__main__":
    unittest.main()
