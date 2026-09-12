"""The model comparison resamples identical trials, not optimization seeds."""

import unittest
import numpy as np
from scripts.descriptive.sequence.evaluation import paired_intervals


class PairedIntervalTests(unittest.TestCase):
    def test_constant_difference_and_reproducibility(self):
        base = {"trial_ids": np.arange(4), "sessions": np.array(['a', 'a', 'b', 'b']),
                "trial_prediction_count": np.array([1, 2, 3, 4])}
        mapping = {"eye_top1": "trial_eye_hits1", "eye_top2": "trial_eye_hits2",
                   "eye_nll_mean": "trial_eye_nll", "choice_top1": "trial_choice_hits1",
                   "choice_top2": "trial_choice_hits2", "choice_nll_mean": "trial_choice_nll"}
        candidate = dict(base)
        for name, field in mapping.items():
            base[name] = 0.
            base[field] = np.zeros(4)
            candidate[name] = .1
            candidate[field] = .1 * (base["trial_prediction_count"] if name.startswith('eye') else np.ones(4))
        result = paired_intervals(base, candidate, draws=100)
        self.assertEqual(result, paired_intervals(base, candidate, draws=100))
        for estimates in result.values():
            np.testing.assert_allclose(list(estimates.values()), .1)
        invalid = dict(candidate, trial_ids=np.arange(4)[::-1])
        with self.assertRaises(ValueError):
            paired_intervals(base, invalid)


if __name__ == '__main__':
    unittest.main()
