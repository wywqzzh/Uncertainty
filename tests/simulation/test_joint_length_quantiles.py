import unittest

import numpy as np
import pandas as pd

from analysis.evidence.length_stopped import add_quantiles


class QuantileTests(unittest.TestCase):
    def test_pointwise_trial_quantiles(self):
        table = pd.DataFrame({'signal': ['Chosen'] * 3 + ['Unchosen'] * 3})
        trajectories = np.array([[0.0, 0.2, 1.0], [0.0, 0.8, 1.0], [0.0, 0.5, 1.0]])
        result = add_quantiles(table, trajectories, 3)
        np.testing.assert_allclose(result.q10, [0.0, 0.26, 1.0])
        np.testing.assert_allclose(result.q90, [0.0, 0.74, 1.0])

    def test_single_task_has_no_band(self):
        result = add_quantiles(pd.DataFrame({'signal': ['Chosen', 'Chosen']}), np.ones((3, 2)), 1)
        self.assertTrue(result[['q10', 'q90']].isna().all().all())
