from unittest import TestCase

import numpy as np
import pandas as pd
from scipy.special import ndtr

from paper.figure4.sibling_regression import features, fit_probit, interval


class SiblingRegressionTests(TestCase):
    def test_local_orientation_and_visited_sign(self):
        frame = pd.DataFrame(
            dict(
                parent=[1, 1, 2, 2],
                previous=[3, 4, 0, 5],
                status=["left_new", "right_new", "both_new", "both_seen"],
                gap=0,
                delta_mu=0,
                delta_h=0,
            )
        )
        x = features(frame)
        self.assertEqual(x.novelty.tolist(), [1, -1, 0, 0])
        self.assertEqual(x.from_left.tolist(), [False, True, False, True])
        self.assertEqual(x.from_right.tolist(), [True, False, False, False])
        self.assertEqual(np.sign(x.origin_distance).tolist(), [1, -1, 0, -1])

    def test_sessions_and_rescaling(self):
        rng = np.random.default_rng(53)
        x = pd.DataFrame(dict(gap=rng.normal(size=1200), intercept=1.0))
        session = np.arange(len(x)) % 20
        y = (rng.random(len(x)) < ndtr(0.35 * x.gap - 0.1)).astype(int)
        b, influence = fit_probit(y, x, session)
        alt, u = fit_probit(y, x.assign(gap=x.gap / 2), session)
        self.assertGreater(b.gap, 0)
        self.assertEqual(len(influence), 20)
        self.assertAlmostEqual(alt.gap, 2 * b.gap)
        np.testing.assert_allclose(u.gap, 2 * influence.gap, atol=1e-12)
        ci = interval(b.gap, influence.gap)
        self.assertLess(ci["low"], 0.35)
        self.assertGreater(ci["high"], 0.35)
