import unittest

import numpy as np
from scipy.special import expit

from uncertainty.evaluation.metrics import score_stop as metrics
from uncertainty.models.history import stop_features as design
from uncertainty.models.history import stop_log_probabilities as log_probabilities
from uncertainty.task import make_geometry
from uncertainty.training.history import L2, separating_direction
from uncertainty.training.history import optimize_stop as optimize


class HistoryStopTest(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)

    def test_likelihood_and_auc(self):
        lengths = np.array([0, 1, 2])
        # Only the three terminal and three preceding states are scored.
        p = np.array([[.2, .99, .99], [.2, .6, .99], [.2, .4, .8]])
        score = metrics(np.log(np.stack([1-p, p], axis=-1)), lengths)
        self.assertAlmostEqual(score["stopping_time_nll"], -np.log(.2 * .8*.6 * .8*.6*.8) / 3)
        self.assertAlmostEqual(score["auc"], 7 / 9)
        self.assertAlmostEqual(score["same_step_auc"], 2 / 3)
        self.assertAlmostEqual(score["terminal_stop_top1"], 2 / 3)
        self.assertAlmostEqual(score["continue_top1"], 1.)
        self.assertAlmostEqual(score["stop_top1"], 5 / 6)

    def test_max_revisit_and_current_layer_one_revisit_are_distinct(self):
        fx = np.array([[1, 3, 1, 7, 3, 1], [1, 3, 1, -1, -1, -1], [-1]*6])
        x = design(fx, np.array([6, 3, 0]), self.geometry)
        np.testing.assert_array_equal(x[0], [
            [1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0], [1, 2, 0, 0, 0, 0],
            [1, 3, 0, 1, 1, 1], [1, 4, 1, 0, 1, 0], [1, 5, 1, 0, 1, 0],
            [1, 6, 1, 1, 2, 1],
        ])
        np.testing.assert_array_equal(x[0, :4], x[1, :4])
        self.assertFalse(x[1, 4:].any())
        self.assertFalse(x[2, 1:].any())

    def test_bounds_and_raw_scale_ridge(self):
        rng = np.random.default_rng(1234)
        n = 2000
        x = design(rng.integers(1, 15, (n, 15)), np.full(n, 15), self.geometry)
        beta = np.array([-4., .55, -.9, -.4, -.4, 1.])
        stop = rng.random(x.shape[:2]) < expit(x @ beta)
        stop[:, -1] = True
        lengths = stop.argmax(axis=1)
        result = optimize(x, lengths)
        fit = result["state_dict"]["coefficients"]
        self.assertEqual(fit[2], 0.)
        self.assertTrue(np.all(fit[[1, 2, 4]] >= 0))
        self.assertLess(fit[3], 0.)
        nll = metrics(log_probabilities(x, fit), lengths)["stopping_time_nll"]
        self.assertAlmostEqual(result["train_nll"], nll)
        self.assertAlmostEqual(result["penalized_loss"], nll + L2/2 * np.sum(fit[1:]**2))
        self.assertLess(result["max_projected_gradient"], 1e-6)

    def test_synthetic_fit_and_separation(self):
        rng = np.random.default_rng(1234)
        n, width = 1500, 14
        fx = rng.integers(1, 15, (n, width))
        beta = np.array([-5., .45, .2, .8, .1, 1.])
        x = design(fx, np.full(n, width), self.geometry)
        stop = rng.random((n, width+1)) < expit(x @ beta)
        stop[:, -1] = True
        lengths = stop.argmax(axis=1)
        result = optimize(x, lengths)
        self.assertLess(result["max_projected_gradient"], 1e-6)
        self.assertIsNone(separating_direction(x, lengths))
        self.assertIsNotNone(separating_direction(x, np.full(n, 2)))
        lp = log_probabilities(x, result["state_dict"]["coefficients"])
        self.assertAlmostEqual(result["train_nll"], metrics(lp, lengths)["stopping_time_nll"])
