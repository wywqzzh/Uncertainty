import unittest

import numpy as np
from scipy.optimize import check_grad
from scipy.special import log_softmax

from uncertainty.evaluation.metrics import score_choice as metrics
from uncertainty.models.history import HistoryChoice
from uncertainty.task import make_geometry
from uncertainty.training.history import optimize_choice as optimize


class HistoryChoiceTest(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.0)
        self.fx = np.array([[1, 3, 7, 1, 2], [12, 5, -1, -1, -1], [-1] * 5])
        self.model = HistoryChoice(self.fx, np.array([5, 2, 0]), self.geometry)
        self.theta = np.array([.5, .7, .9, -.2, 1., 2.])

    def test_history_and_padding(self):
        expected = np.zeros((3, 15))
        expected[0, [1, 2, 3, 7]] = [.5**4 + .5, 1, .7**3, .9**2]
        expected[1, [12, 5]] = [.9, 1]
        lp = self.model.log_probabilities(self.theta[:3], self.theta[3:])
        np.testing.assert_allclose(lp, log_softmax(expected[:, self.geometry.paths] @ self.theta[3:], axis=1))
        np.testing.assert_allclose(lp[2], -np.log(8))
        empty = HistoryChoice(np.empty((1, 0), int), np.array([0]), self.geometry)
        loss, grad = empty.loss_gradient(self.theta, np.array([3]))
        self.assertAlmostEqual(loss, np.log(8))
        np.testing.assert_array_equal(grad, np.zeros(6))

    def test_gradient_and_ties(self):
        def objective(x):
            return self.model.loss_gradient(x, np.array([0, 5, 3]))
        error = check_grad(lambda x: objective(x)[0], lambda x: objective(x)[1], self.theta)
        self.assertLess(error, 1e-6)
        tied = metrics(np.full((1, 8), -np.log(8)), np.array([7]))
        self.assertEqual(tied["random_tie_top1"], 1/8)
        self.assertEqual(tied["random_tie_top2"], 2/8)
        self.assertEqual(tied["first_tied"], 1.)

    def test_fit_uses_equal_condition_means(self):
        rng = np.random.default_rng(1234)
        batches = []
        for n in (160, 400):
            model = HistoryChoice(rng.integers(1, 15, (n, 7)), np.full(n, 7), self.geometry)
            lp = model.log_probabilities(self.theta[:3], self.theta[3:])
            y = np.argmax(lp + rng.gumbel(size=lp.shape), axis=1)
            batches.append((model, y))
        state, runs = optimize(batches, 1234)
        theta = np.r_[state["retention"], state["weights"]]
        loss = np.mean([m.loss_gradient(theta, y)[0] for m, y in batches])
        self.assertAlmostEqual(loss, min(run["loss"] for run in runs))
        self.assertLess(loss, np.log(8))
