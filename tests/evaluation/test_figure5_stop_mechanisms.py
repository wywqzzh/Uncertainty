"""Synthetic checks for Figure 5 STOP events and supplementary regressions."""

import unittest

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from scripts.analysis.figure5.step1_extract_stop_events import certainty_signals, coverage
from scripts.analysis.figure5.stop_mechanisms import logistic
from scripts.analysis.figure5.supp.stop_cpd import design


class TestStopMechanisms(unittest.TestCase):
    def test_coverage_requires_three_visited_nodes(self):
        paths = np.array([[0, 2, 6], [0, 2, 7], [1, 4, 10]])
        counts = np.zeros((4, 14))
        counts[:, [0, 2]] = 1
        counts[1:, 6] = 2
        counts[2:, 7] = 1
        counts[3, [1, 4, 10]] = 1
        r = np.ones_like(counts)
        r[:, 7] = 6
        n, both, best = coverage(counts, paths, r)
        np.testing.assert_array_equal(n, [0, 1, 2, 3])
        np.testing.assert_array_equal(both, [False, False, False, True])
        np.testing.assert_allclose(best, [np.nan, 3, 8, 8])

    def test_tie_in_expected_reward_is_not_resolved_using_choice(self):
        mu = torch.tensor([[12.0, 12.0, 9.0]])
        cp = torch.tensor([[0.4, 0.6, 0.9]])
        prob = torch.full_like(mu, 1 / 3)
        s = certainty_signals(mu, cp, prob)
        self.assertEqual(s["gap"].item(), 0)
        self.assertAlmostEqual(s["best_path"].item(), 0.5)
        self.assertAlmostEqual(s["decision"].item(), 0, places=6)

    def test_condition_regression_uses_its_own_training_scale(self):
        rng = np.random.default_rng(1234)
        n = 480
        d = pd.DataFrame(
            dict(
                condition="0.25",
                step=3,
                layer=2,
                node=4,
                n=1,
                both=False,
                revisit=False,
                unique=3,
                max_visits=1,
                session=np.arange(n) % 12,
                split=np.repeat(["train", "validation"], n // 2),
                stop=rng.binomial(1, 0.4, n),
            )
        )
        for term in (
            "best",
            "gap",
            "policy_node",
            "global_node",
            "max_path",
            "best_path",
            "decision",
        ):
            d[term] = rng.normal(size=n)
        d.loc[d.split.eq("validation"), "best"] *= 3
        z = design(d)["best"]
        train = z[d.split.eq("train")]
        self.assertAlmostEqual(train.mean(), 0)
        self.assertAlmostEqual(train.std(ddof=0), 1)
        d.loc[d.split.eq("validation"), "best"] *= 5
        pd.testing.assert_series_equal(design(d).loc[train.index, "best"], train)

    def test_logistic(self):
        x = np.column_stack((np.ones(40), np.tile([0, 1], 20)))
        y = expit(x @ np.array([-2.0, 1.0]))
        b = logistic(x, y, penalty=0)
        np.testing.assert_allclose(b, [-2, 1], atol=1e-7)
