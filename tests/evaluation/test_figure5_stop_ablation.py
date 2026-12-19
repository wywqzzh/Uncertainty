"""Synthetic checks for the two conditional STOP comparisons."""

import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.analysis.figure5.step3_stop_ablation import (
    TERMS,
    design,
    estimates,
    refit,
    replace_mean,
)


class TestStopAblation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.data = pd.DataFrame(
            dict(
                time=np.tile(np.arange(5), 100),
                policy_node=rng.random(500),
                max_path=rng.random(500),
                trial=np.repeat(np.arange(100), 5),
                session=np.repeat(np.arange(10), 50),
            )
        )
        self.data["stop"] = self.data.time.eq(4).astype(float)
        self.b = np.array([-2.0, 0.2, 3.0, 1.5])

    def test_replacement_uses_training_mean_and_leaves_other_terms_fixed(self):
        train, val = design(self.data.iloc[:200]), design(self.data.iloc[200:])
        for j in range(1, 4):
            z = val.copy()
            z[:, j] = train[:, j].mean()
            actual = replace_mean(self.b, j, train[:, j].mean())
            np.testing.assert_allclose(val @ actual, z @ self.b, atol=1e-12)

    def test_constrained_fit_recovers_known_weights_and_drops_one_at_a_time(self):
        x = design(self.data)
        y = expit(x @ self.b)
        np.testing.assert_allclose(refit(x, y, np.zeros(4), 1e-6), self.b, atol=1e-6)
        for j in range(1, 4):
            result = refit(x, y, self.b, 1e-6, drop=j)
            self.assertEqual(result[j], 0)
            self.assertTrue((np.delete(result, j)[1:] > 0).all())

    def test_single_session_resamples_whole_trials(self):
        d = self.data.copy()
        d["stop"] = np.random.default_rng(42).binomial(1, expit(design(d) @ self.b)).astype(float)
        for unit, val in (("trial", d.iloc[:50]), ("session", d.iloc[:200])):
            rows = pd.DataFrame(estimates(d.iloc[200:], val, self.b, 1e-6, repeats=100))
            self.assertEqual(set(rows.term), set(TERMS))
            self.assertEqual(len(rows), 6)
            self.assertTrue(rows.bootstrap_unit.eq(unit).all())
            frozen = rows[rows.method.eq("frozen")]
            refit_rows = rows[rows.method.eq("refit")]
            self.assertTrue(frozen.unit.eq("nats/trial").all())
            self.assertTrue(refit_rows.unit.eq("%").all())
            np.testing.assert_allclose(
                frozen.estimate, frozen.nll_without - frozen.nll_full, atol=1e-10
            )
            np.testing.assert_allclose(
                refit_rows.estimate,
                100 * (1 - refit_rows.nll_full / refit_rows.nll_without),
                atol=1e-10,
            )
