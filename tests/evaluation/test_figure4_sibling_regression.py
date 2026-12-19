from unittest import TestCase

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit

from scripts.analysis.figure4.regression import (
    design_matrix,
    fit_clustered,
    interval,
    observed_scale,
)
from scripts.analysis.figure4.step3_exploration_regression import grouped_coefficients


class SiblingRegressionTests(TestCase):
    def test_grouped_softmax_matches_stage_design_and_scale(self):
        rng = np.random.default_rng(365)
        data = pd.DataFrame(
            rng.normal(size=(1600, 3)), columns=["gap", "less_visited", "downstream"]
        )
        data = data.assign(
            monkey="Xixi",
            source="Monkey",
            parent=1,
            fit=np.repeat(["c1", "low"], 800),
            dataset=np.repeat(["one", "low1", "low2", "low3"], [800, 300, 300, 200]),
            phase=np.tile(["Exploration", "Choice"], 800),
            session=np.tile(np.repeat(np.arange(20), 40), 2),
            picked_left=rng.integers(0, 2, size=len(data)),
        )
        data.loc[data.fit.eq("low"), "gap"] *= 0.5
        mean, sd = observed_scale(data)
        x = design_matrix(data[data.fit.eq("low")], mean, sd)
        self.assertEqual(
            set(x.filter(like="low").columns),
            {f"{prefix}low{i}_1" for i in range(1, 4) for prefix in ("", "change_")},
        )
        np.testing.assert_allclose(x.gap, (data.gap.iloc[800:] - mean.gap) / sd.gap)
        self.assertTrue(x.loc[800::2].filter(like="change_").eq(0).all().all())
        results = grouped_coefficients(data)
        self.assertEqual(len(results), 6)
        self.assertTrue(results.events.eq(400).all())
        np.testing.assert_allclose(results.unit_sd, results.term.map(sd))
        with self.assertRaises(ValueError):
            grouped_coefficients(data.replace({"fit": {"c1": "no_mask"}}))

    def test_sessions_and_rescaling(self):
        rng = np.random.default_rng(53)
        x = pd.DataFrame(dict(gap=rng.normal(size=1200), intercept=1.0))
        session = np.arange(len(x)) % 20
        y = (rng.random(len(x)) < expit(0.35 * x.gap - 0.1)).astype(int)
        b, influence = fit_clustered(sm.Logit(y, x), x, session)
        scaled = x.assign(gap=x.gap / 2)
        alt, u = fit_clustered(sm.Logit(y, scaled), scaled, session)
        self.assertGreater(b.gap, 0)
        self.assertEqual(len(influence), 20)
        self.assertAlmostEqual(alt.gap, 2 * b.gap)
        np.testing.assert_allclose(u.gap, 2 * influence.gap, atol=1e-12)
        ci = interval(b.gap, influence.gap)
        self.assertLess(ci["low"], 0.35)
        self.assertGreater(ci["high"], 0.35)
