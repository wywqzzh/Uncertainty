from __future__ import annotations

import unittest

import numpy as np

from scripts.descriptive.plot_parameter_stability_comparison import (
    ParameterFit,
    normalized_parameter_matrix,
    select_leading_basin,
    stability_metrics,
)


class ParameterStabilityComparisonTests(unittest.TestCase):
    def make_fit(
        self,
        seed: int,
        log_likelihood: float,
        beta_v: float,
        beta_d: float,
    ) -> ParameterFit:
        return ParameterFit(
            dataset="demo",
            group="B-fixed",
            fit_seed=seed,
            log_likelihood=log_likelihood,
            params={"beta_v": beta_v, "beta_d": beta_d},
            optimizer_param_keys=("beta_v", "beta_d"),
            model_spec={},
        )

    def test_select_leading_basin_uses_first_significant_gap(self) -> None:
        fits = [
            self.make_fit(1, -10.0, 1.0, 0.5),
            self.make_fit(2, -10.1, 2.0, 1.0),
            self.make_fit(3, -10.2, 3.0, 1.5),
            self.make_fit(4, -14.0, 4.0, 2.0),
            self.make_fit(5, -14.1, 5.0, 2.5),
            self.make_fit(6, -30.0, 6.0, 2.75),
        ]
        selected = select_leading_basin(fits)
        self.assertEqual([fit.fit_seed for fit in selected], [1, 2, 3])

    def test_normalization_uses_optimizer_bound_width(self) -> None:
        fits = [
            self.make_fit(1, -10.0, 0.0, 0.0),
            self.make_fit(2, -10.0, 20.0, 3.0),
        ]
        matrix = normalized_parameter_matrix(fits, ("beta_v", "beta_d"))
        np.testing.assert_array_equal(
            matrix,
            np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64),
        )

    def test_stability_metrics_report_spread_boundary_and_correlation(self) -> None:
        fits = [
            self.make_fit(seed, -10.0, beta_v, beta_d)
            for seed, beta_v, beta_d in (
                (1, 0.0, 0.0),
                (2, 5.0, 0.75),
                (3, 10.0, 1.5),
                (4, 15.0, 2.25),
                (5, 20.0, 3.0),
            )
        ]
        metrics = stability_metrics(fits)
        np.testing.assert_allclose(metrics["w90"], np.full(2, 0.9))
        np.testing.assert_allclose(metrics["boundary_rate"], np.full(2, 0.4))
        np.testing.assert_allclose(metrics["max_abs_correlation"], np.ones(2))


if __name__ == "__main__":
    unittest.main()
