from __future__ import annotations

import unittest

import numpy as np

from scripts.analysis.plot_obs_noise_parameter_function_distances import (
    _fit_pair_distances,
    _log_sigma_values,
    build_parser,
)


class ObservationNoiseFunctionDistancePlotTests(unittest.TestCase):
    def test_additive_power_curve_matches_endpoints_and_midpoint(self) -> None:
        params = np.array([[0.2, 2.5]], dtype=np.float64)
        distances = np.array([0.0, 2.0, 4.0], dtype=np.float64)

        log_sigma = _log_sigma_values(
            params,
            distances,
            curve_form="additive_power",
            distance_power=2.0,
        )

        expected = np.array([[0.2, 0.2 + (2.5 - 0.2) * 0.25, 2.5]])
        np.testing.assert_allclose(np.exp(log_sigma), expected, atol=1e-12, rtol=0.0)

    def test_parser_accepts_additive_power_curve(self) -> None:
        args = build_parser().parse_args(
            [
                "--curve-form",
                "additive_power",
                "--distance-power",
                "1.5",
                "--fit-gamma",
                "--gamma-bounds",
                "1,2",
            ]
        )
        self.assertEqual(args.curve_form, "additive_power")
        self.assertEqual(args.distance_power, 1.5)
        self.assertTrue(args.fit_gamma)
        self.assertEqual(args.gamma_bounds, "1,2")

    def test_additive_power_supports_per_parameter_gamma(self) -> None:
        params = np.array(
            [
                [0.2, 2.5, 1.0],
                [0.2, 2.5, 2.0],
            ],
            dtype=np.float64,
        )
        distances = np.array([0.0, 2.0, 4.0], dtype=np.float64)

        sigma = np.exp(
            _log_sigma_values(
                params,
                distances,
                curve_form="additive_power",
                distance_power=1.0,
            )
        )

        expected = np.array(
            [
                [0.2, 0.2 + (2.5 - 0.2) * 0.5, 2.5],
                [0.2, 0.2 + (2.5 - 0.2) * 0.25, 2.5],
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(sigma, expected, atol=1e-12, rtol=0.0)

    def test_fitted_overlay_supports_gamma_parameter(self) -> None:
        distances = np.array([0.0, 2.0, 4.0], dtype=np.float64)
        weights = np.full(3, 1.0 / 3.0, dtype=np.float64)
        param_dist, sigma_rmse, log_rmse, labels = _fit_pair_distances(
            [("a", 0.2, 2.5, 1.0), ("b", 0.3, 3.0, 2.0)],
            first_bounds=(0.005, 10.0),
            second_bounds=(0.005, 30.0),
            param_transform="raw",
            param_distance_metric="euclidean",
            distances=distances,
            weights=weights,
            curve_form="additive_power",
            distance_power=1.0,
            gamma_bounds=(1.0, 2.0),
        )

        self.assertEqual(labels, ["a vs b"])
        self.assertEqual(param_dist.shape, (1,))
        self.assertTrue(np.all(sigma_rmse > 0.0))
        self.assertTrue(np.all(log_rmse > 0.0))


if __name__ == "__main__":
    unittest.main()
