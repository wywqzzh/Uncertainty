from __future__ import annotations

import unittest

import numpy as np

from model.belief import bayesian_update, compute_path_stats
from model.planning import (
    DEFAULT_PLANNING_CONFIG,
    action_values,
    normalize_planning_config,
    optimal_action,
    planning_update,
    predictive_observation_samples,
    run_optimal_trial,
    sample_environment_observation,
    stop_value,
)
from model.task import build_geometry


class PlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.node_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        self.config = normalize_planning_config(
            {
                "planning_depth": 1,
                "mc_samples": 4,
                "expectation_mode": "mc",
                "execution_observation_mode": "truth",
            }
        )

    def test_config_normalization_and_validation(self) -> None:
        cfg = normalize_planning_config({})
        self.assertEqual(cfg["mu_prior"], DEFAULT_PLANNING_CONFIG["mu_prior"])
        self.assertEqual(cfg["expectation_mode"], "mc")

        invalid_configs = [
            {"sigma_prior": 0.0},
            {"sigma_min_init": 0.0},
            {"alpha_obs_init": -1.0},
            {"sigma_min_explore": 0.0},
            {"alpha_obs_explore": 0.0},
            {"fixation_cost": -0.1},
            {"saccade_cost": -0.1},
            {"mc_samples": 0},
            {"planning_depth": -1},
            {"max_steps": -1},
            {"expectation_mode": "bad"},
            {"execution_observation_mode": "bad"},
            {"objective": "bad"},
            {"allow_revisit": False},
        ]
        for bad in invalid_configs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_planning_config(bad)

    def test_planning_update_matches_bayesian_update_for_same_observation(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        kwargs = {
            "fixation_node": 1,
            "dist_matrix": self.geom["dist_matrix"],
            "sigma_min": 0.2,
            "alpha_obs": 0.7,
        }
        expected = bayesian_update(mu, sigma, node_rewards=self.node_rewards, **kwargs)
        actual = planning_update(mu, sigma, observation=self.node_rewards, **kwargs)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])

    def test_predictive_observation_samples_shape_and_seed(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        rng_a = np.random.default_rng(123)
        rng_b = np.random.default_rng(123)
        samples_a = predictive_observation_samples(
            mu, sigma, 1, self.geom["dist_matrix"], 0.2, 0.7, 5, rng_a,
        )
        samples_b = predictive_observation_samples(
            mu, sigma, 1, self.geom["dist_matrix"], 0.2, 0.7, 5, rng_b,
        )
        self.assertEqual(samples_a.shape, (5, 14))
        np.testing.assert_array_equal(samples_a, samples_b)

    def test_stop_value_uses_best_path_and_legal_path_tie_order(self) -> None:
        sigma = np.ones(14, dtype=np.float64)
        mu = np.zeros(14, dtype=np.float64)
        mu[[0, 2, 6]] = 1.0
        mu[[1, 4, 10]] = 2.0
        self.assertEqual(stop_value(mu, sigma, self.geom), 6.0)

        tie_mu = np.zeros(14, dtype=np.float64)
        tie_mu[[0, 2, 6]] = 1.0
        tie_mu[[1, 4, 10]] = 1.0
        path_mu, _ = compute_path_stats(tie_mu, sigma, self.geom["path_indices"])
        self.assertEqual(int(np.argmax(path_mu)), 0)
        self.assertEqual(stop_value(tie_mu, sigma, self.geom), 3.0)

    def test_depth_zero_forces_stop(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        rng = np.random.default_rng(0)
        decision = optimal_action(mu, sigma, 0, self.geom, self.config, 0, rng)
        self.assertEqual(decision["action"], "stop")

    def test_high_fixation_cost_stops(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        cfg = normalize_planning_config({**self.config, "fixation_cost": 1e9})
        rng = np.random.default_rng(0)
        decision = optimal_action(mu, sigma, 0, self.geom, cfg, 1, rng)
        self.assertEqual(decision["action"], "stop")

    def test_action_values_are_finite_for_depth_positive(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        rng = np.random.default_rng(0)
        values = action_values(mu, sigma, 0, self.geom, self.config, 1, rng)
        self.assertTrue(np.isfinite(values["stop"]))
        self.assertTrue(np.all(np.isfinite(values["fixations"])))

    def test_environment_observation_variance_is_distance_dependent(self) -> None:
        rng = np.random.default_rng(0)
        samples = np.vstack(
            [
                sample_environment_observation(
                    self.node_rewards,
                    1,
                    self.geom["dist_matrix"],
                    sigma_min=0.2,
                    alpha_obs=1.0,
                    rng=rng,
                )
                for _ in range(512)
            ]
        )
        self.assertLess(float(samples[:, 0].std()), float(samples[:, -1].std()))

    def test_run_optimal_trial_zero_steps(self) -> None:
        rng = np.random.default_rng(0)
        result = run_optimal_trial(self.node_rewards, self.geom, self.config, rng, max_steps=0)
        self.assertEqual(result["fixation_seq"], [])
        self.assertFalse(result["forced_stop"])
        self.assertEqual(result["mu_traj"].shape, (1, 14))
        self.assertEqual(result["sigma_traj"].shape, (1, 14))

    def test_run_optimal_trial_shapes_and_finite_values(self) -> None:
        cfg = normalize_planning_config({**self.config, "max_steps": 2, "mc_samples": 2})
        rng = np.random.default_rng(0)
        result = run_optimal_trial(self.node_rewards, self.geom, cfg, rng)
        n_steps = len(result["fixation_seq"])
        self.assertLessEqual(n_steps, 2)
        self.assertEqual(result["mu_traj"].shape, (n_steps + 1, 14))
        self.assertEqual(result["sigma_traj"].shape, (n_steps + 1, 14))
        self.assertEqual(result["mu_path_traj"].shape, (n_steps + 1, 8))
        self.assertEqual(result["sigma_path_traj"].shape, (n_steps + 1, 8))
        self.assertTrue(np.all(np.isfinite(result["mu_traj"])))
        self.assertTrue(np.all(np.isfinite(result["sigma_traj"])))
        self.assertTrue(np.isfinite(result["reward"]))
        self.assertTrue(np.isfinite(result["utility"]))


if __name__ == "__main__":
    unittest.main()
