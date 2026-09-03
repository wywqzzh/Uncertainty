from __future__ import annotations

import unittest

import numpy as np

from uncertainty.model.primitives import bayesian_update, compute_path_stats
from uncertainty.model.optimal_agent.generative import (
    DEFAULT_AGENT_PARAMS,
    DEFAULT_PLANNING_CONFIG,
    _choose_final_path,
    action_values,
    normalize_agent_params,
    normalize_planning_config,
    optimal_action,
    planning_update,
    predictive_observation_samples,
    run_optimal_trial,
    sample_environment_observation,
    stop_value,
    terminal_utility,
)
from uncertainty.model.optimal_agent.params import agent_observation_params_from_sigmas
from uncertainty.task import build_geometry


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
                "execution_observation_mode": "oracle",
                "execution_observation_samples": 3,
            }
        )
        self.agent_params = normalize_agent_params(
            {
                "mu_prior": 3.5,
                "sigma_prior": 10.0,
                **agent_observation_params_from_sigmas(
                    sigma0_init=0.2,
                    sigma_max_init=2.5,
                    sigma0_explore=0.2,
                    sigma_max_explore=2.5,
                ),
            }
        )

    def test_config_normalization_and_validation(self) -> None:
        cfg = normalize_planning_config({})
        self.assertNotIn("mu_prior", cfg)
        self.assertEqual(cfg["expectation_mode"], "mc")

        invalid_configs = [
            {"mu_prior": 3.5},
            {"fixation_cost": -0.1},
            {"saccade_cost": -0.1},
            {"mc_samples": 0},
            {"planning_depth": -1},
            {"max_steps": -1},
            {"execution_observation_samples": 0},
            {"expectation_mode": "bad"},
            {"execution_observation_mode": "bad"},
            {"utility_mode": "bad"},
            {"soft_utility_tau": 0.0},
            {"allow_revisit": False},
        ]
        for bad in invalid_configs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_planning_config(bad)

    def test_agent_param_normalization_and_validation(self) -> None:
        params = normalize_agent_params({})
        self.assertEqual(params["mu_prior"], DEFAULT_AGENT_PARAMS["mu_prior"])
        self.assertEqual(params["eta_obs_explore"], DEFAULT_AGENT_PARAMS["eta_obs_explore"])
        self.assertEqual(params["lambda_frac_obs_explore"], DEFAULT_AGENT_PARAMS["lambda_frac_obs_explore"])

        invalid_params = [
            {"sigma_prior": 0.0},
            {"lambda_frac_obs_init": -0.1},
            {"lambda_frac_obs_init": 1.1},
            {"lambda_frac_obs_explore": -0.1},
            {"lambda_frac_obs_explore": 1.1},
            {"eta_obs_init": np.log(300.0)},
            {"unknown": 1.0},
        ]
        for bad in invalid_params:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    normalize_agent_params(bad)

    def test_planning_update_matches_bayesian_update_for_same_observation(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        kwargs = {
            "fixation_node": 1,
            "dist_matrix": self.geom["dist_matrix"],
            **agent_observation_params_from_sigmas(
                sigma0_init=0.2,
                sigma_max_init=2.5,
                sigma0_explore=0.2,
                sigma_max_explore=2.5,
            ),
        }
        kwargs = {
            "fixation_node": kwargs["fixation_node"],
            "dist_matrix": kwargs["dist_matrix"],
            "eta_obs": kwargs["eta_obs_explore"],
            "lambda_frac_obs": kwargs["lambda_frac_obs_explore"],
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
        obs_params = agent_observation_params_from_sigmas(
            sigma0_init=0.2,
            sigma_max_init=2.5,
            sigma0_explore=0.2,
            sigma_max_explore=2.5,
        )
        samples_a = predictive_observation_samples(
            mu,
            sigma,
            1,
            self.geom["dist_matrix"],
            obs_params["eta_obs_explore"],
            obs_params["lambda_frac_obs_explore"],
            5,
            rng_a,
        )
        samples_b = predictive_observation_samples(
            mu,
            sigma,
            1,
            self.geom["dist_matrix"],
            obs_params["eta_obs_explore"],
            obs_params["lambda_frac_obs_explore"],
            5,
            rng_b,
        )
        self.assertEqual(samples_a.shape, (5, 14))
        np.testing.assert_array_equal(samples_a, samples_b)

    def test_stop_value_uses_best_path_and_legal_path_tie_order(self) -> None:
        sigma = np.ones(14, dtype=np.float64)
        mu = np.zeros(14, dtype=np.float64)
        mu[[0, 2, 6]] = 1.0
        mu[[1, 4, 10]] = 2.0
        cfg = normalize_planning_config({"utility_mode": "expected_value"})
        self.assertEqual(stop_value(mu, sigma, self.geom, cfg), 6.0)

        tie_mu = np.zeros(14, dtype=np.float64)
        tie_mu[[0, 2, 6]] = 1.0
        tie_mu[[1, 4, 10]] = 1.0
        path_mu, _ = compute_path_stats(tie_mu, sigma, self.geom["path_indices"])
        self.assertEqual(int(np.argmax(path_mu)), 0)
        self.assertEqual(stop_value(tie_mu, sigma, self.geom, cfg), 3.0)

    def test_depth_zero_forces_stop(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        rng = np.random.default_rng(0)
        decision = optimal_action(mu, sigma, 0, self.geom, self.agent_params, self.config, 0, rng)
        self.assertEqual(decision["action"], "stop")

    def test_high_fixation_cost_stops(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        cfg = normalize_planning_config({**self.config, "fixation_cost": 1e9})
        rng = np.random.default_rng(0)
        decision = optimal_action(mu, sigma, 0, self.geom, self.agent_params, cfg, 1, rng)
        self.assertEqual(decision["action"], "stop")

    def test_action_values_are_finite_for_depth_positive(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        rng = np.random.default_rng(0)
        values = action_values(mu, sigma, 0, self.geom, self.agent_params, self.config, 1, rng)
        self.assertTrue(np.isfinite(values["stop"]))
        self.assertTrue(np.all(np.isfinite(values["fixations"])))

    def test_prob_best_uses_node_level_sampling(self) -> None:
        mu = np.full(14, -100.0 / 3.0, dtype=np.float64)
        sigma = np.full(14, 0.1, dtype=np.float64)
        mu[[0, 1, 2, 3]] = [0.0, 0.0, 1.0, 0.8]
        sigma[[0, 1, 2, 3]] = [10.0, 10.0, 0.1, 0.1]
        geom = {
            "path_indices": np.array(
                [
                    [0, 1, 2],
                    [0, 1, 3],
                    [4, 5, 6],
                    [4, 5, 7],
                    [8, 9, 10],
                    [8, 9, 11],
                    [12, 13, 4],
                    [12, 13, 5],
                ],
                dtype=np.int64,
            )
        }
        cfg = normalize_planning_config({"utility_mode": "prob_best", "pcs_samples": 20_000})

        value = terminal_utility(mu, sigma, geom, cfg, np.random.default_rng(0))

        self.assertGreater(value, 0.85)

    def test_prob_best_final_choice_can_differ_from_max_mean_path(self) -> None:
        mu = np.full(14, -100.0 / 3.0, dtype=np.float64)
        sigma = np.full(14, 0.1, dtype=np.float64)
        path_indices = np.array(
            [
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                [9, 10, 11],
                [9, 10, 12],
                [9, 10, 13],
                [11, 12, 13],
                [0, 12, 13],
            ],
            dtype=np.int64,
        )
        path_means = [1.98348391, 1.80049523, 0.27299882]
        path_sigmas = [0.66312016, 3.43666459, 21.09039506]
        for path_idx, (path_mean, path_sigma) in enumerate(zip(path_means, path_sigmas)):
            nodes = path_indices[path_idx]
            mu[nodes] = path_mean / 3.0
            sigma[nodes] = path_sigma / np.sqrt(3.0)

        geom = {"path_indices": path_indices}
        cfg = normalize_planning_config({"utility_mode": "prob_best", "pcs_samples": 50_000})
        mu_path, _ = compute_path_stats(mu, sigma, path_indices)

        self.assertEqual(int(np.argmax(mu_path)), 0)
        self.assertEqual(_choose_final_path(mu, sigma, geom, cfg, np.random.default_rng(0)), 2)

    def test_risk_and_soft_risk_utilities(self) -> None:
        path_indices = np.asarray(self.geom["path_indices"], dtype=np.int64)
        mu = np.zeros(14, dtype=np.float64)
        sigma = np.ones(14, dtype=np.float64) * 0.1
        mu[path_indices[0]] = 2.0
        sigma[path_indices[0]] = 10.0
        mu[path_indices[1]] = 1.8
        sigma[path_indices[1]] = 0.1

        risk_cfg = normalize_planning_config(
            {"utility_mode": "risk_adjusted", "beta_utility_v": 1.0, "beta_utility_u": 1.0}
        )
        soft_cfg = normalize_planning_config(
            {
                "utility_mode": "soft_risk_adjusted",
                "beta_utility_v": 1.0,
                "beta_utility_u": 1.0,
                "soft_utility_tau": 1e-3,
            }
        )
        hard_value = terminal_utility(mu, sigma, self.geom, risk_cfg)
        soft_value = terminal_utility(mu, sigma, self.geom, soft_cfg)

        self.assertLess(hard_value, 6.0)
        self.assertAlmostEqual(soft_value, hard_value, places=3)

    def test_environment_observation_variance_is_distance_dependent(self) -> None:
        rng = np.random.default_rng(0)
        obs_params = agent_observation_params_from_sigmas(
            sigma0_init=0.2,
            sigma_max_init=2.5,
            sigma0_explore=0.2,
            sigma_max_explore=2.5,
        )
        samples = np.vstack(
            [
                sample_environment_observation(
                    self.node_rewards,
                    1,
                    self.geom["dist_matrix"],
                    eta_obs=obs_params["eta_obs_explore"],
                    lambda_frac_obs=obs_params["lambda_frac_obs_explore"],
                    rng=rng,
                )
                for _ in range(512)
            ]
        )
        self.assertLess(float(samples[:, 0].std()), float(samples[:, -1].std()))

    def test_run_optimal_trial_zero_steps(self) -> None:
        rng = np.random.default_rng(0)
        result = run_optimal_trial(self.node_rewards, self.geom, self.agent_params, self.config, rng, max_steps=0)
        self.assertEqual(result["fixation_seq"], [])
        self.assertFalse(result["forced_stop"])
        self.assertEqual(result["mu_traj"].shape, (1, 14))
        self.assertEqual(result["sigma_traj"].shape, (1, 14))
        self.assertIn("agent_params", result)

    def test_run_optimal_trial_shapes_and_finite_values(self) -> None:
        cfg = normalize_planning_config({**self.config, "max_steps": 2, "mc_samples": 2})
        rng = np.random.default_rng(0)
        result = run_optimal_trial(self.node_rewards, self.geom, self.agent_params, cfg, rng)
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
