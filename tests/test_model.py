from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from uncertainty.model.primitives import (
    SIGMA_MAX_CAP,
    additive_power_obs_noise_sq,
    bayesian_update,
    bayesian_update_from_noise_sq,
    compute_path_stats,
    endpoint_sigma0_sigma_max,
    forget_unfixated_beliefs,
    obs_noise_sq,
    sigma_min_max_from_log_fraction,
    sigma_min_max_to_log_fraction,
    sigma0_sigma_max_to_eta_lambda_frac,
)
from uncertainty.model.descriptive.generative import (
    _observation_noise_sq,
    choice_prob,
    exploration_fixation_prob,
    fixation_prob,
    focal_confidence_integration_rule,
    focal_lookahead_confidence_q_values,
    focal_lookahead_q_values,
    init_belief,
    path_pairwise_dominance_scores,
    path_optimal_probabilities,
    path_optimal_probabilities_mvn,
    path_optimal_probabilities_qmc_diff,
    path_selection_confidence,
    path_selection_confidence_mvn,
    path_selection_confidence_pairwise,
    path_selection_confidence_qmc_diff,
    safe_log,
)
from uncertainty.model.descriptive.fitting import (
    _OBS_EXPECTED,
    _OBS_SAMPLED_MEAN,
    _fill_focal_lookahead_confidence_advantages_numba,
    _fill_focal_lookahead_confidence_advantages_numba_reference,
    compute_belief_trajectories,
    get_default_explore_params,
    get_explore_keys,
    negll_exploration_batch_numba,
    prepare_exploration_data,
)
from uncertainty.model.descriptive.generative import compute_D_seq, load_belief_trajs, run_trials_forward, save_belief_trajs
from uncertainty.task import LEGAL_PATHS, build_geometry
from uncertainty.model.descriptive.fitting import negll_choice, negll_exploration, negll_stopping
from uncertainty.model.descriptive.simulation import simulate_trial
from uncertainty.model.descriptive.params import (
    CHOICE_BOUNDS,
    DEFAULT_MODEL_SPEC,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    EXPLORE_BOUNDS_BASE,
    exploration_optimizer_bounds,
    EXPLORE_FIXED_PARAMS,
    LOG_EPS,
    VALID_NORMALIZATION_MODES,
    get_update_params,
    model_spec_suffix,
    normalize_model_spec,
)


_ETA_INIT, _LAMBDA_FRAC_INIT = sigma0_sigma_max_to_eta_lambda_frac(0.05, 2.5)
_ETA_EXPLORE, _LAMBDA_FRAC_EXPLORE = sigma0_sigma_max_to_eta_lambda_frac(0.05, 2.5)
_LOG_MIN_INIT, _MAX_FRAC_INIT = sigma_min_max_to_log_fraction(
    0.05, 2.5, DESCRIPTIVE_SIGMA_MAX_CAP,
)
_LOG_MIN_EXPLORE, _MAX_FRAC_EXPLORE = sigma_min_max_to_log_fraction(
    0.05, 2.5, DESCRIPTIVE_SIGMA_MAX_CAP,
)

EXPLORE_PARAMS = {
    "sigma_prior": 3.0,
    "log_sigma_min_obs_init": _LOG_MIN_INIT,
    "sigma_max_frac_obs_init": _MAX_FRAC_INIT,
    "log_sigma_min_obs_explore": _LOG_MIN_EXPLORE,
    "sigma_max_frac_obs_explore": _MAX_FRAC_EXPLORE,
    "gamma_obs": 1.5,
    "beta_v": 0.5,
    "beta_u": -1.0,
    "beta_d": 0.1,
    "beta_side": 0.0,
    "beta_switch": 0.0,
    "beta_class1": 0.0,
    "beta_class2": 0.0,
    "beta_class3": 0.0,
    "mu_prior": 3.5,
}

STOP_PARAMS = {
    "theta_stop": 1.5,
    "beta_s": 3.0,
}

CHOICE_PARAMS = {
    "beta_choice_v": 1.0,
    "beta_choice_u": 0.5,
}


class ModelImplementationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        self.node_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        self.trial = {
            "trial_id": 1,
            "node_rewards": self.node_rewards,
            "fixation_seq": [1, 3, 8],
            "chosen_path": (1, 3, 8),
        }

    def test_safe_log_clips_nonpositive_values(self) -> None:
        values = np.array([-1.0, 0.0, 1e-320, 0.5, 1.0], dtype=np.float64)
        result = safe_log(values)

        self.assertTrue(np.all(np.isfinite(result)))
        np.testing.assert_allclose(result[:3], np.full(3, np.log(LOG_EPS)))
        self.assertAlmostEqual(float(result[3]), float(np.log(0.5)))
        self.assertEqual(float(result[4]), 0.0)
        self.assertIsInstance(safe_log(0.5), float)

    def test_geometry_shapes_and_index_mapping(self) -> None:
        geom = self.geom
        self.assertEqual(geom["node_coords"].shape, (14, 2))
        self.assertEqual(geom["all_coords"].shape, (15, 2))
        self.assertEqual(geom["dist_matrix"].shape, (15, 15))
        self.assertEqual(geom["path_indices"].shape, (8, 3))
        self.assertEqual(geom["legal_paths"], list(LEGAL_PATHS))
        self.assertTrue(np.allclose(geom["dist_matrix"], geom["dist_matrix"].T))
        self.assertAlmostEqual(geom["dist_matrix"][0, 1], 1.0, places=7)
        self.assertAlmostEqual(geom["dist_matrix"][0, 2], 1.0, places=7)
        np.testing.assert_array_equal(geom["path_indices"][0], np.array([0, 2, 6]))

    def test_endpoint_observation_noise_formula_constraints(self) -> None:
        self.assertEqual(SIGMA_MAX_CAP, 300.0)
        eta_obs, lambda_frac_obs = sigma0_sigma_max_to_eta_lambda_frac(0.2, 2.5)
        sigma0_obs, sigma_max_obs = endpoint_sigma0_sigma_max(eta_obs, lambda_frac_obs)
        self.assertAlmostEqual(sigma0_obs, 0.2)
        self.assertAlmostEqual(sigma_max_obs, 2.5)

        dist_matrix = self.geom["dist_matrix"]
        noise_sq = obs_noise_sq(1, dist_matrix, eta_obs, lambda_frac_obs)
        self.assertAlmostEqual(float(np.sqrt(noise_sq[0])), 0.2)

        max_pairs = np.argwhere(np.isclose(dist_matrix, float(np.max(dist_matrix))))
        fixation_node, target_node = next(
            (int(row), int(col)) for row, col in max_pairs if int(col) > 0
        )
        max_noise_sq = obs_noise_sq(fixation_node, dist_matrix, eta_obs, lambda_frac_obs)
        self.assertAlmostEqual(float(np.sqrt(max_noise_sq[target_node - 1])), 2.5)

        flat_eta, flat_frac = sigma0_sigma_max_to_eta_lambda_frac(0.7, 0.7)
        flat_sigma = np.sqrt(obs_noise_sq(3, dist_matrix, flat_eta, flat_frac))
        np.testing.assert_allclose(flat_sigma, np.full(14, 0.7, dtype=np.float64))

        cap_eta, cap_frac = sigma0_sigma_max_to_eta_lambda_frac(0.2, SIGMA_MAX_CAP)
        cap_noise_sq = obs_noise_sq(fixation_node, dist_matrix, cap_eta, cap_frac)
        self.assertAlmostEqual(float(np.sqrt(cap_noise_sq[target_node - 1])), SIGMA_MAX_CAP)

        sorted_idx = np.argsort(dist_matrix[3, 1:15])
        sorted_sigma = np.sqrt(obs_noise_sq(3, dist_matrix, eta_obs, lambda_frac_obs))[sorted_idx]
        self.assertTrue(np.all(np.diff(sorted_sigma) >= -1e-12))

    def test_uncertainty_weight_bounds_are_expanded(self) -> None:
        self.assertEqual(EXPLORE_BOUNDS_BASE["beta_u"], (-200.0, 200.0))
        self.assertEqual(CHOICE_BOUNDS["beta_choice_u"], (-200.0, 200.0))

    def test_expanded_main_bounds_do_not_change_default_optimizer_bounds(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "fixed_beta_u": 70.0,
                "forgetting": True,
                "enabled_biases": ("switch", "class", "tree"),
            }
        )
        default_bounds = exploration_optimizer_bounds(spec)
        expanded_bounds = exploration_optimizer_bounds(spec, "expanded_main")

        self.assertAlmostEqual(
            default_bounds["log_sigma_min_obs_init"][0],
            float(np.log(0.005)),
        )
        self.assertAlmostEqual(
            expanded_bounds["log_sigma_min_obs_init"][0],
            float(np.log(0.0005)),
        )
        self.assertEqual(default_bounds["gamma_obs"], (1.0, 2.0))
        self.assertEqual(expanded_bounds["gamma_obs"], (0.01, 5.0))
        self.assertEqual(default_bounds["beta_switch"], (-3.0, 3.0))
        self.assertEqual(expanded_bounds["beta_switch"], (-10.0, 10.0))
        self.assertNotIn("beta_side", expanded_bounds)
        expanded_params = get_default_explore_params(spec)
        expanded_params["log_sigma_min_obs_init"] = float(np.log(0.0005))
        expanded_params["log_sigma_min_obs_explore"] = float(np.log(0.0005))
        self.assertAlmostEqual(
            get_update_params(expanded_params, "init", spec)[0],
            float(np.log(0.0005)),
        )
        with self.assertRaisesRegex(ValueError, "bound preset"):
            exploration_optimizer_bounds(spec, "unknown")

    def test_expanded_single_bias4_bounds_only_expand_selected_biases(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "fixed_gamma_obs": 1.0,
                "enabled_biases": ("switch", "class", "tree"),
            }
        )
        default_bounds = exploration_optimizer_bounds(spec)
        expanded = exploration_optimizer_bounds(spec, "expanded_single_bias4")
        self.assertEqual(expanded["beta_switch"], (-10.0, 10.0))
        for key in ("beta_class1", "beta_class2", "beta_class3"):
            self.assertEqual(expanded[key], (-10.0, 10.0))
        for key in ("log_sigma_min_obs", "sigma_max_frac_obs", "beta_v", "beta_u", "beta_d", "beta_tree"):
            self.assertEqual(expanded[key], default_bounds[key])
        self.assertNotIn("gamma_obs", expanded)

    def test_wide_noise_single_bias4_expands_noise_and_bias_bounds(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "fixed_gamma_obs": 1.0,
                "sigma_max_cap": 200.0,
                "enabled_biases": ("switch", "class", "tree"),
            }
        )
        bounds = exploration_optimizer_bounds(spec, "wide_noise_single_bias4")
        self.assertAlmostEqual(bounds["log_sigma_min_obs"][0], np.log(0.0001))
        self.assertEqual(bounds["log_sigma_min_obs"][1], np.log(10.0))
        self.assertEqual(bounds["sigma_max_frac_obs"], (0.0, 1.0))
        self.assertEqual(bounds["beta_switch"], (-10.0, 10.0))
        for key in ("beta_class1", "beta_class2", "beta_class3"):
            self.assertEqual(bounds[key], (-10.0, 10.0))
        self.assertNotIn("gamma_obs", bounds)

    def test_forgetting_natural_parameter_endpoints(self) -> None:
        mu = np.linspace(1.0, 6.0, 14, dtype=np.float64)
        sigma = np.linspace(0.5, 2.0, 14, dtype=np.float64)
        retained_mu, retained_sigma = forget_unfixated_beliefs(
            mu, sigma, 4, 3.5, 5.0, 1.0
        )
        np.testing.assert_array_equal(retained_mu, mu)
        np.testing.assert_array_equal(retained_sigma, sigma)

        reset_mu, reset_sigma = forget_unfixated_beliefs(
            mu, sigma, 4, 3.5, 5.0, 0.0
        )
        self.assertEqual(reset_mu[3], mu[3])
        self.assertEqual(reset_sigma[3], sigma[3])
        np.testing.assert_array_equal(np.delete(reset_mu, 3), np.full(13, 3.5))
        np.testing.assert_array_equal(np.delete(reset_sigma, 3), np.full(13, 5.0))

        middle_mu, middle_sigma = forget_unfixated_beliefs(
            mu, sigma, 4, 3.5, 5.0, 0.4
        )
        self.assertEqual(middle_mu[3], mu[3])
        self.assertEqual(middle_sigma[3], sigma[3])
        self.assertTrue(np.all(np.isfinite(middle_mu)))
        self.assertTrue(np.all((np.delete(middle_sigma, 3) > np.delete(sigma, 3))))
        self.assertTrue(np.all((np.delete(middle_sigma, 3) < 5.0)))

    def test_additive_power_observation_noise_formula_constraints(self) -> None:
        self.assertEqual(DESCRIPTIVE_SIGMA_MAX_CAP, 30.0)
        log_min, max_frac = sigma_min_max_to_log_fraction(
            0.2, 2.5, DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        sigma_min, sigma_max = sigma_min_max_from_log_fraction(
            log_min, max_frac, DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        self.assertAlmostEqual(sigma_min, 0.2)
        self.assertAlmostEqual(sigma_max, 2.5)

        dist_matrix = self.geom["dist_matrix"]
        local_noise = additive_power_obs_noise_sq(
            1, dist_matrix, log_min, max_frac, 1.5, DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        self.assertAlmostEqual(float(np.sqrt(local_noise[0])), 0.2)

        max_pairs = np.argwhere(np.isclose(dist_matrix, float(np.max(dist_matrix))))
        fixation_node, target_node = next(
            (int(row), int(col)) for row, col in max_pairs if int(col) > 0
        )
        max_noise = additive_power_obs_noise_sq(
            fixation_node,
            dist_matrix,
            log_min,
            max_frac,
            1.5,
            DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        self.assertAlmostEqual(float(np.sqrt(max_noise[target_node - 1])), 2.5)

        flat_log_min, flat_max_frac = sigma_min_max_to_log_fraction(
            0.7, 0.7, DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        flat_sigma = np.sqrt(
            additive_power_obs_noise_sq(
                3,
                dist_matrix,
                flat_log_min,
                flat_max_frac,
                2.0,
                DESCRIPTIVE_SIGMA_MAX_CAP,
            )
        )
        np.testing.assert_allclose(flat_sigma, np.full(14, 0.7, dtype=np.float64))

    def test_endpoint_parameter_conversion_validation(self) -> None:
        eta_obs, lambda_frac_obs = sigma0_sigma_max_to_eta_lambda_frac(0.25, 3.0)
        sigma0_obs, sigma_max_obs = endpoint_sigma0_sigma_max(eta_obs, lambda_frac_obs)
        self.assertAlmostEqual(sigma0_obs, 0.25)
        self.assertAlmostEqual(sigma_max_obs, 3.0)

        invalid_inputs = [
            (0.0, 1.0),
            (-0.1, 1.0),
            (11.0, 11.0),
            (1.0, 0.5),
            (1.0, SIGMA_MAX_CAP + 1.0),
        ]
        for sigma0_obs, sigma_max_obs in invalid_inputs:
            with self.subTest(sigma0=sigma0_obs, sigma_max=sigma_max_obs):
                with self.assertRaises(ValueError):
                    sigma0_sigma_max_to_eta_lambda_frac(sigma0_obs, sigma_max_obs)

    def test_model_spec_normalization_and_suffix(self) -> None:
        self.assertEqual(VALID_NORMALIZATION_MODES, {"raw", "stepwise_zscore"})
        with self.assertRaises(ValueError):
            normalize_model_spec({"normalization": "unsupported"})

        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "enabled_biases": "class,side,side",
            }
        )
        self.assertEqual(spec["update_mode"], "single")
        self.assertEqual(spec["initialization_mode"], "center_observation")
        self.assertEqual(spec["first_fixation_mode"], "predict")
        self.assertEqual(spec["normalization"], "raw")
        self.assertEqual(spec["enabled_biases"], ("side", "class"))
        self.assertEqual(spec["sigma_prior_mode"], "learn")
        self.assertEqual(spec["sigma_prior_value"], 10.0)
        self.assertNotIn("observation_mode", spec)
        self.assertEqual(
            model_spec_suffix(spec),
            "upd-single_norm-raw_bias-side-class_noise-additive-power",
        )

        fixed_spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "enabled_biases": ("side",),
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 3.5,
            }
        )
        self.assertEqual(
            model_spec_suffix(fixed_spec),
            "spf-3.5-upd-single_norm-raw_bias-side_noise-additive-power",
        )
        cap_spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_max_cap": 60.0,
            }
        )
        self.assertEqual(cap_spec["sigma_max_cap"], 60.0)
        self.assertIn("_sigcap-60.0", model_spec_suffix(cap_spec))
        cap_defaults = get_default_explore_params(cap_spec)
        sigma_min, sigma_max = sigma_min_max_from_log_fraction(
            cap_defaults["log_sigma_min_obs"],
            cap_defaults["sigma_max_frac_obs"],
            cap_spec["sigma_max_cap"],
        )
        self.assertAlmostEqual(sigma_min, 0.2)
        self.assertAlmostEqual(sigma_max, 2.5)
        self.assertNotIn("sigma_max_cap", normalize_model_spec({}))
        self.assertEqual(
            normalize_model_spec({"sigma_max_cap": 3200.0})["sigma_max_cap"],
            3200.0,
        )
        for invalid_cap in (10.0, 3200.01, np.nan):
            with self.subTest(sigma_max_cap=invalid_cap):
                with self.assertRaisesRegex(ValueError, "sigma_max_cap"):
                    normalize_model_spec({"sigma_max_cap": invalid_cap})
        sampled_spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "enabled_biases": ("side",),
                "observation_mode": "sampled_mean",
                "observation_samples": 5,
                "observation_seed": 17,
            }
        )
        self.assertEqual(sampled_spec["observation_mode"], "sampled_mean")
        self.assertEqual(sampled_spec["observation_samples"], 5)
        self.assertEqual(sampled_spec["observation_seed"], 17)
        self.assertEqual(
            model_spec_suffix(sampled_spec),
            "upd-single_norm-raw_bias-side_noise-additive-power_obs-sampled_mean-n5-seed17",
        )
        with self.assertRaises(ValueError):
            normalize_model_spec({"observation_mode": "sampled_mean", "observation_samples": 0})

        conditioned = normalize_model_spec(
            {
                "update_mode": "single",
                "initialization_mode": "prior_only",
                "first_fixation_mode": "condition",
                "normalization": "raw",
            }
        )
        self.assertIn("init-prior-only_first-condition", model_spec_suffix(conditioned))
        for update_mode in ("init_sigma", "separate"):
            with self.subTest(update_mode=update_mode):
                with self.assertRaisesRegex(ValueError, "requires update_mode='single'"):
                    normalize_model_spec(
                        {"update_mode": update_mode, "initialization_mode": "prior_only"}
                    )

    def test_dynamic_explore_keys_follow_model_spec(self) -> None:
        default_keys = get_explore_keys(DEFAULT_MODEL_SPEC)
        self.assertEqual(default_keys[0], "sigma_prior")
        self.assertIn("log_sigma_min_obs_init", default_keys)
        self.assertIn("sigma_max_frac_obs_init", default_keys)
        self.assertIn("gamma_obs", default_keys)
        self.assertIn("beta_switch", default_keys)

        single_keys = get_explore_keys(
            {"update_mode": "single", "enabled_biases": ("side",)}
        )
        self.assertEqual(
            single_keys,
            [
                "sigma_prior",
                "log_sigma_min_obs",
                "sigma_max_frac_obs",
                "gamma_obs",
                "beta_v",
                "beta_u",
                "beta_d",
                "beta_side",
            ],
        )

        fixed_keys = get_explore_keys(
            {
                "update_mode": "single",
                "enabled_biases": ("side",),
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 4.0,
            }
        )
        self.assertNotIn("sigma_prior", fixed_keys)
        self.assertEqual(fixed_keys[0], "log_sigma_min_obs")

        init_sigma_defaults = get_default_explore_params(
            {"update_mode": "init_sigma", "enabled_biases": ()}
        )
        self.assertIn("sigma_max_frac_obs", init_sigma_defaults)
        self.assertNotIn("sigma_max_frac_obs_init", init_sigma_defaults)
        self.assertEqual(init_sigma_defaults["sigma_prior"], 10.0)

        fixed_beta_forgetting_spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "fixed_beta_u": 70.0,
                "forgetting": True,
            }
        )
        fixed_beta_keys = get_explore_keys(fixed_beta_forgetting_spec)
        self.assertNotIn("beta_u", fixed_beta_keys)
        self.assertIn("retention", fixed_beta_keys)
        fixed_beta_defaults = get_default_explore_params(fixed_beta_forgetting_spec)
        self.assertEqual(fixed_beta_defaults["beta_u"], 70.0)
        self.assertEqual(fixed_beta_defaults["retention"], 0.9)
        suffix = model_spec_suffix(fixed_beta_forgetting_spec)
        self.assertIn("_betau-70.0_forget", suffix)
        self.assertNotIn("__", suffix)
        for invalid_beta_u in (np.nan, -201.0, 201.0):
            with self.subTest(fixed_beta_u=invalid_beta_u):
                with self.assertRaisesRegex(ValueError, "fixed_beta_u"):
                    normalize_model_spec({"fixed_beta_u": invalid_beta_u})

        fixed_gamma_spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "fixed_gamma_obs": 1.0,
            }
        )
        self.assertEqual(fixed_gamma_spec["fixed_gamma_obs"], 1.0)
        self.assertNotIn("gamma_obs", get_explore_keys(fixed_gamma_spec))
        self.assertEqual(get_default_explore_params(fixed_gamma_spec)["gamma_obs"], 1.0)
        self.assertIn("_gamma-1.0", model_spec_suffix(fixed_gamma_spec))
        for invalid_gamma in (np.nan, 0.0, 5.01):
            with self.subTest(fixed_gamma_obs=invalid_gamma):
                with self.assertRaisesRegex(ValueError, "fixed_gamma_obs"):
                    normalize_model_spec({"fixed_gamma_obs": invalid_gamma})

        free_gamma_spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
            }
        )
        fixed_gamma_spec = normalize_model_spec(
            {**free_gamma_spec, "fixed_gamma_obs": 1.0}
        )
        free_gamma_params = get_default_explore_params(free_gamma_spec)
        free_gamma_params["gamma_obs"] = 1.0
        self.assertAlmostEqual(
            negll_exploration(free_gamma_params, [self.trial], self.geom, free_gamma_spec),
            negll_exploration(
                get_default_explore_params(fixed_gamma_spec),
                [self.trial],
                self.geom,
                fixed_gamma_spec,
            ),
            places=12,
        )

        for valid_gamma in (0.01, 0.99, 2.01, 5.0):
            with self.subTest(gamma=valid_gamma):
                returned = get_update_params(
                    {**get_default_explore_params(), "gamma_obs": valid_gamma},
                    "explore",
                )
                self.assertEqual(returned[2], valid_gamma)

        for invalid_gamma in (0.0, 5.01, np.nan):
            with self.subTest(gamma=invalid_gamma):
                with self.assertRaisesRegex(ValueError, "gamma_obs"):
                    get_update_params(
                        {**get_default_explore_params(), "gamma_obs": invalid_gamma},
                        "explore",
                    )

    def test_bayesian_update_reduces_uncertainty(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        mu_new, sigma_new = bayesian_update(
            mu=mu,
            sigma=sigma,
            fixation_node=1,
            node_rewards=self.node_rewards,
            dist_matrix=self.geom["dist_matrix"],
            eta_obs=_ETA_EXPLORE,
            lambda_frac_obs=_LAMBDA_FRAC_EXPLORE,
        )
        self.assertEqual(mu_new.shape, (14,))
        self.assertEqual(sigma_new.shape, (14,))
        self.assertTrue(np.all(sigma_new < sigma))
        self.assertLess(abs(mu_new[0] - self.node_rewards[0]), abs(mu[0] - self.node_rewards[0]))

    def test_bayesian_update_uses_mean_observation_variance(self) -> None:
        mu = np.full(14, 3.5, dtype=np.float64)
        sigma = np.full(14, 2.0, dtype=np.float64)
        kwargs = {
            "fixation_node": 1,
            "node_rewards": self.node_rewards,
            "dist_matrix": self.geom["dist_matrix"],
            "eta_obs": _ETA_EXPLORE,
            "lambda_frac_obs": _LAMBDA_FRAC_EXPLORE,
        }
        _, sigma_single = bayesian_update(mu, sigma, **kwargs)
        mu_mean, sigma_mean = bayesian_update(
            mu,
            sigma,
            observation_samples=4,
            **kwargs,
        )

        single_noise_sq = obs_noise_sq(
            kwargs["fixation_node"],
            kwargs["dist_matrix"],
            kwargs["eta_obs"],
            kwargs["lambda_frac_obs"],
        )
        effective_noise_sq = single_noise_sq / 4.0
        prior_sq = np.square(sigma)
        expected_var = 1.0 / (1.0 / prior_sq + 1.0 / effective_noise_sq)
        expected_mu = expected_var * (
            mu / prior_sq + self.node_rewards / effective_noise_sq
        )

        np.testing.assert_allclose(np.square(sigma_mean), expected_var, atol=1e-14, rtol=1e-12)
        np.testing.assert_allclose(mu_mean, expected_mu, atol=1e-14, rtol=1e-12)
        self.assertTrue(np.all(sigma_mean < sigma_single))
        with self.assertRaisesRegex(ValueError, "observation_samples must be >= 1"):
            bayesian_update(mu, sigma, observation_samples=0, **kwargs)

    def test_path_stats_and_fixation_probabilities(self) -> None:
        mu = np.linspace(1.0, 14.0, 14, dtype=np.float64)
        sigma = np.linspace(0.5, 1.8, 14, dtype=np.float64)
        mu_path, sigma_path = compute_path_stats(mu, sigma, self.geom["path_indices"])
        prob = fixation_prob(
            mu=mu,
            sigma=sigma,
            current_fixation=0,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=EXPLORE_PARAMS["beta_v"],
            beta_u=EXPLORE_PARAMS["beta_u"],
            beta_d=EXPLORE_PARAMS["beta_d"],
            beta_side=EXPLORE_PARAMS["beta_side"],
            beta_switch=EXPLORE_PARAMS["beta_switch"],
            beta_class1=EXPLORE_PARAMS["beta_class1"],
            beta_class2=EXPLORE_PARAMS["beta_class2"],
            beta_class3=EXPLORE_PARAMS["beta_class3"],
        )
        self.assertEqual(mu_path.shape, (8,))
        self.assertEqual(sigma_path.shape, (8,))
        self.assertEqual(prob.shape, (14,))
        self.assertAlmostEqual(float(prob.sum()), 1.0, places=12)

    def test_switch_side_bias_changes_candidate_preference(self) -> None:
        mu = np.zeros(14, dtype=np.float64)
        sigma = np.ones(14, dtype=np.float64)
        no_switch = fixation_prob(
            mu=mu,
            sigma=sigma,
            current_fixation=1,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=0.0,
            beta_u=0.0,
            beta_d=0.0,
            beta_side=0.0,
            beta_switch=0.0,
            beta_class1=0.0,
            beta_class2=0.0,
            beta_class3=0.0,
        )
        prefer_switch = fixation_prob(
            mu=mu,
            sigma=sigma,
            current_fixation=1,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=0.0,
            beta_u=0.0,
            beta_d=0.0,
            beta_side=0.0,
            beta_switch=2.0,
            beta_class1=0.0,
            beta_class2=0.0,
            beta_class3=0.0,
        )
        left_indices = np.array([0, 2, 3, 6, 7, 8, 9], dtype=np.int64)
        left_sum_no_switch = float(np.sum(no_switch[left_indices]))
        left_sum_prefer_switch = float(np.sum(prefer_switch[left_indices]))
        self.assertLess(left_sum_prefer_switch, left_sum_no_switch)

    def test_fixation_prob_is_affine_invariant_for_mu_and_sigma(self) -> None:
        mu = np.linspace(1.0, 14.0, 14, dtype=np.float64)
        sigma = np.linspace(0.5, 1.8, 14, dtype=np.float64)
        base_prob = fixation_prob(
            mu=mu,
            sigma=sigma,
            current_fixation=0,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=0.7,
            beta_u=-0.4,
            beta_d=0.2,
            beta_side=0.0,
            beta_switch=0.0,
            beta_class1=0.0,
            beta_class2=0.0,
            beta_class3=0.0,
        )
        transformed_prob = fixation_prob(
            mu=7.0 + 3.0 * mu,
            sigma=11.0 + 2.0 * sigma,
            current_fixation=0,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=0.7,
            beta_u=-0.4,
            beta_d=0.2,
            beta_side=0.0,
            beta_switch=0.0,
            beta_class1=0.0,
            beta_class2=0.0,
            beta_class3=0.0,
        )
        np.testing.assert_allclose(base_prob, transformed_prob, atol=1e-12, rtol=0.0)

    def test_run_trial_forward_handles_empty_and_nonempty_sequences(self) -> None:
        nonempty_trials = run_trials_forward(
            EXPLORE_PARAMS,
            [{"trial_id": 0, "node_rewards": self.node_rewards, "fixation_seq": [1, 3], "chosen_path": ()}],
            self.geom,
        )
        nonempty = nonempty_trials[0]
        empty_trials = run_trials_forward(
            EXPLORE_PARAMS,
            [{"trial_id": 0, "node_rewards": self.node_rewards, "fixation_seq": [], "chosen_path": ()}],
            self.geom,
        )
        empty = empty_trials[0]
        self.assertEqual(nonempty["mu_traj"].shape, (3, 14))
        self.assertEqual(nonempty["mu_path_traj"].shape, (3, 8))
        self.assertEqual(len(nonempty["fix_prob_seq"]), 2)
        self.assertEqual(empty["mu_traj"].shape, (1, 14))
        self.assertEqual(len(empty["fix_prob_seq"]), 0)

    def test_conditioned_first_fixation_updates_belief_but_is_not_scored(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "initialization_mode": "prior_only",
                "first_fixation_mode": "condition",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
            }
        )
        params = {**EXPLORE_FIXED_PARAMS, **get_default_explore_params(spec)}
        trajectory = run_trials_forward(params, [self.trial], self.geom, spec)[0]

        self.assertEqual(trajectory["prediction_state_offset"], 1)
        self.assertEqual(len(trajectory["fix_prob_seq"]), 2)
        np.testing.assert_allclose(trajectory["mu_traj"][0], np.full(14, 3.5))
        np.testing.assert_allclose(trajectory["sigma_traj"][0], np.full(14, 5.0))
        self.assertFalse(np.array_equal(trajectory["mu_traj"][1], trajectory["mu_traj"][0]))

        replay_nll = -sum(
            np.log(prob[node - 1])
            for prob, node in zip(
                trajectory["fix_prob_seq"], self.trial["fixation_seq"][1:], strict=True
            )
        )
        kernel_nll = negll_exploration(params, [self.trial], self.geom, spec)
        self.assertAlmostEqual(kernel_nll, replay_nll, places=10)

        one_fixation_trial = {**self.trial, "fixation_seq": [1]}
        self.assertEqual(negll_exploration(params, [one_fixation_trial], self.geom, spec), 0.0)

    def test_forgetting_conditioned_replay_matches_numba_and_nests_no_forgetting(self) -> None:
        base_spec_values = {
            "update_mode": "separate",
            "initialization_mode": "center_observation",
            "first_fixation_mode": "condition",
            "normalization": "raw",
            "sigma_prior_mode": "fixed",
            "sigma_prior_value": 5.0,
            "fixed_beta_u": 70.0,
        }
        no_forgetting_spec = normalize_model_spec(base_spec_values)
        forgetting_spec = normalize_model_spec({**base_spec_values, "forgetting": True})
        no_forgetting_params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(no_forgetting_spec),
        }
        forgetting_params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(forgetting_spec),
            "retention": 0.6,
        }

        no_forgetting_traj = run_trials_forward(
            no_forgetting_params, [self.trial], self.geom, no_forgetting_spec
        )[0]
        forgetting_traj = run_trials_forward(
            forgetting_params, [self.trial], self.geom, forgetting_spec
        )[0]
        np.testing.assert_array_equal(
            forgetting_traj["sigma_traj"][0], no_forgetting_traj["sigma_traj"][0]
        )
        replay_nll = -sum(
            np.log(prob[node - 1])
            for prob, node in zip(
                forgetting_traj["fix_prob_seq"],
                self.trial["fixation_seq"][1:],
                strict=True,
            )
        )
        kernel_nll = negll_exploration(
            forgetting_params, [self.trial], self.geom, forgetting_spec
        )
        self.assertAlmostEqual(kernel_nll, replay_nll, places=10)

        nested_params = {**forgetting_params, "retention": 1.0}
        nested_traj = run_trials_forward(
            nested_params, [self.trial], self.geom, forgetting_spec
        )[0]
        for key in ("mu_traj", "sigma_traj", "fix_prob_seq"):
            np.testing.assert_array_equal(nested_traj[key], no_forgetting_traj[key])
        self.assertEqual(
            negll_exploration(nested_params, [self.trial], self.geom, forgetting_spec),
            negll_exploration(
                no_forgetting_params, [self.trial], self.geom, no_forgetting_spec
            ),
        )

    def test_focal_lookahead_closed_form_matches_monte_carlo_and_is_pure(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "forgetting": True,
                "exploration_policy": "lookahead_focal",
            }
        )
        params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(spec),
            "retention": 0.63,
        }
        mu = np.linspace(2.1, 5.8, 14, dtype=np.float64)
        sigma = np.linspace(0.7, 2.4, 14, dtype=np.float64)
        mu_before = mu.copy()
        sigma_before = sigma.copy()
        q_values = focal_lookahead_q_values(mu, sigma, self.geom, params, spec)
        np.testing.assert_array_equal(mu, mu_before)
        np.testing.assert_array_equal(sigma, sigma_before)

        candidate_idx = 4
        fixation_node = candidate_idx + 1
        forgotten_mu, _ = forget_unfixated_beliefs(
            mu,
            sigma,
            fixation_node,
            params["mu_prior"],
            params["sigma_prior"],
            params["retention"],
        )
        update_params = get_update_params(params, "explore", spec)
        noise_sq = _observation_noise_sq(
            fixation_node,
            self.geom["dist_matrix"],
            update_params,
        )
        prior_sq = sigma[candidate_idx] ** 2
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / noise_sq[candidate_idx])
        posterior_mean_std = np.sqrt(prior_sq - posterior_sq)
        rng = np.random.default_rng(20260719)
        posterior_means = rng.normal(
            mu[candidate_idx], posterior_mean_std, size=500_000
        )
        temporary_mu = np.repeat(forgotten_mu[None, :], posterior_means.size, axis=0)
        temporary_mu[:, candidate_idx] = posterior_means
        path_values = temporary_mu[:, self.geom["path_indices"]].sum(axis=2)
        monte_carlo_q = float(np.mean(np.max(path_values, axis=1)))
        self.assertAlmostEqual(q_values[candidate_idx], monte_carlo_q, delta=0.005)

    def test_mvn_path_confidence_matches_large_monte_carlo(self) -> None:
        mu = np.linspace(2.0, 5.2, 14, dtype=np.float64)
        sigma = np.linspace(0.4, 1.7, 14, dtype=np.float64)
        mvn_probabilities = path_optimal_probabilities_mvn(
            mu,
            sigma,
            self.geom["path_indices"],
        )
        self.assertAlmostEqual(float(np.sum(mvn_probabilities)), 1.0, places=6)
        self.assertAlmostEqual(
            path_selection_confidence_mvn(mu, sigma, self.geom["path_indices"]),
            float(np.max(mvn_probabilities)),
            delta=1e-5,
        )

        rng = np.random.default_rng(42)
        samples = rng.normal(mu, sigma, size=(300_000, 14))
        path_values = samples[:, self.geom["path_indices"]].sum(axis=2)
        winners = np.argmax(path_values, axis=1)
        monte_carlo = (
            np.bincount(winners, minlength=8).astype(np.float64)
            / float(winners.size)
        )
        np.testing.assert_allclose(mvn_probabilities, monte_carlo, atol=0.004)

    def test_mvn_confidence_lookahead_uses_distinct_suffix(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_method": "mvn_cdf",
                "lookahead_quadrature_order": 5,
            }
        )
        suffix = model_spec_suffix(spec)
        self.assertIn("q-confidence-mvn-gh5", suffix)
        self.assertNotIn("q-confidence-k", suffix)
        params = {**EXPLORE_FIXED_PARAMS, **get_default_explore_params(spec)}
        mu = np.linspace(2.0, 5.5, 14, dtype=np.float64)
        sigma = np.linspace(0.8, 2.1, 14, dtype=np.float64)
        q_values = focal_lookahead_confidence_q_values(
            mu,
            sigma,
            self.geom,
            params,
            spec,
        )
        self.assertTrue(np.all(np.isfinite(q_values)))
        self.assertTrue(np.all(q_values >= 0.0))
        self.assertTrue(np.all(q_values <= 1.0))

    def test_pairwise_confidence_matches_pairwise_margins(self) -> None:
        mu = np.linspace(1.0, 6.0, 14, dtype=np.float64)
        sigma = np.linspace(0.6, 1.8, 14, dtype=np.float64)
        scores = path_pairwise_dominance_scores(mu, sigma, self.geom["path_indices"])
        self.assertEqual(scores.shape, (8,))
        self.assertTrue(np.all(np.isfinite(scores)))
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))
        self.assertAlmostEqual(
            path_selection_confidence_pairwise(mu, sigma, self.geom["path_indices"]),
            float(np.max(scores)),
        )

        rng = np.random.default_rng(42)
        samples = rng.normal(mu, sigma, size=(300_000, 14))
        path_values = samples[:, self.geom["path_indices"]].sum(axis=2)
        monte_carlo_scores = np.empty(8, dtype=np.float64)
        for path_idx in range(8):
            wins = 0.0
            for other_idx in range(8):
                if other_idx == path_idx:
                    continue
                wins += float(
                    np.mean(path_values[:, path_idx] > path_values[:, other_idx])
                )
            monte_carlo_scores[path_idx] = wins / 7.0
        np.testing.assert_allclose(scores, monte_carlo_scores, atol=0.004)

    def test_pairwise_confidence_lookahead_uses_distinct_suffix(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_method": "pairwise_closed",
                "lookahead_quadrature_order": 5,
            }
        )
        suffix = model_spec_suffix(spec)
        self.assertIn("q-confidence-pairwise-gh5", suffix)
        self.assertNotIn("q-confidence-k", suffix)
        params = {**EXPLORE_FIXED_PARAMS, **get_default_explore_params(spec)}
        mu = np.linspace(2.0, 5.5, 14, dtype=np.float64)
        sigma = np.linspace(0.8, 2.1, 14, dtype=np.float64)
        q_values = focal_lookahead_confidence_q_values(
            mu,
            sigma,
            self.geom,
            params,
            spec,
        )
        self.assertTrue(np.all(np.isfinite(q_values)))
        self.assertTrue(np.all(q_values >= 0.0))
        self.assertTrue(np.all(q_values <= 1.0))

    def test_qmc_diff_path_confidence_matches_direct_difference_sampling(self) -> None:
        mu = np.linspace(2.0, 5.2, 14, dtype=np.float64)
        sigma = np.linspace(0.4, 1.7, 14, dtype=np.float64)
        rng = np.random.default_rng(42)
        standard_normal = rng.normal(size=(300_000, 7))
        probabilities = path_optimal_probabilities_qmc_diff(
            mu,
            sigma,
            self.geom["path_indices"],
            standard_normal,
        )
        self.assertEqual(probabilities.shape, (8,))
        self.assertAlmostEqual(float(np.sum(probabilities)), 1.0)
        self.assertAlmostEqual(
            path_selection_confidence_qmc_diff(
                mu,
                sigma,
                self.geom["path_indices"],
                standard_normal,
            ),
            float(np.max(probabilities)),
        )

        node_samples = rng.normal(mu, sigma, size=(300_000, 14))
        path_values = node_samples[:, self.geom["path_indices"]].sum(axis=2)
        winners = np.argmax(path_values, axis=1)
        monte_carlo = (
            np.bincount(winners, minlength=8).astype(np.float64)
            / float(winners.size)
        )
        np.testing.assert_allclose(probabilities, monte_carlo, atol=0.004)

    def test_qmc_diff_confidence_lookahead_uses_distinct_suffix(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_method": "qmc_diff",
                "lookahead_confidence_samples": 64,
                "lookahead_confidence_seed": 731,
                "lookahead_quadrature_order": 5,
            }
        )
        suffix = model_spec_suffix(spec)
        self.assertIn("q-confidence-qmcdiff-k64-gh5-seed731", suffix)
        params = {**EXPLORE_FIXED_PARAMS, **get_default_explore_params(spec)}
        mu = np.linspace(2.0, 5.5, 14, dtype=np.float64)
        sigma = np.linspace(0.8, 2.1, 14, dtype=np.float64)
        q_values = focal_lookahead_confidence_q_values(
            mu,
            sigma,
            self.geom,
            params,
            spec,
        )
        self.assertTrue(np.all(np.isfinite(q_values)))
        self.assertTrue(np.all(q_values >= 0.0))
        self.assertTrue(np.all(q_values <= 1.0))

    def test_qmc_diff_numba_nll_matches_teacher_forced_replay(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_method": "qmc_diff",
                "lookahead_confidence_samples": 64,
                "lookahead_confidence_seed": 731,
                "lookahead_quadrature_order": 5,
            }
        )
        params = {**EXPLORE_FIXED_PARAMS, **get_default_explore_params(spec)}
        keys = get_explore_keys(spec)
        prepared = prepare_exploration_data(
            [self.trial],
            self.geom,
            model_spec=spec,
            param_keys=keys,
        )
        self.assertEqual(prepared["confidence_kernel"], "batch")
        param_array = np.asarray([params[key] for key in keys], dtype=np.float64)
        batch_nll = negll_exploration_batch_numba(param_array, prepared)
        trajectory = run_trials_forward(params, [self.trial], self.geom, spec)[0]
        replay_nll = -sum(
            np.log(prob[node - 1])
            for prob, node in zip(
                trajectory["fix_prob_seq"],
                self.trial["fixation_seq"],
                strict=True,
            )
        )
        self.assertAlmostEqual(batch_nll, replay_nll, places=10)

    def test_focal_confidence_lookahead_definition_and_replay(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "forgetting": True,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_samples": 16,
                "lookahead_confidence_seed": 731,
                "lookahead_quadrature_order": 3,
            }
        )
        self.assertIn("q-confidence-k16-gh3-seed731", model_spec_suffix(spec))
        self.assertEqual(exploration_optimizer_bounds(spec)["beta_q"], (0.0, 50.0))
        with self.assertRaisesRegex(ValueError, "requires"):
            normalize_model_spec(
                {
                    "exploration_policy": "direct",
                    "lookahead_objective": "path_confidence",
                }
            )

        params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(spec),
            "retention": 0.72,
        }
        mu = np.linspace(2.0, 5.5, 14, dtype=np.float64)
        sigma = np.linspace(0.8, 2.1, 14, dtype=np.float64)
        mu_before = mu.copy()
        sigma_before = sigma.copy()
        standard_normal, _, _ = focal_confidence_integration_rule(16, 731, 3)
        pcs = path_optimal_probabilities(
            mu,
            sigma,
            self.geom["path_indices"],
            standard_normal,
        )
        self.assertAlmostEqual(float(np.sum(pcs)), 1.0)
        self.assertAlmostEqual(
            path_selection_confidence(
                mu,
                sigma,
                self.geom["path_indices"],
                standard_normal,
            ),
            float(np.max(pcs)),
        )

        q_values = focal_lookahead_confidence_q_values(
            mu, sigma, self.geom, params, spec
        )
        np.testing.assert_array_equal(mu, mu_before)
        np.testing.assert_array_equal(sigma, sigma_before)
        self.assertTrue(np.all(q_values >= 0.0))
        self.assertTrue(np.all(q_values <= 1.0))
        np.testing.assert_allclose(
            focal_lookahead_q_values(mu, sigma, self.geom, params, spec),
            q_values,
        )

        trajectory = run_trials_forward(params, [self.trial], self.geom, spec)[0]
        replay_nll = -sum(
            np.log(prob[node - 1])
            for prob, node in zip(
                trajectory["fix_prob_seq"], self.trial["fixation_seq"], strict=True
            )
        )
        self.assertAlmostEqual(
            negll_exploration(params, [self.trial], self.geom, spec),
            replay_nll,
            places=10,
        )

    def test_incremental_confidence_kernel_matches_reference_exactly(self) -> None:
        mu = np.linspace(2.0, 5.5, 14, dtype=np.float64)
        sigma = np.linspace(0.8, 2.1, 14, dtype=np.float64)
        path_indices = np.asarray(self.geom["path_indices"], dtype=np.int64)
        path_contains = np.zeros((14, 8), dtype=np.bool_)
        for path_idx, path in enumerate(path_indices):
            path_contains[path, path_idx] = True

        for sample_count in (16, 64):
            for quadrature_order in (3, 5):
                standard_normal, gh_nodes, gh_weights = (
                    focal_confidence_integration_rule(
                        sample_count,
                        731,
                        quadrature_order,
                    )
                )
                for observation_mode, observation_samples in (
                    (_OBS_EXPECTED, 1),
                    (_OBS_SAMPLED_MEAN, 7),
                ):
                    for forgetting, retention in (
                        (False, 1.0),
                        (True, 0.0),
                        (True, 0.63),
                        (True, 1.0),
                    ):
                        with self.subTest(
                            K=sample_count,
                            G=quadrature_order,
                            observation_mode=observation_mode,
                            forgetting=forgetting,
                            retention=retention,
                        ):
                            noise_sq = np.empty((15, 14), dtype=np.float64)
                            for fixation_node in range(15):
                                noise_sq[fixation_node] = additive_power_obs_noise_sq(
                                    fixation_node,
                                    self.geom["dist_matrix"],
                                    _LOG_MIN_EXPLORE,
                                    _MAX_FRAC_EXPLORE,
                                    1.0,
                                    200.0,
                                )
                            reference = np.empty(14, dtype=np.float64)
                            incremental = np.empty(14, dtype=np.float64)
                            _fill_focal_lookahead_confidence_advantages_numba_reference(
                                mu,
                                sigma,
                                noise_sq,
                                path_indices,
                                5.0,
                                retention,
                                forgetting,
                                observation_mode,
                                observation_samples,
                                standard_normal,
                                gh_nodes,
                                gh_weights,
                                np.empty(14, dtype=np.float64),
                                np.empty(14, dtype=np.float64),
                                np.empty(8, dtype=np.int64),
                                reference,
                            )
                            _fill_focal_lookahead_confidence_advantages_numba(
                                mu,
                                sigma,
                                noise_sq,
                                path_indices,
                                path_contains,
                                5.0,
                                retention,
                                forgetting,
                                observation_mode,
                                observation_samples,
                                standard_normal,
                                gh_nodes,
                                gh_weights,
                                np.empty(14, dtype=np.float64),
                                np.empty(14, dtype=np.float64),
                                np.empty((sample_count, 8), dtype=np.float64),
                                np.empty((14, sample_count), dtype=np.float64),
                                np.empty((14, sample_count), dtype=np.float64),
                                np.empty((14, sample_count), dtype=np.int64),
                                np.empty((14, sample_count), dtype=np.int64),
                                np.empty(8, dtype=np.int64),
                                incremental,
                            )
                            np.testing.assert_array_equal(incremental, reference)

    def test_focal_lookahead_parameter_contract_and_replay(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "forgetting": True,
                "exploration_policy": "lookahead_focal",
            }
        )
        keys = get_explore_keys(spec)
        self.assertIn("beta_q", keys)
        self.assertNotIn("beta_v", keys)
        self.assertNotIn("beta_u", keys)
        self.assertIn("policy-lookahead-focal", model_spec_suffix(spec))
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            normalize_model_spec({**spec, "fixed_beta_u": 70.0})

        params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(spec),
            "retention": 0.7,
        }
        trajectory = run_trials_forward(params, [self.trial], self.geom, spec)[0]
        self.assertEqual(len(trajectory["fix_prob_seq"]), len(self.trial["fixation_seq"]))
        replay_nll = -sum(
            np.log(prob[node - 1])
            for prob, node in zip(
                trajectory["fix_prob_seq"], self.trial["fixation_seq"], strict=True
            )
        )
        self.assertAlmostEqual(
            negll_exploration(params, [self.trial], self.geom, spec),
            replay_nll,
            places=10,
        )
        first_prob = exploration_fixation_prob(
            trajectory["mu_traj"][0],
            trajectory["sigma_traj"][0],
            0,
            self.geom,
            params,
            spec,
        )
        np.testing.assert_allclose(first_prob, trajectory["fix_prob_seq"][0], atol=1e-14)

    def test_single_focal_lookahead_python_numba_replay_consistency(self) -> None:
        for forgetting in (False, True):
            with self.subTest(forgetting=forgetting):
                spec = normalize_model_spec(
                    {
                        "update_mode": "single",
                        "normalization": "raw",
                        "sigma_prior_mode": "fixed",
                        "sigma_prior_value": 5.0,
                        "forgetting": forgetting,
                        "exploration_policy": "lookahead_focal",
                    }
                )
                params = {
                    **EXPLORE_FIXED_PARAMS,
                    **get_default_explore_params(spec),
                }
                if forgetting:
                    params["retention"] = 0.68
                keys = get_explore_keys(spec)
                self.assertIn("log_sigma_min_obs", keys)
                self.assertIn("sigma_max_frac_obs", keys)
                self.assertIn("beta_q", keys)
                self.assertNotIn("beta_v", keys)
                self.assertNotIn("beta_u", keys)

                trajectory = run_trials_forward(
                    params, [self.trial], self.geom, spec
                )[0]
                replay_nll = -sum(
                    np.log(prob[node - 1])
                    for prob, node in zip(
                        trajectory["fix_prob_seq"],
                        self.trial["fixation_seq"],
                        strict=True,
                    )
                )
                self.assertAlmostEqual(
                    negll_exploration(params, [self.trial], self.geom, spec),
                    replay_nll,
                    places=10,
                )

    def test_focal_lookahead_simulation_updates_only_sampled_fixation(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "forgetting": True,
                "exploration_policy": "lookahead_focal",
            }
        )
        params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(spec),
            "retention": 0.75,
        }
        forced_prob = np.zeros(14, dtype=np.float64)
        forced_prob[6] = 1.0
        with patch(
            "uncertainty.model.descriptive.simulation.exploration_fixation_prob",
            return_value=forced_prob,
        ), patch(
            "uncertainty.model.descriptive.simulation.bayesian_update_from_noise_sq",
            wraps=bayesian_update_from_noise_sq,
        ) as update_mock:
            simulated = simulate_trial(
                explore_params=params,
                stop_params={"theta_stop": 1e6, "beta_s": 1.0},
                choice_params=CHOICE_PARAMS,
                node_rewards=self.node_rewards,
                geom=self.geom,
                model_spec=spec,
                max_steps=1,
                rng=np.random.default_rng(77),
            )
        self.assertEqual(simulated["fixation_seq"], [7])
        self.assertEqual(update_mock.call_count, 1)

    def test_prior_only_initial_belief_does_not_use_rewards(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "initialization_mode": "prior_only",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
            }
        )
        params = {**EXPLORE_FIXED_PARAMS, **get_default_explore_params(spec)}
        first = init_belief(self.node_rewards, self.geom["dist_matrix"], params, spec)
        second = init_belief(
            self.node_rewards[::-1].copy(), self.geom["dist_matrix"], params, spec
        )
        np.testing.assert_array_equal(first[0], np.full(14, 3.5))
        np.testing.assert_array_equal(first[1], np.full(14, 5.0))
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_compute_d_seq_and_serialization(self) -> None:
        trajs = run_trials_forward(
            EXPLORE_PARAMS,
            [{"trial_id": 0, "node_rewards": self.node_rewards, "fixation_seq": [1, 3, 8], "chosen_path": ()}],
            self.geom,
        )
        traj = trajs[0]
        d_seq = compute_D_seq(traj["mu_path_traj"], traj["sigma_path_traj"])
        self.assertEqual(d_seq.shape, (4,))
        self.assertTrue(np.all(np.isfinite(d_seq)))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "beliefs.joblib"
            save_belief_trajs([traj], str(path))
            loaded = load_belief_trajs(str(path))
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["trial_id"], 0)
            np.testing.assert_allclose(loaded[0]["mu_traj"], traj["mu_traj"])
            np.testing.assert_allclose(loaded[0]["sigma_path_traj"], traj["sigma_path_traj"])

    def test_losses_are_finite(self) -> None:
        explore_negll = negll_exploration(EXPLORE_PARAMS, [self.trial], self.geom)
        belief_trajs = run_trials_forward(
            EXPLORE_PARAMS,
            [{"trial_id": self.trial["trial_id"], "node_rewards": self.node_rewards, "fixation_seq": self.trial["fixation_seq"], "chosen_path": self.trial["chosen_path"]}],
            self.geom,
        )
        belief_traj = belief_trajs[0]
        d_seq = compute_D_seq(belief_traj["mu_path_traj"], belief_traj["sigma_path_traj"])
        stop_negll = negll_stopping(STOP_PARAMS, [d_seq])

        final_states = [(belief_traj["mu_path_traj"][-1], belief_traj["sigma_path_traj"][-1])]
        chosen_indices = [LEGAL_PATHS.index(self.trial["chosen_path"])]
        choice_negll = negll_choice(CHOICE_PARAMS, final_states, chosen_indices)

        self.assertTrue(np.isfinite(explore_negll))
        self.assertTrue(np.isfinite(stop_negll))
        self.assertTrue(np.isfinite(choice_negll))

    def test_sampled_mean_observation_mode_is_reproducible(self) -> None:
        sampled_spec = normalize_model_spec(
            {
                "observation_mode": "sampled_mean",
                "observation_samples": 3,
                "observation_seed": 123,
            }
        )
        sampled_a = run_trials_forward(EXPLORE_PARAMS, [self.trial], self.geom, sampled_spec)
        sampled_b = run_trials_forward(EXPLORE_PARAMS, [self.trial], self.geom, sampled_spec)
        expected = run_trials_forward(EXPLORE_PARAMS, [self.trial], self.geom, DEFAULT_MODEL_SPEC)

        np.testing.assert_array_equal(sampled_a[0]["mu_traj"], sampled_b[0]["mu_traj"])
        np.testing.assert_array_equal(sampled_a[0]["sigma_traj"], sampled_b[0]["sigma_traj"])
        self.assertFalse(np.array_equal(sampled_a[0]["mu_traj"], expected[0]["mu_traj"]))

        sampled_negll_a = negll_exploration(EXPLORE_PARAMS, [self.trial], self.geom, sampled_spec)
        sampled_negll_b = negll_exploration(EXPLORE_PARAMS, [self.trial], self.geom, sampled_spec)
        replay_negll = -sum(
            np.log(prob[fixation_node - 1])
            for prob, fixation_node in zip(
                sampled_a[0]["fix_prob_seq"],
                self.trial["fixation_seq"],
                strict=True,
            )
        )
        self.assertEqual(sampled_negll_a, sampled_negll_b)
        self.assertAlmostEqual(sampled_negll_a, replay_negll, places=12)
        self.assertTrue(np.isfinite(sampled_negll_a))

    def test_choice_prob_and_simulation_outputs(self) -> None:
        beliefs = run_trials_forward(
            EXPLORE_PARAMS,
            [{"trial_id": 0, "node_rewards": self.node_rewards, "fixation_seq": [2, 5], "chosen_path": ()}],
            self.geom,
        )
        belief = beliefs[0]
        probs = choice_prob(
            belief["mu_path_traj"][-1],
            belief["sigma_path_traj"][-1],
            CHOICE_PARAMS["beta_choice_v"],
            CHOICE_PARAMS["beta_choice_u"],
        )
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=12)

        sim = simulate_trial(
            explore_params=EXPLORE_PARAMS,
            stop_params=STOP_PARAMS,
            choice_params=CHOICE_PARAMS,
            node_rewards=self.node_rewards,
            geom=self.geom,
            max_steps=5,
            rng=np.random.default_rng(123),
        )
        self.assertIn(sim["chosen_path"], LEGAL_PATHS)
        self.assertGreaterEqual(len(sim["D_seq"]), 1)
        self.assertEqual(sim["choice_probs"].shape, (8,))

    def test_simulate_trial_supports_sampled_mean_observations(self) -> None:
        sampled_spec = normalize_model_spec(
            {
                "observation_mode": "sampled_mean",
                "observation_samples": 3,
                "observation_seed": 123,
            }
        )
        never_stop_params = {
            "theta_stop": 1e6,
            "beta_s": 1.0,
        }

        with patch(
            "uncertainty.model.descriptive.simulation.bayesian_update_from_noise_sq",
            wraps=bayesian_update_from_noise_sq,
        ) as update_mock:
            sampled_a = simulate_trial(
                explore_params=EXPLORE_PARAMS,
                stop_params=never_stop_params,
                choice_params=CHOICE_PARAMS,
                node_rewards=self.node_rewards,
                geom=self.geom,
                model_spec=sampled_spec,
                max_steps=1,
                rng=np.random.default_rng(456),
            )

        sampled_b = simulate_trial(
            explore_params=EXPLORE_PARAMS,
            stop_params=never_stop_params,
            choice_params=CHOICE_PARAMS,
            node_rewards=self.node_rewards,
            geom=self.geom,
            model_spec=sampled_spec,
            max_steps=1,
            rng=np.random.default_rng(456),
        )

        self.assertEqual(update_mock.call_count, 1)
        loop_observation = np.asarray(update_mock.call_args.args[2], dtype=np.float64)
        self.assertFalse(np.array_equal(loop_observation, self.node_rewards))
        self.assertEqual(update_mock.call_args.kwargs["observation_samples"], 3)
        self.assertEqual(sampled_a["fixation_seq"], sampled_b["fixation_seq"])
        self.assertEqual(sampled_a["chosen_path"], sampled_b["chosen_path"])
        self.assertEqual(sampled_a["forced_stop"], sampled_b["forced_stop"])
        np.testing.assert_array_equal(sampled_a["D_seq"], sampled_b["D_seq"])
        np.testing.assert_array_equal(sampled_a["choice_probs"], sampled_b["choice_probs"])

    def test_choice_prob_is_affine_invariant_for_mu_and_sigma(self) -> None:
        mu_path = np.linspace(2.0, 9.0, 8, dtype=np.float64)
        sigma_path = np.linspace(0.4, 2.5, 8, dtype=np.float64)
        base_prob = choice_prob(mu_path, sigma_path, 1.2, -0.6)
        transformed_prob = choice_prob(5.0 + 4.0 * mu_path, 9.0 + 3.0 * sigma_path, 1.2, -0.6)
        np.testing.assert_allclose(base_prob, transformed_prob, atol=1e-12, rtol=0.0)

    def test_probabilities_support_all_normalization_modes(self) -> None:
        mu = np.linspace(1.0, 14.0, 14, dtype=np.float64)
        sigma = np.linspace(0.5, 1.8, 14, dtype=np.float64)
        mu_path, sigma_path = compute_path_stats(mu, sigma, self.geom["path_indices"])

        raw_prob = fixation_prob(
            mu=mu,
            sigma=sigma,
            current_fixation=0,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=0.5,
            beta_u=-0.2,
            beta_d=0.1,
            beta_side=0.0,
            beta_switch=0.0,
            beta_class1=0.0,
            beta_class2=0.0,
            beta_class3=0.0,
            model_spec={"normalization": "raw"},
        )
        stepwise_prob = fixation_prob(
            mu=mu,
            sigma=sigma,
            current_fixation=0,
            dist_matrix=self.geom["dist_matrix"],
            side_left_mask=self.geom["side_left_mask"],
            position_class_index=self.geom["position_class_index"],
            beta_v=0.5,
            beta_u=-0.2,
            beta_d=0.1,
            beta_side=0.0,
            beta_switch=0.0,
            beta_class1=0.0,
            beta_class2=0.0,
            beta_class3=0.0,
            model_spec={"normalization": "stepwise_zscore"},
        )
        choice_probs = choice_prob(
            mu_path,
            sigma_path,
            0.8,
            -0.3,
            model_spec={"normalization": "stepwise_zscore"},
        )
        self.assertAlmostEqual(float(raw_prob.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(stepwise_prob.sum()), 1.0, places=12)
        self.assertAlmostEqual(float(choice_probs.sum()), 1.0, places=12)

    def test_compute_belief_trajectories_accepts_list_like_inputs(self) -> None:
        trials = [
            {
                "trial_id": 1,
                "node_rewards": self.node_rewards.tolist(),
                "fixation_seq": [1, 4],
                "chosen_path": [1, 4, 10],
            }
        ]
        trajectories = compute_belief_trajectories(EXPLORE_PARAMS, trials, self.geom)
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0]["mu_traj"].shape[1], 14)


if __name__ == "__main__":
    unittest.main()
