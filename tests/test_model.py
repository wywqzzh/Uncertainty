from __future__ import annotations

import unittest

import numpy as np

from uncertainty.model.primitives import (
    additive_power_obs_noise_sq,
    bayesian_update_from_noise_sq,
    forget_unfixated_beliefs,
    sigma_min_max_from_log_fraction,
    sigma_min_max_to_log_fraction,
)
from uncertainty.model.descriptive.fitting import (
    compute_belief_trajectories,
    get_default_explore_params,
    get_explore_keys,
    negll_exploration_batch,
    negll_exploration_trial_wrapper,
    prepare_exploration_data,
)
from uncertainty.model.descriptive.generative import (
    exploration_fixation_prob,
    focal_lookahead_q_values,
    init_belief,
    path_selection_confidence_margin,
    safe_log,
)
from uncertainty.model.descriptive.params import (
    DESCRIPTIVE_SIGMA_MAX_CAP,
    EXPLORE_FIXED_SIGMA_PRIOR,
    bias_flags_from_spec,
    exploration_optimizer_bounds,
    get_update_params,
    model_spec_suffix,
    normalize_model_spec,
)
from uncertainty.task import build_geometry


def _toy_trials() -> list[dict]:
    rewards_a = np.array([6, 2, 5, 1, 4, 3, 6, 1, 5, 2, 4, 3, 6, 1], dtype=float)
    rewards_b = np.array([1, 6, 2, 5, 3, 4, 1, 6, 2, 5, 3, 4, 1, 6], dtype=float)
    return [
        {"trial_id": 1, "node_rewards": rewards_a, "fixation_seq": [1, 3, 7, 8]},
        {"trial_id": 2, "node_rewards": rewards_b, "fixation_seq": [2, 5, 12]},
    ]


def _params_for(spec: dict) -> dict[str, float]:
    params = get_default_explore_params(spec)
    params.update(
        {
            "beta_v": 0.8,
            "beta_u": 1.2,
            "beta_q": 4.0,
            "beta_v_path": 1.1,
            "beta_u_path": 0.7,
            "beta_d": 0.35,
            "beta_side": 0.2,
            "beta_switch": -0.15,
            "beta_class1": 0.1,
            "beta_class2": -0.2,
            "beta_class3": 0.05,
            "beta_tree": 0.25,
            "retention": 0.65,
        }
    )
    return {key: float(value) for key, value in params.items()}


class CurrentDescriptiveModelTests(unittest.TestCase):
    def test_safe_log_clips_nonpositive_values(self) -> None:
        values = np.array([1.0, 0.0, -2.0])
        logged = safe_log(values)
        self.assertTrue(np.isfinite(logged).all())
        self.assertEqual(float(logged[0]), 0.0)
        self.assertLess(float(logged[1]), -600.0)

    def test_compact_model_spec_and_suffix(self) -> None:
        spec = normalize_model_spec(
            {
                "enabled_biases": "tree,distance,class,distance",
                "forgetting": True,
                "fixed_beta_u": 70,
                "fixed_gamma_obs": 1,
                "sigma_max_cap": 200,
            }
        )
        self.assertEqual(spec["enabled_biases"], ("distance", "class", "tree"))
        self.assertTrue(spec["forgetting"])
        self.assertEqual(spec["fixed_beta_u"], 70.0)
        self.assertEqual(spec["fixed_gamma_obs"], 1.0)
        self.assertEqual(spec["sigma_max_cap"], 200.0)
        suffix = model_spec_suffix(spec)
        self.assertIn("bias-distance-class-tree", suffix)
        self.assertIn("betau-70.0", suffix)
        self.assertIn("gamma-1.0", suffix)
        self.assertIn("sigcap-200.0", suffix)
        self.assertNotIn("upd-", suffix)
        self.assertNotIn("norm-", suffix)
        self.assertNotIn("spf-", suffix)
        self.assertNotIn("__", suffix)

    def test_removed_public_model_spec_fields_are_rejected(self) -> None:
        for key, value in {
            "update_mode": "single",
            "initialization_mode": "center_observation",
            "first_fixation_mode": "predict",
            "normalization": "raw",
            "observation_mode": "expected",
            "observation_samples": 1,
            "observation_seed": 0,
            "sigma_prior_mode": "fixed",
            "sigma_prior_value": 5,
            "use_distance": True,
        }.items():
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, key):
                    normalize_model_spec({key: value})

    def test_bias_flags_and_parameter_keys_follow_enabled_biases(self) -> None:
        spec = normalize_model_spec({"enabled_biases": ("distance", "class", "tree")})
        self.assertEqual(bias_flags_from_spec(spec), (True, False, False, True, True))
        keys = get_explore_keys(spec)
        self.assertIn("beta_d", keys)
        self.assertIn("beta_class1", keys)
        self.assertIn("beta_tree", keys)
        self.assertNotIn("beta_side", keys)
        self.assertNotIn("beta_switch", keys)

        no_distance = normalize_model_spec({"enabled_biases": ("class", "tree")})
        self.assertNotIn("beta_d", get_explore_keys(no_distance))

    def test_fixed_parameters_are_removed_from_optimizer_keys(self) -> None:
        spec = normalize_model_spec(
            {"fixed_beta_u": 70.0, "fixed_gamma_obs": 1.0, "enabled_biases": "none"}
        )
        keys = get_explore_keys(spec)
        self.assertNotIn("beta_u", keys)
        self.assertNotIn("gamma_obs", keys)
        params = get_default_explore_params(spec)
        self.assertEqual(params["sigma_prior"], EXPLORE_FIXED_SIGMA_PRIOR)
        self.assertEqual(params["beta_u"], 70.0)
        self.assertEqual(params["gamma_obs"], 1.0)
        self.assertEqual(set(exploration_optimizer_bounds(spec)), set(keys))

    def test_observation_noise_and_center_initialization(self) -> None:
        geom = build_geometry(l=1.0)
        spec = normalize_model_spec({"enabled_biases": "none", "fixed_gamma_obs": 1.0})
        params = get_default_explore_params(spec)
        rewards = _toy_trials()[0]["node_rewards"]
        mu, sigma = init_belief(rewards, geom["dist_matrix"], params, spec)
        self.assertEqual(mu.shape, (14,))
        self.assertEqual(sigma.shape, (14,))
        self.assertFalse(np.allclose(mu, 3.5))
        self.assertTrue(np.all(sigma < EXPLORE_FIXED_SIGMA_PRIOR))

        log_min, frac, gamma = get_update_params(params, "explore", spec)
        sigma_min, sigma_max = sigma_min_max_from_log_fraction(
            log_min, frac, DESCRIPTIVE_SIGMA_MAX_CAP
        )
        recovered = sigma_min_max_to_log_fraction(sigma_min, sigma_max, DESCRIPTIVE_SIGMA_MAX_CAP)
        self.assertTrue(np.allclose([log_min, frac], recovered))
        noise_sq = additive_power_obs_noise_sq(
            0,
            np.asarray(geom["dist_matrix"], dtype=float),
            log_min,
            frac,
            gamma,
            DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        self.assertTrue(np.isfinite(noise_sq).all())
        self.assertTrue(np.all(noise_sq > 0.0))

    def test_forgetting_natural_parameter_endpoints(self) -> None:
        mu = np.linspace(2.0, 5.0, 14)
        sigma = np.linspace(2.0, 4.0, 14)
        keep_mu, keep_sigma = forget_unfixated_beliefs(
            mu, sigma, fixation_node=2, mu_prior=3.5, sigma_prior=5.0, retention=1.0
        )
        self.assertTrue(np.allclose(keep_mu, mu))
        self.assertTrue(np.allclose(keep_sigma, sigma))

        reset_mu, reset_sigma = forget_unfixated_beliefs(
            mu, sigma, fixation_node=2, mu_prior=3.5, sigma_prior=5.0, retention=0.0
        )
        self.assertEqual(reset_mu[1], mu[1])
        self.assertEqual(reset_sigma[1], sigma[1])
        other = [idx for idx in range(14) if idx != 1]
        self.assertTrue(np.allclose(reset_mu[other], 3.5))
        self.assertTrue(np.allclose(reset_sigma[other], 5.0))

    def test_direct_python_replay_and_numba_nll_are_consistent(self) -> None:
        geom = build_geometry(l=1.0)
        spec = normalize_model_spec(
            {"enabled_biases": ("distance", "side", "switch", "class", "tree")}
        )
        params = _params_for(spec)
        trials = _toy_trials()
        nll_python = negll_exploration_trial_wrapper(params, trials, geom, spec)
        prepared = prepare_exploration_data(trials, geom, spec, get_explore_keys(spec))
        x = np.array([params[key] for key in get_explore_keys(spec)], dtype=float)
        nll_numba = negll_exploration_batch(x, prepared)
        self.assertAlmostEqual(nll_python, nll_numba, places=9)

        trajs = compute_belief_trajectories(params, trials, geom, spec)
        self.assertEqual(len(trajs), len(trials))
        self.assertEqual(trajs[0]["mu_traj"].shape[0], len(trials[0]["fixation_seq"]) + 1)
        self.assertEqual(len(trajs[0]["fix_prob_seq"]), len(trials[0]["fixation_seq"]))

    def test_forgetting_changes_unfixated_real_belief_after_update(self) -> None:
        geom = build_geometry(l=1.0)
        spec_no = normalize_model_spec({"enabled_biases": "none"})
        spec_forget = normalize_model_spec({"enabled_biases": "none", "forgetting": True})
        params_no = _params_for(spec_no)
        params_forget = _params_for(spec_forget)
        params_forget["retention"] = 0.0
        trial = _toy_trials()[:1]
        no_traj = compute_belief_trajectories(params_no, trial, geom, spec_no)[0]
        forget_traj = compute_belief_trajectories(params_forget, trial, geom, spec_forget)[0]
        first_fix_idx = trial[0]["fixation_seq"][0] - 1
        self.assertAlmostEqual(
            no_traj["sigma_traj"][1, first_fix_idx],
            forget_traj["sigma_traj"][1, first_fix_idx],
            places=12,
        )
        other = [idx for idx in range(14) if idx != first_fix_idx]
        self.assertTrue(np.allclose(forget_traj["sigma_traj"][1, other], 5.0))

    def test_lookahead_expected_reward_and_sigma_confidence_are_pure(self) -> None:
        geom = build_geometry(l=1.0)
        base = {
            "enabled_biases": ("distance", "class", "tree"),
            "exploration_policy": "lookahead_focal",
        }
        for objective in ("expected_reward", "sigma_confidence"):
            spec = normalize_model_spec({**base, "lookahead_objective": objective})
            params = _params_for(spec)
            mu, sigma = init_belief(
                _toy_trials()[0]["node_rewards"], geom["dist_matrix"], params, spec
            )
            mu_before = mu.copy()
            sigma_before = sigma.copy()
            q_values = focal_lookahead_q_values(mu, sigma, geom, params, spec)
            probs = exploration_fixation_prob(mu, sigma, 0, geom, params, spec)
            self.assertEqual(q_values.shape, (14,))
            self.assertEqual(probs.shape, (14,))
            self.assertTrue(np.isfinite(q_values).all())
            self.assertTrue(np.isfinite(probs).all())
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=12)
            self.assertTrue(np.allclose(mu, mu_before))
            self.assertTrue(np.allclose(sigma, sigma_before))

    def test_lookahead_contract_and_numba_nll(self) -> None:
        geom = build_geometry(l=1.0)
        spec = normalize_model_spec(
            {
                "enabled_biases": ("distance", "class", "tree"),
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "sigma_confidence",
                "forgetting": True,
            }
        )
        params = _params_for(spec)
        trials = _toy_trials()
        prepared = prepare_exploration_data(trials, geom, spec, get_explore_keys(spec))
        x = np.array([params[key] for key in get_explore_keys(spec)], dtype=float)
        nll = negll_exploration_batch(x, prepared)
        self.assertTrue(np.isfinite(nll))
        self.assertIn("beta_q", get_explore_keys(spec))
        self.assertIn("beta_v_path", get_explore_keys(spec))
        self.assertIn("beta_u_path", get_explore_keys(spec))
        self.assertNotIn("beta_u", get_explore_keys(spec))
        self.assertIn("policy-lookahead-focal", model_spec_suffix(spec))
        self.assertIn("q-sigma-confidence-path-score", model_spec_suffix(spec))

    def test_margin_confidence_is_valid_probability(self) -> None:
        geom = build_geometry(l=1.0)
        mu = np.linspace(1.0, 6.0, 14)
        sigma = np.linspace(0.5, 2.0, 14)
        confidence = path_selection_confidence_margin(
            mu,
            sigma,
            np.asarray(geom["path_indices"], dtype=np.int64),
            beta_v_path=1.0,
            beta_u_path=0.5,
        )
        self.assertTrue(0.0 <= confidence <= 1.0)


if __name__ == "__main__":
    unittest.main()
