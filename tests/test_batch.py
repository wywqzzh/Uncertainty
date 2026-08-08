from __future__ import annotations

import unittest

import numpy as np

from uncertainty.model.primitives import additive_power_obs_noise_sq, sigma_min_max_to_log_fraction
from uncertainty.model.descriptive.fitting import (
    NUMBA_AVAILABLE,
    _obs_noise_sq_additive_power_numba,
    negll_choice_batch,
    negll_exploration_batch,
    negll_stopping_batch,
    prepare_choice_data,
    prepare_exploration_data,
    prepare_stopping_data,
)
from uncertainty.model.descriptive.fitting import (
    _fit_profile_policy,
    _path_confidence_profile_advantages,
    _profile_parameter_groups,
    _profile_policy_nll_grad,
    _profile_static_policy_features,
)
from uncertainty.model.descriptive.fitting import (
    CHOICE_KEYS,
    EXPLORE_KEYS,
    STOP_KEYS,
    compute_belief_trajectories,
    fit_exploration,
    get_default_explore_params,
    get_explore_keys,
)
from uncertainty.model.descriptive.generative import compute_D_seq
from uncertainty.task import LEGAL_PATHS, build_geometry
from uncertainty.model.descriptive.fitting import negll_choice, negll_exploration, negll_stopping
from uncertainty.model.descriptive.params import (
    DEFAULT_MODEL_SPEC,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    exploration_optimizer_bounds,
    normalize_model_spec,
)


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


class BatchObjectiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geom = build_geometry(l=1.0)
        base_rewards = np.array(
            [3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2],
            dtype=np.float64,
        )
        alt_rewards = np.array(
            [1, 6, 2, 5, 3, 4, 7, 2, 6, 1, 5, 2, 4, 3],
            dtype=np.float64,
        )
        self.trials = [
            {
                "trial_id": 1,
                "node_rewards": base_rewards,
                "fixation_seq": [],
                "chosen_path": (1, 3, 8),
            },
            {
                "trial_id": 2,
                "node_rewards": alt_rewards,
                "fixation_seq": [1, 3, 8],
                "chosen_path": (1, 3, 8),
            },
            {
                "trial_id": 3,
                "node_rewards": base_rewards + 0.5,
                "fixation_seq": [2, 2, 5, 5, 11],
                "chosen_path": (2, 5, 11),
            },
            {
                "trial_id": 4,
                "node_rewards": alt_rewards + 1.0,
                "fixation_seq": [4, 10, 10, 4, 9],
                "chosen_path": (1, 4, 10),
            },
        ]
        self.belief_trajs = compute_belief_trajectories(
            EXPLORE_PARAMS,
            self.trials,
            self.geom,
        )

    def test_python_and_numba_observation_variances_match_all_task_distances(self) -> None:
        dist_matrix = np.asarray(self.geom["dist_matrix"], dtype=np.float64)
        dist_to_nodes = np.asarray(dist_matrix[:, 1:15], dtype=np.float64)
        dmax = float(np.max(dist_matrix))
        log_sigma_min, sigma_max_frac = sigma_min_max_to_log_fraction(
            0.2,
            2.5,
            DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        gamma = 1.7

        for fixation_node in range(15):
            python_noise = additive_power_obs_noise_sq(
                fixation_node,
                dist_matrix,
                log_sigma_min,
                sigma_max_frac,
                gamma,
                DESCRIPTIVE_SIGMA_MAX_CAP,
            )
            numba_noise = np.array(
                [
                    _obs_noise_sq_additive_power_numba(
                        dist_to_nodes,
                        fixation_node,
                        node_idx,
                        log_sigma_min,
                        sigma_max_frac,
                        gamma,
                        dmax,
                        DESCRIPTIVE_SIGMA_MAX_CAP,
                    )
                    for node_idx in range(14)
                ],
                dtype=np.float64,
            )
            np.testing.assert_allclose(python_noise, numba_noise, atol=1e-14, rtol=1e-12)

    def test_batch_objectives_match_reference_implementations(self) -> None:
        explore_x = np.array([EXPLORE_PARAMS[key] for key in EXPLORE_KEYS], dtype=np.float64)
        stop_x = np.array([STOP_PARAMS[key] for key in STOP_KEYS], dtype=np.float64)
        choice_x = np.array([CHOICE_PARAMS[key] for key in CHOICE_KEYS], dtype=np.float64)

        prepared_explore = prepare_exploration_data(
            self.trials,
            self.geom,
            model_spec=DEFAULT_MODEL_SPEC,
            param_keys=EXPLORE_KEYS,
        )
        prepared_stop = prepare_stopping_data(self.belief_trajs)
        np.testing.assert_array_equal(prepared_stop["trial_ids"], np.array([1, 2, 3, 4]))
        prepared_choice = prepare_choice_data(
            self.trials,
            self.belief_trajs,
            self.geom,
            model_spec=DEFAULT_MODEL_SPEC,
        )

        reference_explore = negll_exploration(EXPLORE_PARAMS, self.trials, self.geom)
        reference_stop = negll_stopping(
            STOP_PARAMS,
            [compute_D_seq(traj["mu_path_traj"], traj["sigma_path_traj"]) for traj in self.belief_trajs],
        )
        reference_choice = negll_choice(
            CHOICE_PARAMS,
            [(traj["mu_path_traj"][-1], traj["sigma_path_traj"][-1]) for traj in self.belief_trajs],
            [LEGAL_PATHS.index(tuple(trial["chosen_path"])) for trial in self.trials],
        )

        if NUMBA_AVAILABLE:
            numba_explore = negll_exploration_batch(explore_x, prepared_explore, backend="numba")
            numba_stop = negll_stopping_batch(stop_x, prepared_stop, backend="numba")
            numba_choice = negll_choice_batch(choice_x, prepared_choice, backend="numba")

            np.testing.assert_allclose(numba_explore, reference_explore, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(numba_stop, reference_stop, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(numba_choice, reference_choice, atol=1e-10, rtol=0.0)

    def test_path_confidence_trial_batch_matches_reference_kernel(self) -> None:
        for normalization in ("raw", "stepwise_zscore"):
            for forgetting, retention in ((False, 1.0), (True, 0.0), (True, 0.63), (True, 1.0)):
                for observation_mode in ("expected", "sampled_mean"):
                    with self.subTest(
                        normalization=normalization,
                        forgetting=forgetting,
                        retention=retention,
                        observation_mode=observation_mode,
                    ):
                        spec = normalize_model_spec(
                            {
                                "update_mode": "single",
                                "normalization": normalization,
                                "enabled_biases": ("side", "switch", "class", "tree"),
                                "sigma_prior_mode": "fixed",
                                "sigma_prior_value": 5.0,
                                "observation_mode": observation_mode,
                                "observation_samples": 7,
                                "observation_seed": 91,
                                "forgetting": forgetting,
                                "exploration_policy": "lookahead_focal",
                                "lookahead_objective": "path_confidence",
                                "lookahead_confidence_samples": 16,
                                "lookahead_confidence_seed": 731,
                                "lookahead_quadrature_order": 3,
                            }
                        )
                        params = get_default_explore_params(spec)
                        params["retention"] = retention
                        keys = get_explore_keys(spec)
                        x = np.asarray([params[key] for key in keys], dtype=np.float64)
                        prepared = prepare_exploration_data(
                            self.trials,
                            self.geom,
                            model_spec=spec,
                            param_keys=keys,
                        )
                        prepared["confidence_kernel"] = "batch"
                        prepared["confidence_trial_batch_size"] = 2
                        batched = negll_exploration_batch(x, prepared, backend="numba")
                        reference_prepared = {**prepared, "confidence_kernel": "reference"}
                        reference = negll_exploration_batch(
                            x,
                            reference_prepared,
                            backend="numba",
                        )
                        np.testing.assert_allclose(
                            batched,
                            reference,
                            atol=1e-10,
                            rtol=0.0,
                        )

    def test_profile_policy_features_gradient_and_inner_fit(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "enabled_biases": ("side", "switch", "class", "tree"),
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "observation_mode": "expected",
                "forgetting": True,
                "fixed_gamma_obs": 1.0,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_samples": 16,
                "lookahead_confidence_seed": 731,
                "lookahead_quadrature_order": 3,
            }
        )
        keys = get_explore_keys(spec)
        params = get_default_explore_params(spec)
        x = np.asarray([params[key] for key in keys], dtype=np.float64)
        prepared = prepare_exploration_data(
            self.trials,
            self.geom,
            model_spec=spec,
            param_keys=keys,
        )
        full_nll = negll_exploration_batch(x, prepared, backend="numba")
        advantages, current_fixations, targets = (
            _path_confidence_profile_advantages(x, prepared, spec)
        )
        _, policy_indices = _profile_parameter_groups(keys)
        policy_keys = [keys[idx] for idx in policy_indices]
        features = _profile_static_policy_features(
            prepared,
            spec,
            current_fixations,
            policy_keys,
        )
        policy_x = x[policy_indices]
        profile_nll, gradient = _profile_policy_nll_grad(
            policy_x,
            advantages,
            features,
            targets,
        )
        self.assertAlmostEqual(profile_nll, full_nll, places=10)

        step = 1e-6
        numerical_gradient = np.empty_like(gradient)
        for idx in range(policy_x.size):
            upper = policy_x.copy()
            lower = policy_x.copy()
            upper[idx] += step
            lower[idx] -= step
            upper_value = _profile_policy_nll_grad(
                upper, advantages, features, targets
            )[0]
            lower_value = _profile_policy_nll_grad(
                lower, advantages, features, targets
            )[0]
            numerical_gradient[idx] = (upper_value - lower_value) / (2.0 * step)
        np.testing.assert_allclose(gradient, numerical_gradient, atol=3e-8, rtol=0.0)

        bounds = exploration_optimizer_bounds(spec)
        optimized_x, optimized_nll = _fit_profile_policy(
            policy_x,
            [bounds[key] for key in policy_keys],
            advantages,
            features,
            targets,
        )
        self.assertEqual(optimized_x.shape, policy_x.shape)
        self.assertLessEqual(optimized_nll, profile_nll)

    def test_profile_optimizer_is_deterministic_and_beats_local_joint_fit(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "enabled_biases": (),
                "use_distance": False,
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "observation_mode": "expected",
                "fixed_gamma_obs": 1.0,
                "exploration_policy": "lookahead_focal",
                "lookahead_objective": "path_confidence",
                "lookahead_confidence_samples": 16,
                "lookahead_confidence_seed": 731,
                "lookahead_quadrature_order": 3,
            }
        )
        trials = self.trials[1:3]
        initial = get_default_explore_params(spec)
        _, local_ll = fit_exploration(
            trials,
            self.geom,
            initial,
            model_spec=spec,
            n_restarts=1,
            seed=17,
            optimizer="lbfgsb",
            backend="numba",
            n_jobs=1,
            n_global_restarts=1,
        )
        first_diagnostics: list[dict[str, object]] = []
        first_params, first_ll = fit_exploration(
            trials,
            self.geom,
            initial,
            model_spec=spec,
            n_restarts=1,
            seed=17,
            optimizer="profile_de_lbfgsb",
            backend="numba",
            n_jobs=1,
            n_global_restarts=1,
            optimizer_diagnostics=first_diagnostics,
        )
        second_params, second_ll = fit_exploration(
            trials,
            self.geom,
            initial,
            model_spec=spec,
            n_restarts=1,
            seed=17,
            optimizer="profile_de_lbfgsb",
            backend="numba",
            n_jobs=1,
            n_global_restarts=1,
        )
        self.assertGreaterEqual(first_ll, local_ll)
        self.assertEqual(first_ll, second_ll)
        for key in get_explore_keys(spec):
            self.assertEqual(first_params[key], second_params[key])
        self.assertEqual(len(first_diagnostics), 1)
        self.assertEqual(
            first_diagnostics[0]["policy_param_keys"],
            ["beta_q"],
        )

    def test_choice_preparation_rejects_misaligned_beliefs(self) -> None:
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            prepare_choice_data(
                self.trials,
                list(reversed(self.belief_trajs)),
                self.geom,
                model_spec=DEFAULT_MODEL_SPEC,
            )

    def test_block_parallel_consistency_across_stages(self) -> None:
        explore_x = np.array([EXPLORE_PARAMS[key] for key in EXPLORE_KEYS], dtype=np.float64)
        stop_x = np.array([STOP_PARAMS[key] for key in STOP_KEYS], dtype=np.float64)
        choice_x = np.array([CHOICE_PARAMS[key] for key in CHOICE_KEYS], dtype=np.float64)

        prepared_explore = prepare_exploration_data(
            self.trials,
            self.geom,
            model_spec=DEFAULT_MODEL_SPEC,
            param_keys=EXPLORE_KEYS,
        )
        prepared_stop = prepare_stopping_data(self.belief_trajs)
        prepared_choice = prepare_choice_data(
            self.trials,
            self.belief_trajs,
            self.geom,
            model_spec=DEFAULT_MODEL_SPEC,
        )

        for backend in ("numba",):
            explore_loss_1 = negll_exploration_batch(explore_x, prepared_explore, backend=backend, n_jobs=1)
            explore_loss_2 = negll_exploration_batch(explore_x, prepared_explore, backend=backend, n_jobs=2)
            explore_loss_4 = negll_exploration_batch(explore_x, prepared_explore, backend=backend, n_jobs=4)
            stop_loss_1 = negll_stopping_batch(stop_x, prepared_stop, backend=backend, n_jobs=1)
            stop_loss_2 = negll_stopping_batch(stop_x, prepared_stop, backend=backend, n_jobs=2)
            stop_loss_4 = negll_stopping_batch(stop_x, prepared_stop, backend=backend, n_jobs=4)
            choice_loss_1 = negll_choice_batch(choice_x, prepared_choice, backend=backend, n_jobs=1)
            choice_loss_2 = negll_choice_batch(choice_x, prepared_choice, backend=backend, n_jobs=2)
            choice_loss_4 = negll_choice_batch(choice_x, prepared_choice, backend=backend, n_jobs=4)

            np.testing.assert_allclose(explore_loss_1, explore_loss_2, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(explore_loss_1, explore_loss_4, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(stop_loss_1, stop_loss_2, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(stop_loss_1, stop_loss_4, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(choice_loss_1, choice_loss_2, atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(choice_loss_1, choice_loss_4, atol=1e-10, rtol=0.0)

    def test_nondefault_model_spec_matches_reference_losses(self) -> None:
        model_spec = {
            "update_mode": "single",
            "normalization": "raw",
            "enabled_biases": ("side",),
        }
        explore_params = {
            "sigma_prior": 3.0,
            "log_sigma_min_obs": _LOG_MIN_EXPLORE,
            "sigma_max_frac_obs": _MAX_FRAC_EXPLORE,
            "gamma_obs": 1.5,
            "beta_v": 0.5,
            "beta_u": -1.0,
            "beta_d": 0.1,
            "beta_side": 0.0,
            "mu_prior": 3.5,
        }
        explore_keys = get_explore_keys(model_spec)
        explore_x = np.array([explore_params[key] for key in explore_keys], dtype=np.float64)
        belief_trajs = compute_belief_trajectories(
            explore_params,
            self.trials,
            self.geom,
            model_spec=model_spec,
        )
        prepared_explore = prepare_exploration_data(
            self.trials,
            self.geom,
            model_spec=model_spec,
            param_keys=explore_keys,
        )
        prepared_choice = prepare_choice_data(
            self.trials,
            belief_trajs,
            self.geom,
            model_spec=model_spec,
        )
        choice_x = np.array([CHOICE_PARAMS[key] for key in CHOICE_KEYS], dtype=np.float64)

        reference_explore = negll_exploration(
            explore_params,
            self.trials,
            self.geom,
            model_spec=model_spec,
        )
        reference_choice = negll_choice(
            CHOICE_PARAMS,
            [(traj["mu_path_traj"][-1], traj["sigma_path_traj"][-1]) for traj in belief_trajs],
            [LEGAL_PATHS.index(tuple(trial["chosen_path"])) for trial in self.trials],
            model_spec=model_spec,
        )
        numba_explore = negll_exploration_batch(explore_x, prepared_explore, backend="numba")
        numba_choice = negll_choice_batch(choice_x, prepared_choice, backend="numba")

        np.testing.assert_allclose(numba_explore, reference_explore, atol=1e-10, rtol=0.0)
        np.testing.assert_allclose(numba_choice, reference_choice, atol=1e-10, rtol=0.0)

    def test_fixed_sigma_prior_excludes_parameter_from_exploration_vector(self) -> None:
        fixed_spec = {
            "update_mode": "single",
            "normalization": "raw",
            "enabled_biases": ("side",),
            "sigma_prior_mode": "fixed",
            "sigma_prior_value": 4.0,
        }
        fixed_params = {
            "log_sigma_min_obs": _LOG_MIN_EXPLORE,
            "sigma_max_frac_obs": _MAX_FRAC_EXPLORE,
            "gamma_obs": 1.5,
            "beta_v": 0.5,
            "beta_u": -1.0,
            "beta_d": 0.1,
            "beta_side": 0.0,
            "mu_prior": 3.5,
        }
        fixed_keys = get_explore_keys(fixed_spec)
        self.assertNotIn("sigma_prior", fixed_keys)
        self.assertEqual(fixed_keys[0], "log_sigma_min_obs")

        prepared = prepare_exploration_data(
            self.trials,
            self.geom,
            model_spec=fixed_spec,
            param_keys=fixed_keys,
        )
        explore_x = np.array([fixed_params[key] for key in fixed_keys], dtype=np.float64)
        batch_loss = negll_exploration_batch(explore_x, prepared, backend="numba")
        wrapper_loss = negll_exploration(
            {**fixed_params, "sigma_prior": 4.0},
            self.trials,
            self.geom,
            model_spec=fixed_spec,
        )

        np.testing.assert_allclose(batch_loss, wrapper_loss, atol=1e-10, rtol=0.0)

if __name__ == "__main__":
    unittest.main()
