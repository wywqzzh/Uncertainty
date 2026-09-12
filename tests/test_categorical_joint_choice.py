"""Stage 1 terminal choice: causal replay, cached derivatives, and nested controls."""

from dataclasses import asdict, replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.categorical.decision import (
    path_features, choice_log_probabilities, choice_score_gradient,
)
from uncertainty.task import make_geometry, prepare_trials
from test_categorical_model import _configuration, _params, _trials


def case(normalized=False, forgetting=False, information=False):
    config = _configuration()
    config["model"].update(choice_model=True, normalize_features=normalized,
                           forgetting=forgetting, path_information=information)
    config["fit"]["choice_lambda"] = .3
    rules = config["fit"]["parameters"]
    rules.update(choice_beta_value={"bounds": [-100., 100.]},
                 choice_beta_uncertainty={"bounds": [-100., 100.]})
    if forgetting:
        rules["retention"] = {"bounds": [0., 1.]}
    if information:
        rules["beta_path_information"] = {"bounds": [0., 100.]}
    model = fit.parse_model_config(config["model"])
    params = replace(_params(), choice_beta_value=.7, choice_beta_uncertainty=-1.3,
                     retention=.8 if forgetting else None,
                     beta_path_information=1.2 if information else None)
    geometry = make_geometry(1.)
    trials = _trials() + [dict(_trials()[0], trial_id=3, fixation_seq=[]),
                          dict(_trials()[1], trial_id=4, fixation_seq=[14])]
    data = gen.prepare_data(prepare_trials(trials, geometry), model)
    return config, model, params, geometry, data


def parameter_values(params):
    values = asdict(params)
    values.update({f"beta_class{i+1}": value for i, value in enumerate(params.beta_class)})
    return values


class JointChoiceTests(unittest.TestCase):
    def test_path_feature_scales_follow_plan(self):
        geometry = make_geometry(1.)
        np.testing.assert_allclose(path_features(np.ones(14), np.ones(14), geometry.paths),
                                   np.tile([3., 1.], (8, 1)))
        np.testing.assert_allclose(path_features(np.full(14, 6.), np.zeros(14), geometry.paths),
                                   np.tile([18., 0.], (8, 1)))

    def test_configuration_defaults_parameter_indices_and_fixed_readout(self):
        config, model, params, geometry, data = case()
        old_model = replace(model, choice_model=False)
        self.assertEqual(len(fit.parameter_names(replace(old_model, enabled_biases=gen._BIAS_ORDER))), 17)
        self.assertEqual(len(fit.parameter_names(replace(model, enabled_biases=gen._BIAS_ORDER))), 19)
        self.assertFalse(fit.parse_model_config(_configuration()["model"]).choice_model)
        self.assertEqual(fit.parameter_names(model), (*fit.parameter_names(old_model),
                                                     "choice_beta_value", "choice_beta_uncertainty"))
        self.assertEqual(gen._parameter_index.beta_path_gain, 19)
        self.assertEqual(gen._parameter_index.choice_beta_value, 20)
        self.assertEqual(gen._parameter_index.choice_beta_uncertainty, 21)
        parsed = fit.parse_fit_config(config["fit"], model)
        self.assertEqual(parsed.choice_lambda, .3)
        config["fit"].pop("choice_lambda")
        config["fit"]["parameters"].update(choice_beta_value={"fixed": 0.},
                                             choice_beta_uncertainty={"fixed": 0.})
        parsed = fit.parse_fit_config(config["fit"], model)
        self.assertEqual(parsed.choice_lambda, 0.)
        self.assertEqual(tuple(p.name for p in parsed.free_parameters), fit.parameter_names(old_model))
        vector = np.array([parameter_values(params)[p.name] for p in parsed.free_parameters])
        self.assertEqual(fit.decode_parameters(vector, model, parsed).choice_beta_value, 0.)
        for invalid in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                replace(parsed, choice_lambda=invalid)
        with self.assertRaises(TypeError):
            replace(model, choice_model="true")
        with self.assertRaisesRegex(ValueError, "future"):
            replace(model, path_choice_gain=True)
        with self.assertRaisesRegex(ValueError, "required"):
            gen.score_model(data, geometry, model, replace(params, choice_beta_value=None))
        with self.assertRaisesRegex(ValueError, "chosen_paths"):
            gen.score_model(replace(data, chosen_paths=None), geometry, model, params)
        with self.assertRaisesRegex(ValueError, "legal"):
            gen.score_model(replace(data, chosen_paths=np.ones((4, 3))), geometry, model, params)

    def test_score_run_cache_features_and_trial_order(self):
        for normalized, forgetting, information in ((False, False, False), (True, True, False),
                                                     (False, False, True)):
            with self.subTest(normalized=normalized, forgetting=forgetting, information=information):
                _, model, params, geometry, data = case(normalized, forgetting, information)
                run = gen.run_model(data, geometry, model, params)
                terminal = np.full((data.trial_count, 8, 2), np.nan)
                record = gen._prepare_score(data, geometry, model, terminal_features=terminal)
                with patch.object(gen, "run_model", side_effect=AssertionError("no trajectory replay")):
                    score = record(params)
                self.assertEqual(score.exploration_nll, run.score.exploration_nll)
                self.assertEqual(score.choice_nll, run.score.choice_nll)
                self.assertEqual(score.choice_nll, -run.choice_log_probabilities[
                    np.arange(data.trial_count), run.choice_targets].sum())
                self.assertEqual(score.choice_count, data.trial_count)
                np.testing.assert_array_equal(terminal, run.terminal_features)
                np.testing.assert_array_equal(score.choice_probabilities, run.choice_probabilities)
                np.testing.assert_allclose(run.choice_probabilities.sum(axis=1), 1., atol=1e-14)
                np.testing.assert_array_equal(geometry.paths[run.choice_targets], data.chosen_paths)
                for row, length in enumerate(data.lengths):
                    expected = path_features(run.value_trajectory[row, length + 1],
                                             run.uncertainty_trajectory[row, length + 1], geometry.paths)
                    np.testing.assert_array_equal(terminal[row], expected)
                    nodes = geometry.paths - 1
                    np.testing.assert_allclose(expected[:, 0], run.value_trajectory[row, length + 1][nodes].sum(axis=1))
                    np.testing.assert_allclose(expected[:, 1], run.uncertainty_trajectory[row, length + 1][nodes].mean(axis=1))
                saved = run.terminal_features.copy()
                record(replace(params, q_near=.75))
                np.testing.assert_array_equal(run.terminal_features, saved)

    def test_no_future_labels_coefficients_or_fixations_in_policy(self):
        _, model, params, geometry, data = case()
        run = gen.run_model(data, geometry, model, params)
        changed_labels = replace(data, chosen_paths=np.roll(data.chosen_paths, 1, axis=0))
        for alternate in (gen.run_model(changed_labels, geometry, model, params),
                          gen.run_model(data, geometry, model, replace(params, choice_beta_value=-4.))):
            for field in ("fixation_probabilities", "belief_trajectory", "terminal_features"):
                np.testing.assert_array_equal(getattr(run, field), getattr(alternate, field))
        self.assertNotEqual(run.score.choice_nll, gen.score_model(changed_labels, geometry, model, params).choice_nll)
        changed = data.fixations.copy()
        changed[0, 2] = 14
        future = gen.run_model(replace(data, fixations=changed), geometry, model, params)
        np.testing.assert_array_equal(run.fixation_probabilities[0], future.fixation_probabilities[0])
        np.testing.assert_array_equal(run.belief_trajectory[0, :4], future.belief_trajectory[0, :4])
        short = changed.copy()
        short[0, 1:] = -1
        lengths = data.lengths.copy()
        lengths[0] = 1
        truncated = gen.run_model(replace(data, fixations=short, lengths=lengths), geometry, model, params)
        np.testing.assert_array_equal(run.fixation_probabilities[0, 0], truncated.fixation_probabilities[0, 0])

    def test_disabled_and_zero_weight_preserve_old_objective_and_gradients(self):
        config, model, params, geometry, data = case()
        old_model = replace(model, choice_model=False)
        old_params = replace(params, choice_beta_value=None, choice_beta_uncertainty=None)
        with patch.object(gen, "_choice_statistics", side_effect=AssertionError("disabled choice")):
            old = gen.run_model(data, geometry, old_model, old_params)
            gen.score_model(data, geometry, old_model, old_params)
        enabled = gen.run_model(data, geometry, model, params)
        self.assertIsNone(old.score.choice_nll)
        self.assertEqual(old.score.choice_count, 0)
        self.assertIsNone(old.terminal_features)
        self.assertEqual(old.score.exploration_nll, enabled.score.exploration_nll)
        for field in ("fixation_probabilities", "belief_trajectory", "value_trajectory", "uncertainty_trajectory"):
            np.testing.assert_array_equal(getattr(old, field), getattr(enabled, field))
        parsed = replace(fit.parse_fit_config(config["fit"], model), choice_lambda=0., accuracy_lambda=.4)
        values = parameter_values(params)
        vector = np.array([values[p.name] for p in parsed.free_parameters])
        scorer = gen._prepare_score(data, geometry, model, include_accuracy=True)
        local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
        objective, gradient = local(vector)
        old_fit = replace(parsed, free_parameters=parsed.free_parameters[:-2], choice_lambda=9.)
        old_scorer = gen._prepare_score(data, geometry, old_model, include_accuracy=True)
        old_local = fit._prepare_local_objective(data, geometry, old_model, old_fit, old_scorer)
        old_objective, old_gradient = old_local(vector[:-2])
        self.assertEqual(objective, old_objective)
        np.testing.assert_array_equal(gradient[:-2], old_gradient)
        np.testing.assert_array_equal(gradient[-2:], 0.)

    def test_joint_analytic_policy_and_observation_differences(self):
        for normalized, forgetting, accuracy in ((False, False, 0.), (True, True, .3)):
            config, model, params, geometry, data = case(normalized, forgetting)
            parsed = replace(fit.parse_fit_config(config["fit"], model), accuracy_lambda=accuracy)
            values = parameter_values(params)
            vector = np.array([values[p.name] for p in parsed.free_parameters])
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0)
            local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
            objective, gradient = local(vector)
            score = scorer(params)
            expected = (score.exploration_nll + score.prediction_count * parsed.gamma_lambda * params.gamma
                        + (accuracy * score.accuracy_loss if accuracy else 0.)
                        + parsed.choice_lambda * score.prediction_count / data.trial_count * score.choice_nll)
            self.assertEqual(objective, expected)
            for index, parameter in enumerate(parsed.free_parameters):
                with self.subTest(parameter=parameter.name, forgetting=forgetting):
                    plus, minus = vector.copy(), vector.copy()
                    plus[index] += 1e-5
                    minus[index] -= 1e-5
                    numeric = (fit.exploration_objective(plus, data, geometry, model, parsed, scorer=scorer)
                               - fit.exploration_objective(minus, data, geometry, model, parsed, scorer=scorer)) / 2e-5
                    self.assertLess(abs(gradient[index] - numeric) / max(1., abs(numeric)), 1e-5)

    def test_choice_readout_gradient_stability_and_frozen_training(self):
        _, model, params, geometry, data = case()
        run = gen.run_model(data, geometry, model, params)
        features, targets = run.terminal_features, run.choice_targets
        for coefficients in (np.zeros(2), np.array([.7, -1.3]), np.array([100., -100.])):
            nll, gradient = choice_score_gradient(features, targets, coefficients)
            self.assertTrue(np.isfinite(nll) and np.all(np.isfinite(gradient)))
            for index in range(2):
                plus, minus = coefficients.copy(), coefficients.copy()
                plus[index] += 1e-5
                minus[index] -= 1e-5
                numeric = (choice_score_gradient(features, targets, plus)[0]
                           - choice_score_gradient(features, targets, minus)[0]) / 2e-5
                self.assertAlmostEqual(gradient[index], numeric, delta=1e-7)
        with patch.object(gen, "_replay_trials", side_effect=AssertionError("readout is frozen")):
            result = minimize(lambda x: choice_score_gradient(features, targets, x), np.zeros(2),
                              jac=True, method="L-BFGS-B", bounds=[(-100., 100.)] * 2)
        self.assertLess(result.fun, choice_score_gradient(features, targets, np.zeros(2))[0])
        readout = gen.run_model(data, geometry, model, replace(params, choice_beta_value=result.x[0],
                                                             choice_beta_uncertainty=result.x[1]))
        self.assertAlmostEqual(readout.score.choice_nll, result.fun, places=12)
        np.testing.assert_array_equal(readout.fixation_probabilities, run.fixation_probabilities)
        with self.assertRaises(ValueError):
            choice_score_gradient(features, np.full(data.trial_count, 8), np.zeros(2))
        with self.assertRaises(ValueError):
            choice_log_probabilities(features, [np.nan, 0.])

    def test_extreme_terminal_nll_uses_log_probabilities_without_clipping(self):
        _, model, params, geometry, data = case()
        indices = np.full_like(data.value_indices, 5)
        indices[:, geometry.paths[0] - 1] = 0
        data = replace(data, value_indices=indices,
                       chosen_paths=np.tile(geometry.paths[0], (data.trial_count, 1)))
        params = replace(params, q_near=1., a_far=1., choice_beta_value=100., choice_beta_uncertainty=0.)
        run = gen.run_model(data, geometry, model, params)
        losses = -run.choice_log_probabilities[np.arange(data.trial_count), run.choice_targets]
        self.assertTrue(np.all(losses > 700.))
        self.assertTrue(np.all(np.isfinite(losses)))
        self.assertEqual(run.score.choice_nll, losses.sum())
        self.assertEqual(gen.score_model(data, geometry, model, params).choice_nll, losses.sum())
        self.assertTrue(np.any(run.choice_probabilities == 0.))

    def test_cache_reuse_invalidation_and_subset_isolation(self):
        config, model, params, geometry, data = case(forgetting=True)
        values = parameter_values(params)
        config["fit"]["parameters"] = {name: {"fixed": values[name]} for name in fit.parameter_names(model)}
        for name in ("choice_beta_value", "choice_beta_uncertainty"):
            config["fit"]["parameters"][name] = {"bounds": [-100., 100.]}
        parsed = fit.parse_fit_config(config["fit"], model)
        scorer = gen._prepare_score(data, geometry, model)
        local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
        with patch.object(gen, "_replay_trials", wraps=gen._replay_trials) as replay:
            local(np.array([.2, -.4]))
            local(np.array([.3, -.5]))
            self.assertEqual(replay.call_count, 1)
        # New subset, even with identical IDs/shape, must not reuse another fit's features.
        subset = replace(data, value_indices=np.roll(data.value_indices, 1, axis=0))
        subset_scorer = gen._prepare_score(subset, geometry, model)
        subset_local = fit._prepare_local_objective(subset, geometry, model, parsed, subset_scorer)
        vector = np.array([.3, -.5])
        self.assertEqual(subset_local(vector)[0], fit.exploration_objective(vector, subset, geometry, model, parsed))
        self.assertNotEqual(subset_local(vector)[0], local(vector)[0])
        for name in ("q_near", "a_far", "gamma", "retention"):
            config["fit"]["parameters"][name] = {"bounds": [.6, .95] if name == "q_near" else [.1, 2.] if name == "gamma" else [0., 1.]}
        parsed = fit.parse_fit_config(config["fit"], model)
        vector = np.array([values[p.name] for p in parsed.free_parameters])
        recorded = []
        prepare = fit._prepare_score

        def factory(*args, **kwargs):
            record = prepare(*args, **kwargs)
            def counted(candidate):
                recorded.append(candidate)
                return record(candidate)
            return counted

        with patch.object(fit, "_prepare_score", side_effect=factory):
            local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
        local(vector)
        for index, parameter in enumerate(parsed.free_parameters):
            if parameter.name in gen._observation_parameter_names:
                vector[index] += .01
                value, _ = local(vector)
                self.assertEqual(value, fit.exploration_objective(vector, data, geometry, model, parsed))
        self.assertEqual(len(recorded), 5)

    def test_empty_fixation_trials_and_empty_batch(self):
        config, model, params, geometry, data = case()
        parsed = fit.parse_fit_config(config["fit"], model)
        vector = np.array([parameter_values(params)[p.name] for p in parsed.free_parameters])
        for indices in (np.array([2]), np.array([], dtype=int)):
            empty = replace(data, value_indices=data.value_indices[indices],
                            fixations=data.fixations[indices, :0], lengths=data.lengths[indices],
                            trial_ids=data.trial_ids[indices], chosen_paths=data.chosen_paths[indices])
            run = gen.run_model(empty, geometry, model, params)
            score = gen.score_model(empty, geometry, model, params)
            self.assertEqual(score.prediction_count, 0)
            self.assertEqual(score.choice_count, len(indices))
            self.assertEqual(score.choice_nll, run.score.choice_nll)
            self.assertTrue(np.isfinite(run.terminal_features).all())
            if len(indices):
                self.assertGreater(score.choice_nll, 0.)
                center = np.array([gen.enumerated_update(model.prior, int(empty.value_indices[0, node]),
                                   gen.observation_matrix(geometry.distances[0, node + 1],
                                                          geometry.distances.max(), model.confusion,
                                                          params.q_near, params.a_far, params.gamma))
                                   for node in range(14)])
                np.testing.assert_allclose(run.belief_trajectory[0, 1], center, atol=1e-14)
            else:
                self.assertEqual(score.choice_nll, 0.)
            scorer = gen._prepare_score(empty, geometry, model)
            local = fit._prepare_local_objective(empty, geometry, model, parsed, scorer)
            objective, gradient = local(vector)
            # The specified Npred/Ntrial scale is zero for an all-empty-fixation batch.
            self.assertEqual(objective, 0.)
            np.testing.assert_array_equal(gradient, np.zeros_like(vector))

    def test_fixed_lbfgsb_de_and_profile_objectives_include_choice(self):
        config, model, params, geometry, data = case()
        values = parameter_values(params)
        config["fit"]["parameters"] = {name: {"fixed": values[name]} for name in fit.parameter_names(model)}
        fixed = fit.parse_fit_config(config["fit"], model)
        fixed_result = fit.fit_exploration(data, geometry, model, fixed)
        self.assertEqual(fixed_result.selected_stage, "fixed")
        self.assertAlmostEqual(fixed_result.choice_penalty, .3 * data.lengths.sum() / data.trial_count
                               * fixed_result.score.choice_nll)
        for name, bounds in (("q_near", [.6, .95]), ("a_far", [.1, .4]), ("gamma", [.8, 2.]),
                             ("choice_beta_value", [-2., 2.]), ("choice_beta_uncertainty", [-2., 2.])):
            config["fit"]["parameters"][name] = {"bounds": bounds}
        for optimizer in ("lbfgsb", "de_lbfgsb", "profile_de_lbfgsb"):
            with self.subTest(optimizer=optimizer):
                config["fit"].update(optimizer=optimizer, optimizer_options=dict(
                    population_size=1, de_maxiter=0, lbfgsb_maxiter=2))
                parsed = fit.parse_fit_config(config["fit"], model)
                result = fit.fit_exploration(data, geometry, model, parsed)
                self.assertTrue(np.isfinite(result.objective_value))
                self.assertGreater(result.choice_penalty, 0.)
                self.assertEqual(result.objective_value, fit.exploration_objective(
                    result.free_parameter_values, data, geometry, model, parsed))
                self.assertEqual(result.free_parameter_names[-2:], ("choice_beta_value", "choice_beta_uncertainty"))

    def test_simulation_readout_does_not_change_exploration(self):
        _, model, params, geometry, data = case()
        values = model.value_levels[data.value_indices]
        run = gen.simulate_model(values, geometry, model, params, 2, 13)
        old = gen.simulate_model(values, geometry, replace(model, choice_model=False),
                                 replace(params, choice_beta_value=None, choice_beta_uncertainty=None), 2, 13)
        np.testing.assert_array_equal(run.fixations, old.fixations)
        np.testing.assert_array_equal(run.belief_trajectory, old.belief_trajectory)
        self.assertEqual(run.terminal_features.shape, (4, 8, 2))
        np.testing.assert_allclose(run.choice_probabilities.sum(axis=1), 1., atol=1e-14)
        self.assertIsNone(run.score.choice_nll)


if __name__ == "__main__":
    unittest.main()
