"""Stage 2: exact causal path mixtures and full forward policy sensitivities."""

from dataclasses import replace
from itertools import product
import io
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from scipy.special import softmax

from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.categorical.decision import (
    path_features, attention_prior, attention_mixture, filter_path_attention,
    attention_path_mask, attention_choice,
)
from test_categorical_joint_choice import case as joint_case, parameter_values


def case(normalized=False, forgetting=False, information=False):
    config, model, params, geometry, data = joint_case(normalized, forgetting, information)
    config["model"]["path_attention"] = True
    config["fit"]["parameters"].update(
        attention_retention={"bounds": [0., 1.]}, attention_bias={"bounds": [0., 10.]},
        choice_attention_bias={"bounds": [0., 10.]})
    model = fit.parse_model_config(config["model"])
    params = replace(params, attention_retention=.63, attention_bias=1.7, choice_attention_bias=1.2)
    return config, model, params, geometry, data


def objective_case(config, model, params, geometry, data, accuracy=0., choice=.3):
    parsed = replace(fit.parse_fit_config(config["fit"], model),
                     accuracy_lambda=accuracy, accuracy_tau=.2, choice_lambda=choice)
    vector = np.array([parameter_values(params)[p.name] for p in parsed.free_parameters])
    scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0., accuracy_tau=.2)
    local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
    return parsed, vector, scorer, local


class AttentionTests(unittest.TestCase):
    def test_config_scopes_and_parameter_domains(self):
        config, model, params, geometry, data = case()
        self.assertEqual(len(fit.parameter_names(replace(model, enabled_biases=gen._BIAS_ORDER))), 22)
        self.assertEqual(fit.parameter_names(model)[-3:],
                         ("attention_retention", "attention_bias", "choice_attention_bias"))
        self.assertEqual(gen._parameter_index.attention_retention, 22)
        self.assertEqual(gen._pack_params(model, params).shape, (len(gen._parameter_names),))
        self.assertFalse(joint_case()[1].path_attention)
        with self.assertRaisesRegex(ValueError, "requires choice_model"):
            replace(model, choice_model=False)
        with self.assertRaises(TypeError):
            replace(model, path_attention="true")
        for name, high in (("attention_retention", 1.), ("attention_bias", 10.),
                           ("choice_attention_bias", 10.)):
            for value in (-.01, high + .01, np.nan, np.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    gen.score_model(data, geometry, model, replace(params, **{name: value}))
            with self.assertRaises(ValueError):
                gen.score_model(data, geometry, model, replace(params, **{name: None}))
            config["fit"]["parameters"][name] = {"bounds": [-.01, high]}
            with self.assertRaises(ValueError):
                fit.parse_fit_config(config["fit"], model)
            config["fit"]["parameters"][name] = {"bounds": [0., high]}
        config["fit"]["parameters"]["attention_retention"] = {"fixed": 0.}
        parsed, vector, _, local = objective_case(config, model, params, geometry, data)
        self.assertNotIn("attention_retention", [p.name for p in parsed.free_parameters])
        self.assertEqual(fit.decode_parameters(vector, model, parsed).attention_retention, 0.)
        self.assertTrue(np.isfinite(local(vector)[0]))
        with self.assertRaises(ValueError):
            gen.score_model(data, geometry, replace(model, path_attention=False), params)

    def test_run_score_features_padding_and_no_unrequested_trajectory(self):
        for normalized, forgetting, information in ((False, False, False), (True, True, True)):
            _, model, params, geometry, data = case(normalized, forgetting, information)
            paths = geometry.paths.copy()
            run = gen.run_model(data, geometry, model, params, include_attention=True)
            score = gen.score_model(data, geometry, model, params, include_accuracy=True, accuracy_tau=.2)
            self.assertEqual(run.score.exploration_nll, score.exploration_nll)
            self.assertEqual(run.score.choice_nll, score.choice_nll)
            np.testing.assert_array_equal(run.choice_probabilities, score.choice_probabilities)
            self.assertEqual(run.attention_prior.shape, (*data.fixations.shape, 8))
            active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
            np.testing.assert_allclose(run.attention_prior[active].sum(1), 1., atol=1e-14)
            np.testing.assert_allclose(run.attention_posterior[active].sum(1), 1., atol=1e-14)
            self.assertTrue(np.isnan(run.attention_prior[~active]).all())
            np.testing.assert_array_equal(run.fixation_losses[~active], 0.)
            self.assertAlmostEqual(run.fixation_losses.sum(), score.exploration_nll, places=13)
            expected_accuracy = sum(gen._accuracy_loss_from_logits(
                np.log(run.fixation_probabilities[row, step]), int(data.fixations[row, step]) - 1, .2)
                for row, step in zip(*np.where(active)))
            self.assertAlmostEqual(expected_accuracy, score.accuracy_loss, places=13)
            ordinary = gen.run_model(data, geometry, model, params)
            self.assertIsNone(ordinary.attention_prior)
            self.assertIsNone(ordinary.attention_posterior)
            self.assertFalse(hasattr(score, "attention_prior"))
            np.testing.assert_array_equal(paths, geometry.paths)
            self.assertFalse(geometry.paths.flags.writeable)

    def test_enumerates_all_eight_power_t_state_paths_and_choice(self):
        _, model, params, geometry, data = case()
        run = gen.run_model(data, geometry, model, params, include_attention=True)
        base_model = replace(model, path_attention=False)
        base_params = replace(params, attention_retention=None, attention_bias=None, choice_attention_bias=None)
        coefficients = np.array([params.choice_beta_value, params.choice_beta_uncertainty])
        mask = attention_path_mask(geometry.paths)
        for trial, length in enumerate(data.lengths):
            preferences, emissions = [], []
            for step in range(length):
                features = path_features(run.value_trajectory[trial, step + 1],
                                         run.uncertainty_trajectory[trial, step + 1], geometry.paths)
                preferences.append(softmax(features @ coefficients))
                current = 0 if step == 0 else int(data.fixations[trial, step - 1])
                logits = gen.policy_logits(run.belief_trajectory[trial, step + 1], current,
                                           geometry, base_model, base_params)
                emissions.append(softmax(logits[None, :] + params.attention_bias * mask, axis=1))
            total = 0.
            posterior = np.zeros(8)
            for states in product(range(8), repeat=int(length)):
                if not length:
                    continue
                probability = preferences[0][states[0]]
                for step, state in enumerate(states):
                    if step:
                        probability *= (params.attention_retention * (state == states[step - 1])
                                        + (1. - params.attention_retention) * preferences[step][state])
                    probability *= emissions[step][state, data.fixations[trial, step] - 1]
                total += probability
                posterior[states[-1]] += probability
            if length:
                posterior /= total
                self.assertAlmostEqual(-np.log(total), run.fixation_losses[trial].sum(), places=12)
                np.testing.assert_allclose(posterior, run.attention_posterior[trial, length - 1], atol=1e-14)
            else:
                posterior = softmax(run.terminal_features[trial] @ coefficients)
            terminal_emissions = softmax(run.terminal_features[trial] @ coefficients
                                         + params.choice_attention_bias * np.eye(8), axis=1)
            np.testing.assert_allclose(posterior @ terminal_emissions, run.choice_probabilities[trial], atol=1e-14)

    def test_causal_labels_future_fixations_and_public_policy(self):
        _, model, params, geometry, data = case()
        run = gen.run_model(data, geometry, model, params, include_attention=True)
        alternate = gen.run_model(replace(data, chosen_paths=np.roll(data.chosen_paths, 1, axis=0)),
                                  geometry, model, params, include_attention=True)
        for field in ("fixation_probabilities", "attention_prior", "attention_posterior", "belief_trajectory"):
            np.testing.assert_array_equal(getattr(run, field), getattr(alternate, field))
        changed = data.fixations.copy()
        changed[0, 1] = 14
        future = gen.run_model(replace(data, fixations=changed), geometry, model, params, include_attention=True)
        np.testing.assert_array_equal(run.fixation_probabilities[0, :2], future.fixation_probabilities[0, :2])
        np.testing.assert_array_equal(run.attention_prior[0, :2], future.attention_prior[0, :2])
        self.assertFalse(np.array_equal(run.attention_posterior[0, 1], future.attention_posterior[0, 1]))
        with self.assertRaisesRegex(ValueError, "attention_log_posterior"):
            gen.policy_logits(run.belief_trajectory[0, 2], 1, geometry, model, params)
        for step in range(data.lengths[0]):
            previous = None if step == 0 else np.log(run.attention_posterior[0, step - 1])
            logs = gen.policy_logits(run.belief_trajectory[0, step + 1],
                                     0 if step == 0 else int(data.fixations[0, step - 1]),
                                     geometry, model, params, attention_log_posterior=previous)
            np.testing.assert_allclose(np.exp(logs), run.fixation_probabilities[0, step], atol=1e-14)

    def test_zero_bias_nests_joint_and_iid_discards_filtered_history(self):
        config, model, params, geometry, data = case()
        base = gen.run_model(data, geometry, replace(model, path_attention=False),
                             replace(params, attention_retention=None, attention_bias=None, choice_attention_bias=None))
        for rho in (0., .6, 1.):
            nested = gen.run_model(data, geometry, model,
                                   replace(params, attention_retention=rho, attention_bias=0., choice_attention_bias=0.))
            np.testing.assert_allclose(nested.fixation_probabilities, base.fixation_probabilities, atol=1e-14)
            np.testing.assert_allclose(nested.choice_probabilities, base.choice_probabilities, atol=1e-14)
            np.testing.assert_array_equal(nested.belief_trajectory, base.belief_trajectory)
            self.assertAlmostEqual(nested.score.exploration_nll, base.score.exploration_nll, places=12)
            self.assertAlmostEqual(nested.score.choice_nll, base.score.choice_nll, places=12)
        iid = gen.run_model(data, geometry, model, replace(params, attention_retention=0.), include_attention=True)
        coefficients = np.array([params.choice_beta_value, params.choice_beta_uncertainty])
        for trial, length in enumerate(data.lengths):
            for step in range(length):
                expected = softmax(path_features(iid.value_trajectory[trial, step + 1],
                                   iid.uncertainty_trajectory[trial, step + 1], geometry.paths) @ coefficients)
                np.testing.assert_allclose(iid.attention_prior[trial, step], expected, atol=1e-14)

    def test_all_free_gradients_nll_accuracy_choice_and_belief(self):
        for normalized, forgetting, information, accuracy, choice in (
                (False, False, False, 0., 0.), (False, False, False, 2., .3),
                (True, True, True, .7, .3)):
            config, model, params, geometry, data = case(normalized, forgetting, information)
            config["model"]["enabled_biases"] = list(gen._BIAS_ORDER)
            config["model"].update(switch_mode="exponential", switch_center=1., switch_tau=2.)
            extras = dict(beta_descendant=.11, beta_ancestor=-.2, beta_same_level=.13,
                          beta_vertical_left=.23, beta_vertical_right=-.17)
            params = replace(params, **extras)
            for name in extras:
                config["fit"]["parameters"][name] = {"bounds": [-10., 10.]}
            model = fit.parse_model_config(config["model"])
            parsed, vector, scorer, local = objective_case(config, model, params, geometry, data, accuracy, choice)
            value, gradient = local(vector)
            self.assertEqual(value, fit.exploration_objective(vector, data, geometry, model, parsed, scorer=scorer))
            for index, parameter in enumerate(parsed.free_parameters):
                plus, minus = vector.copy(), vector.copy()
                plus[index] += 1e-5
                minus[index] -= 1e-5
                numeric = (fit.exploration_objective(plus, data, geometry, model, parsed, scorer=scorer)
                           - fit.exploration_objective(minus, data, geometry, model, parsed, scorer=scorer)) / 2e-5
                with self.subTest(parameter=parameter.name, accuracy=accuracy, information=information):
                    self.assertLess(abs(gradient[index] - numeric) / max(1., abs(numeric)), 1e-5)

    def test_cache_policy_reuse_observation_invalidation_and_subset(self):
        config, model, params, geometry, data = case(forgetting=True)
        cache = np.empty((data.lengths.sum(), 8, 2))
        terminal = np.empty((data.trial_count, 8, 2))
        gen._prepare_score(data, geometry, replace(model, path_attention=False),
                           terminal_features=terminal, prediction_path_features=cache)(
                               replace(params, attention_retention=None, attention_bias=None, choice_attention_bias=None))
        run = gen.run_model(data, geometry, model, params)
        np.testing.assert_array_equal(terminal, run.terminal_features)
        prediction = 0
        for trial, length in enumerate(data.lengths):
            for step in range(length):
                np.testing.assert_array_equal(cache[prediction], path_features(
                    run.value_trajectory[trial, step + 1], run.uncertainty_trajectory[trial, step + 1], geometry.paths))
                prediction += 1
        values = parameter_values(params)
        observation_names = [name for name in gen._observation_parameter_names if name in config["fit"]["parameters"]]
        for name in observation_names:
            config["fit"]["parameters"][name] = {"fixed": values[name]}
        parsed, vector, scorer, local = objective_case(config, model, params, geometry, data, 2.)
        with patch.object(gen, "_replay_trials", wraps=gen._replay_trials) as replay:
            local(vector)
            for index in range(vector.size):
                shifted = vector.copy()
                shifted[index] += .01
                local(shifted)
            self.assertEqual(replay.call_count, 1)
        for name in observation_names:
            config["fit"]["parameters"][name] = {"bounds": [.6, 1.] if name == "q_near" else [.2, 2.] if name == "gamma" else [.2, 1.]}
        parsed, vector, scorer, local = objective_case(config, model, params, geometry, data, 2.)
        for index, parameter in enumerate(parsed.free_parameters):
            if parameter.name in gen._observation_parameter_names:
                vector[index] += .01
                self.assertEqual(local(vector)[0], fit.exploration_objective(vector, data, geometry, model, parsed))
        subset = replace(data, value_indices=np.roll(data.value_indices, 1, axis=0))
        other = fit._prepare_local_objective(subset, geometry, model, parsed,
                                             gen._prepare_score(subset, geometry, model, include_accuracy=True, accuracy_tau=.2))
        self.assertEqual(other(vector)[0], fit.exploration_objective(vector, subset, geometry, model, parsed))
        self.assertNotEqual(other(vector)[0], local(vector)[0])

    def test_empty_trial_and_empty_batch(self):
        config, model, params, geometry, data = case()
        for indices in (np.array([2]), np.array([], dtype=int)):
            empty = replace(data, value_indices=data.value_indices[indices], fixations=data.fixations[indices, :0],
                            lengths=data.lengths[indices], trial_ids=data.trial_ids[indices], chosen_paths=data.chosen_paths[indices])
            run = gen.run_model(empty, geometry, model, params, include_attention=True)
            self.assertEqual(run.attention_prior.shape, (len(indices), 0, 8))
            self.assertEqual(run.fixation_losses.shape, (len(indices), 0))
            self.assertEqual(run.score.choice_nll, gen.score_model(empty, geometry, model, params).choice_nll)
            parsed, vector, _, local = objective_case(config, model, params, geometry, empty)
            value, gradient = local(vector)
            self.assertEqual(value, 0.)
            np.testing.assert_array_equal(gradient, 0.)

    def test_extreme_probabilities_keep_exact_losses_and_finite_gradients(self):
        config, model, params, geometry, data = case()
        params = replace(params, q_near=1., a_far=1., beta_value=1000., choice_beta_value=100.,
                         choice_beta_uncertainty=-100., attention_bias=10., choice_attention_bias=10.)
        indices = np.full_like(data.value_indices, 5)
        indices[:, geometry.paths[0] - 1] = 0
        data = replace(data, value_indices=indices, chosen_paths=np.tile(geometry.paths[0], (data.trial_count, 1)))
        for rho in (0., .7, 1.):
            candidate = replace(params, attention_retention=rho)
            run = gen.run_model(data, geometry, model, candidate)
            self.assertTrue(np.isfinite(run.fixation_losses).all())
            self.assertTrue(np.any(run.fixation_losses > 700.))
            self.assertTrue(np.any(run.choice_probabilities == 0.))
            self.assertEqual(run.score.exploration_nll, gen.score_model(data, geometry, model, candidate).exploration_nll)
            values = parameter_values(candidate)
            for name in gen._observation_parameter_names[:3]:
                config["fit"]["parameters"][name] = {"fixed": values[name]}
            parsed, vector, _, local = objective_case(config, model, candidate, geometry, data, 2.)
            value, gradient = local(vector)
            self.assertTrue(np.isfinite(value) and np.isfinite(gradient).all())

    def test_retention_boundary_derivatives_and_smallest_node_tie(self):
        config, model, params, geometry, data = case()
        for rho in (0., 1.):
            parsed, vector, scorer, local = objective_case(
                config, model, replace(params, attention_retention=rho), geometry, data, 2.)
            value, gradient = local(vector)
            index = [p.name for p in parsed.free_parameters].index("attention_retention")
            step = 1e-7 if rho == 0. else -1e-7
            shifted = vector.copy()
            shifted[index] += step
            numeric = (fit.exploration_objective(shifted, data, geometry, model, parsed, scorer=scorer) - value) / step
            self.assertAlmostEqual(gradient[index], numeric, delta=2e-5)
        params = replace(params, beta_value=0., beta_uncertainty=0., beta_distance=0., beta_side=0.,
                         beta_switch=0., beta_class=(0., 0., 0.), beta_tree=0.,
                         choice_beta_value=0., choice_beta_uncertainty=0., attention_bias=0., choice_attention_bias=0.)
        data = replace(data, fixations=np.full((data.trial_count, 1), 14), lengths=np.ones(data.trial_count, dtype=int))
        parsed, vector, _, with_accuracy = objective_case(config, model, params, geometry, data, 2., 0.)
        _, _, _, without_accuracy = objective_case(config, model, params, geometry, data, 0., 0.)
        difference = with_accuracy(vector)[1] - without_accuracy(vector)[1]
        index = [p.name for p in parsed.free_parameters].index("beta_side")
        expected = data.trial_count * 2. * .25 / .2 * (2. * geometry.side[1] - 2. * geometry.side[14])
        self.assertAlmostEqual(difference[index], expected, places=12)
        run = gen.run_model(data, geometry, model, params)
        np.testing.assert_array_equal(run.fixation_probabilities.argmax(axis=2), 0)

    def test_simulation_filters_actual_sampled_history_and_terminal_choice(self):
        _, model, params, geometry, data = case()
        for length in (0, 3):
            run = gen.simulate_model(model.value_levels[data.value_indices], geometry, model, params, length, 42)
            repeat = gen.simulate_model(model.value_levels[data.value_indices], geometry, model, params, length, 42)
            np.testing.assert_array_equal(run.fixations, repeat.fixations)
            for trial in range(data.trial_count):
                previous = np.zeros(8)
                for step in range(length):
                    features = path_features(run.value_trajectory[trial, step + 1],
                                             run.uncertainty_trajectory[trial, step + 1], geometry.paths)
                    base_model = replace(model, path_attention=False)
                    base_params = replace(params, attention_retention=None, attention_bias=None, choice_attention_bias=None)
                    logits = gen.policy_logits(run.belief_trajectory[trial, step + 1],
                                               0 if step == 0 else int(run.fixations[trial, step - 1]),
                                               geometry, base_model, base_params)
                    w, dw, logs, dl, emissions, de = gen._attention_prediction(
                        logits, features, gen._pack_params(model, params), previous, np.empty((8, 0)),
                        step == 0, attention_path_mask(geometry.paths), np.empty((14, 0)))
                    np.testing.assert_allclose(np.exp(logs), run.fixation_probabilities[trial, step], atol=1e-14)
                    previous, _ = filter_path_attention(w, dw, logs, dl, emissions, de, run.fixations[trial, step] - 1)
                coefficients = np.array([params.choice_beta_value, params.choice_beta_uncertainty])
                if length == 0:
                    previous = np.log(softmax(run.terminal_features[trial] @ coefficients))
                expected, _ = attention_choice(run.terminal_features[trial], coefficients, params.choice_attention_bias,
                                               previous, np.empty((8, 0)), gen._choice_indices, 24)
                np.testing.assert_allclose(run.choice_log_probabilities[trial], expected, atol=1e-14)

    def test_tiny_lbfgsb_and_checkpoint_roundtrip(self):
        config, model, params, geometry, data = case()
        config["fit"].update(optimizer="lbfgsb", optimizer_options={"lbfgsb_maxiter": 2})
        config["fit"]["parameters"]["attention_retention"] = {"fixed": 0.}
        parsed, vector, _, _ = objective_case(config, model, params, geometry, data, 2.)
        result = fit.fit_exploration(data, geometry, model, parsed, initial_values=vector)
        self.assertLessEqual(result.objective_value, fit.exploration_objective(vector, data, geometry, model, parsed) + 1e-12)
        self.assertEqual(result.objective_value, fit.exploration_objective(result.free_parameter_values, data, geometry, model, parsed))
        buffer = io.BytesIO()
        joblib.dump((model, parsed, result), buffer)
        buffer.seek(0)
        saved_model, saved_fit, saved_result = joblib.load(buffer)
        run = gen.run_model(data, geometry, saved_model, saved_result.params, include_attention=True)
        self.assertEqual(run.score.exploration_nll, result.score.exploration_nll)
        self.assertEqual(run.score.choice_nll, result.score.choice_nll)
        self.assertEqual(saved_result.params.attention_retention, 0.)


if __name__ == "__main__":
    unittest.main()
