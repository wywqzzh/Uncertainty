"""Frozen terminal choice readout, independent of exploration fitting."""

from dataclasses import fields, replace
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
    rules = config["fit"]["parameters"]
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



class ChoiceReadoutTests(unittest.TestCase):
    def test_path_feature_scales_follow_plan(self):
        geometry = make_geometry(1.)
        np.testing.assert_allclose(path_features(np.ones(14), np.ones(14), geometry.paths),
                                   np.tile([3., 1.], (8, 1)))
        np.testing.assert_allclose(path_features(np.full(14, 6.), np.zeros(14), geometry.paths),
                                   np.tile([18., 0.], (8, 1)))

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

    def test_simulation_readout_does_not_change_exploration(self):
        _, model, params, geometry, data = case()
        values = model.value_levels[data.value_indices]
        for trial_values, steps in ((values, 2), (values, 0), (values[:0], 2)):
            run = gen.simulate_model(trial_values, geometry, model, params, steps, 13)
            old = gen.simulate_model(trial_values, geometry, replace(model, choice_model=False),
                                     replace(params, choice_beta_value=None, choice_beta_uncertainty=None), steps, 13)
            for field in ("fixations", "belief_trajectory", "observations", "fixation_probabilities"):
                np.testing.assert_array_equal(getattr(run, field), getattr(old, field))
            self.assertEqual(run.score.exploration_nll, old.score.exploration_nll)
            self.assertEqual(run.terminal_features.shape, (len(trial_values), 8, 2))
            np.testing.assert_allclose(run.choice_probabilities.sum(axis=1), 1., atol=1e-14)
            self.assertIsNone(run.score.choice_nll)

    def test_empty_fixation_trials_and_empty_batch(self):
        config, model, params, geometry, data = case()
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

    def test_readout_is_evaluation_only_and_never_packed(self):
        config, model, params, geometry, data = case()
        baseline = replace(model, choice_model=False)
        self.assertEqual(fit.parameter_names(model), fit.parameter_names(baseline))
        packed = gen._pack_params(model, params)
        self.assertEqual(packed.shape, (20,))
        self.assertEqual(gen._parameter_index.beta_path_gain, 19)
        self.assertFalse(any(name.startswith("choice_") for name in gen._parameter_names))
        np.testing.assert_array_equal(
            packed, gen._pack_params(model, replace(params, choice_beta_value=-4.)))
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            fit.parse_fit_config(config["fit"], model)
        parsed = fit.parse_fit_config(config["fit"], baseline)
        vector = fit.generate_lbfgsb_starts(parsed, 1)[0]
        for operation in (
            lambda: fit.decode_parameters(vector, model, parsed),
            lambda: fit.fit_exploration(data, geometry, model, parsed),
        ):
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                operation()
        for name in ("choice_beta_value", "choice_beta_uncertainty"):
            for rule in ({"fixed": 0.}, {"bounds": [-1., 1.]}):
                with self.subTest(name=name, rule=rule):
                    mapping = dict(config["fit"], parameters={**config["fit"]["parameters"], name: rule})
                    with self.assertRaisesRegex(ValueError, "inactive or unknown"):
                        fit.parse_fit_config(mapping, baseline)
            invalid = replace(parsed, fixed_parameters={**parsed.fixed_parameters, name: 0.})
            with self.assertRaisesRegex(ValueError, "inactive or unknown"):
                fit.fit_exploration(data, geometry, baseline, invalid)
            invalid = replace(parsed, free_parameters=(*parsed.free_parameters, fit.FreeParameter(name, -1., 1.)))
            with self.assertRaisesRegex(ValueError, "inactive or unknown"):
                fit.fit_exploration(data, geometry, baseline, invalid)

    def test_removed_fields_are_absent_and_strictly_rejected(self):
        config, model, params, _, _ = case()
        baseline = replace(model, choice_model=False)
        for cls, removed in (
            (gen.CategoricalConfig, {"path_attention", "duration_observation"}),
            (gen.CategoricalData, {"fixation_duration_ms"}),
            (gen.CategoricalParams, {"attention_retention", "attention_bias",
                                     "choice_attention_bias", "observation_tau_ms"}),
            (gen.CategoricalRun, {"attention_prior", "attention_posterior"}),
            (fit.FitConfig, {"choice_lambda"}),
            (fit.FitResult, {"choice_penalty"}),
        ):
            self.assertTrue(removed.isdisjoint(field.name for field in fields(cls)))
        for name in ("path_attention", "duration_observation"):
            with self.assertRaisesRegex(ValueError, "unknown fields"):
                fit.parse_model_config({**config["model"], name: False})
            with self.assertRaises(TypeError):
                replace(model, **{name: False})
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            fit.parse_fit_config({**config["fit"], "choice_lambda": 0.}, baseline)
        for name in ("attention_retention", "attention_bias", "choice_attention_bias", "observation_tau_ms"):
            with self.assertRaises(TypeError):
                replace(params, **{name: None})

    def test_disabled_readout_preserves_exploration_and_fixation_losses(self):
        for normalized, forgetting, information in ((False, False, False), (True, True, True)):
            _, model, params, geometry, data = case(normalized, forgetting, information)
            baseline = replace(model, choice_model=False)
            baseline_params = replace(params, choice_beta_value=None, choice_beta_uncertainty=None)
            with patch.object(gen, "_choice_statistics", side_effect=AssertionError("disabled choice")):
                old = gen.run_model(data, geometry, baseline, baseline_params)
                score = gen.score_model(data, geometry, baseline, baseline_params)
            enabled = gen.run_model(data, geometry, model, params)
            self.assertIsNone(score.choice_nll)
            self.assertEqual(score.choice_count, 0)
            self.assertIsNone(old.terminal_features)
            self.assertEqual(score.exploration_nll, enabled.score.exploration_nll)
            for field in ("fixation_probabilities", "belief_trajectory", "value_trajectory",
                          "uncertainty_trajectory", "fixation_losses"):
                np.testing.assert_array_equal(getattr(old, field), getattr(enabled, field))
            active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
            targets = data.fixations[active] - 1
            expected = -np.log(enabled.fixation_probabilities[active][np.arange(targets.size), targets])
            np.testing.assert_allclose(enabled.fixation_losses[active], expected, atol=1e-14)
            np.testing.assert_array_equal(enabled.fixation_losses[~active], 0.)

    def test_readout_validation_and_terminal_buffer_shapes(self):
        _, model, params, geometry, data = case()
        with self.assertRaises(TypeError):
            replace(model, choice_model="true")
        with self.assertRaisesRegex(ValueError, "future"):
            replace(model, path_choice_gain=True)
        for name in ("choice_beta_value", "choice_beta_uncertainty"):
            for value in (None, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    gen.score_model(data, geometry, model, replace(params, **{name: value}))
        with self.assertRaisesRegex(ValueError, "chosen_paths"):
            gen.score_model(replace(data, chosen_paths=None), geometry, model, params)
        with self.assertRaisesRegex(ValueError, "legal"):
            gen.score_model(replace(data, chosen_paths=np.ones((4, 3))), geometry, model, params)
        for buffer in (np.empty((4, 8, 3)), np.empty((4, 8, 2), dtype=np.float32)):
            with self.assertRaisesRegex(ValueError, "terminal_features"):
                gen._prepare_score(data, geometry, model, terminal_features=buffer)

    def test_exploration_cache_has_only_node_features_and_twenty_gradient_columns(self):
        for information, gain in ((False, False), (True, False), (False, True), (True, True)):
            config, readout, params, geometry, data = case(True, True, information)
            model = replace(readout, choice_model=False, path_choice_gain=gain)
            params = replace(params, choice_beta_value=None, choice_beta_uncertainty=None,
                             beta_path_gain=.4 if gain else None)
            values = vars(params).copy()
            values.update({f"beta_class{i+1}": value for i, value in enumerate(params.beta_class)})
            rules = {name: {"fixed": values[name]} for name in fit.parameter_names(model)}
            rules["beta_value"] = {"bounds": [-10., 10.]}
            parsed = replace(fit.parse_fit_config(dict(config["fit"], parameters=rules), model),
                             accuracy_lambda=.4)
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=True)
            with patch.object(fit, "_prepare_score", wraps=fit._prepare_score) as prepare:
                local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
            kwargs = prepare.call_args.kwargs
            self.assertNotIn("terminal_features", kwargs)
            self.assertEqual(kwargs["prediction_features"].shape,
                             (int(data.lengths.sum()), 14, 2 + int(information) + int(gain)))
            captured = []
            cached_score = gen._cached_policy_score

            def checked_score(*args):
                result = cached_score(*args)
                captured.append(result[2].shape)
                return result

            with patch.object(fit, "_cached_policy_score", side_effect=checked_score):
                objective, gradient = local(np.array([params.beta_value]))
            self.assertEqual(captured, [(20,)])
            self.assertEqual(gradient.shape, (1,))
            self.assertEqual(objective, fit.exploration_objective(
                np.array([params.beta_value]), data, geometry, model, parsed, scorer=scorer))


if __name__ == "__main__":
    unittest.main()
