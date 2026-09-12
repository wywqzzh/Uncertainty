"""Stage 3 duration observation: causal updates, channel consistency and caching."""

from dataclasses import replace
import io
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from scipy.stats import qmc

from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import prepare_trials
from test_categorical_joint_choice import case as joint_case, parameter_values
from test_categorical_attention import case as attention_case
from test_categorical_model import _trials


def case(attention=False, information=False, forgetting=False):
    config, model, params, geometry, data = (attention_case if attention else joint_case)(
        normalized=True, forgetting=forgetting, information=information)
    config["model"]["duration_observation"] = True
    config["fit"]["parameters"]["observation_tau_ms"] = {"bounds": [1., 1000.]}
    model = fit.parse_model_config(config["model"])
    params = replace(params, observation_tau_ms=120.)
    durations = np.array([[30., 180., 70.], [400., 20., 0.], [0., 0., 0.], [80., 0., 0.]])
    data = replace(data, fixation_duration_ms=durations)
    return config, model, params, geometry, data


def objective_case(config, model, params, geometry, data, accuracy=.7):
    parsed = replace(fit.parse_fit_config(config["fit"], model), accuracy_lambda=accuracy, accuracy_tau=.2)
    values = parameter_values(params)
    vector = np.array([values[p.name] for p in parsed.free_parameters])
    scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0., accuracy_tau=.2)
    local = fit._prepare_local_objective(data, geometry, model, parsed, scorer)
    return parsed, vector, scorer, local


class DurationTests(unittest.TestCase):
    def test_config_parameter_order_bounds_and_fixed_scope(self):
        config, model, params, geometry, data = case()
        self.assertFalse(joint_case()[1].duration_observation)
        self.assertEqual(gen._parameter_index.observation_tau_ms, 25)
        self.assertEqual(gen._parameter_index.choice_attention_bias, 24)
        self.assertEqual(gen._pack_params(model, params).shape, (26,))
        self.assertEqual(fit.parameter_names(model)[-1], "observation_tau_ms")
        self.assertIn("observation_tau_ms", gen._observation_parameter_names)
        full_model = replace(model, enabled_biases=gen._BIAS_ORDER)
        self.assertEqual(len(fit.parameter_names(full_model)), 20)
        self.assertEqual(len(fit.parameter_names(replace(full_model, path_attention=True))), 23)
        with self.assertRaises(TypeError):
            replace(model, duration_observation="true")
        for tau in (0., .99, 1000.01, np.nan, np.inf):
            with self.subTest(tau=tau), self.assertRaises(ValueError):
                gen.score_model(data, geometry, model, replace(params, observation_tau_ms=tau))
        with self.assertRaises(ValueError):
            gen.score_model(data, geometry, model, replace(params, observation_tau_ms=None))
        with self.assertRaises(ValueError):
            gen.score_model(data, geometry, replace(model, duration_observation=False), params)
        for rule in ({"bounds": [0., 1000.]}, {"bounds": [1., 1001.]}, {"fixed": 0.}):
            config["fit"]["parameters"]["observation_tau_ms"] = rule
            with self.assertRaises(ValueError):
                fit.parse_fit_config(config["fit"], model)
        config["fit"]["parameters"]["observation_tau_ms"] = {"fixed": 120.}
        parsed, vector, _, local = objective_case(config, model, params, geometry, data)
        self.assertNotIn("observation_tau_ms", [p.name for p in parsed.free_parameters])
        self.assertEqual(fit.decode_parameters(vector, model, parsed).observation_tau_ms, 120.)
        self.assertEqual(local(vector)[0], fit.exploration_objective(vector, data, geometry, model, parsed))

    def test_data_validation_prepare_then_attach_padding_and_checkpoint(self):
        _, model, params, geometry, data = case()
        batch = prepare_trials(_trials(), geometry)
        bare = gen.prepare_data(batch, model)
        self.assertIsNone(bare.fixation_duration_ms)
        for call in (gen._prepare_score, gen.run_model):
            with self.assertRaisesRegex(ValueError, "fixation_duration_ms"):
                call(bare, geometry, model, *(() if call is gen._prepare_score else (params,)))
        duration = np.array([[10., 20., 30.], [40., 50., np.nan]])
        attached = replace(bare, fixation_duration_ms=duration)
        direct = gen.prepare_data(batch, model, fixation_duration_ms=duration)
        np.testing.assert_array_equal(attached.fixation_duration_ms, direct.fixation_duration_ms)
        self.assertEqual(attached.fixation_duration_ms[1, 2], 0.)
        self.assertTrue(np.isnan(duration[1, 2]))
        self.assertFalse(attached.fixation_duration_ms.flags.writeable)
        duration[0, 0] = 999.
        self.assertEqual(attached.fixation_duration_ms[0, 0], 10.)
        for wrong in (np.zeros(3), np.zeros((2, 2))):
            with self.assertRaises(ValueError):
                replace(bare, fixation_duration_ms=wrong)
        for invalid in (-1., np.nan, np.inf):
            wrong = np.ones((2, 3))
            wrong[0, 0] = invalid
            with self.assertRaises(ValueError):
                replace(bare, fixation_duration_ms=wrong)
        buffer = io.BytesIO()
        joblib.dump((model, params, data), buffer)
        buffer.seek(0)
        saved_model, saved_params, saved_data = joblib.load(buffer)
        self.assertEqual(gen.score_model(saved_data, geometry, saved_model, saved_params).exploration_nll,
                         gen.score_model(data, geometry, model, params).exploration_nll)

    def test_duration_kernel_endpoints_and_both_bayes_uses(self):
        _, model, params, geometry, data = case()
        kernel = gen.observation_matrix(.7, geometry.distances.max(), model.confusion,
                                         params.q_near, params.a_far, params.gamma)
        np.testing.assert_array_equal(gen._duration_kernel(kernel, 0., 120.), np.full((6, 6), 1. / 6.))
        np.testing.assert_array_equal(gen._duration_kernel(kernel, 1e9, 120.), kernel)
        prior = np.array([.08, .12, .2, .25, .15, .2])
        for duration in (1e-10, 1., 80., 120., 1000.):
            weight = -np.expm1(-duration / 120.)
            expected_kernel = weight * kernel + (1. - weight) / 6.
            actual_kernel = gen._duration_kernel(kernel, duration, 120.)
            np.testing.assert_allclose(actual_kernel, expected_kernel, rtol=0., atol=2e-16)
            np.testing.assert_allclose(actual_kernel.sum(axis=0), 1., atol=1e-15)
            self.assertTrue(np.all(actual_kernel >= 0.))
            posteriors = expected_kernel * prior
            posteriors /= posteriors.sum(axis=1, keepdims=True)
            expected = expected_kernel[:, 4] @ posteriors
            expected /= expected.sum()
            actual = gen.enumerated_update(prior, 4, actual_kernel)
            np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-16)
            if duration == 80.:
                wrong_weights = kernel[:, 4] @ posteriors
                old_posteriors = kernel * prior
                old_posteriors /= old_posteriors.sum(axis=1, keepdims=True)
                wrong_likelihood = expected_kernel[:, 4] @ old_posteriors
                self.assertGreater(np.max(np.abs(actual - wrong_weights)), .01)
                self.assertGreater(np.max(np.abs(actual - wrong_likelihood)), .001)

    def test_replay_actual_kernel_all_nodes_after_scoring_and_center_unchanged(self):
        _, model, params, geometry, data = case()
        run = gen.run_model(data, geometry, model, params)
        base_model = replace(model, duration_observation=False)
        base_params = replace(params, observation_tau_ms=None)
        base = gen.run_model(data, geometry, base_model, base_params)
        np.testing.assert_array_equal(run.belief_trajectory[:, :2], base.belief_trajectory[:, :2])
        for trial, length in enumerate(data.lengths):
            for step in range(length):
                fixation = int(data.fixations[trial, step])
                for node in range(14):
                    kernel = gen.observation_matrix(geometry.distances[fixation, node + 1], geometry.distances.max(),
                                                    model.confusion, params.q_near, params.a_far, params.gamma)
                    kd = gen._duration_kernel(kernel, data.fixation_duration_ms[trial, step], params.observation_tau_ms)
                    expected = gen.enumerated_update(run.belief_trajectory[trial, step + 1, node],
                                                     int(data.value_indices[trial, node]), kd)
                    np.testing.assert_allclose(expected, run.belief_trajectory[trial, step + 2, node], atol=2e-15)
        changed = data.fixation_duration_ms.copy()
        changed[0, 1] = 700.
        alternate = gen.run_model(replace(data, fixation_duration_ms=changed), geometry, model, params)
        np.testing.assert_array_equal(run.fixation_probabilities[0, :2], alternate.fixation_probabilities[0, :2])
        np.testing.assert_array_equal(run.belief_trajectory[0, :3], alternate.belief_trajectory[0, :3])
        self.assertGreater(np.max(np.abs(run.fixation_probabilities[0, 2] - alternate.fixation_probabilities[0, 2])), 1e-5)
        changed[0, 1] = data.fixation_duration_ms[0, 1]
        changed[0, 2] = 700.
        terminal = gen.run_model(replace(data, fixation_duration_ms=changed), geometry, model, params)
        np.testing.assert_array_equal(run.fixation_probabilities, terminal.fixation_probabilities)
        self.assertFalse(np.array_equal(run.choice_probabilities, terminal.choice_probabilities))

    def test_score_run_cache_gradient_mi_attention_forgetting(self):
        for attention, information, forgetting in ((False, False, False), (False, True, True), (True, True, True)):
            with self.subTest(attention=attention, information=information):
                config, model, params, geometry, data = case(attention, information, forgetting)
                run = gen.run_model(data, geometry, model, params, include_attention=attention)
                parsed, vector, scorer, local = objective_case(config, model, params, geometry, data)
                score = scorer(params)
                self.assertEqual(run.score.exploration_nll, score.exploration_nll)
                self.assertEqual(run.score.choice_nll, score.choice_nll)
                np.testing.assert_array_equal(run.choice_probabilities, score.choice_probabilities)
                value, gradient = local(vector)
                self.assertEqual(value, fit.exploration_objective(vector, data, geometry, model, parsed, scorer=scorer))
                for index, parameter in enumerate(parsed.free_parameters):
                    step = .001 if parameter.name == "observation_tau_ms" else 1e-5
                    plus, minus = vector.copy(), vector.copy()
                    plus[index] += step
                    minus[index] -= step
                    numeric = (fit.exploration_objective(plus, data, geometry, model, parsed, scorer=scorer)
                               - fit.exploration_objective(minus, data, geometry, model, parsed, scorer=scorer)) / (2. * step)
                    with self.subTest(parameter=parameter.name):
                        self.assertLess(abs(gradient[index] - numeric) / max(1., abs(numeric)), 1e-5)
                if attention:
                    altered = data.fixation_duration_ms.copy()
                    altered[0, 1] = 700.
                    future = gen.run_model(replace(data, fixation_duration_ms=altered), geometry, model, params, include_attention=True)
                    np.testing.assert_array_equal(run.attention_prior[0, :2], future.attention_prior[0, :2])
                    np.testing.assert_array_equal(run.attention_posterior[0, :2], future.attention_posterior[0, :2])

    def test_tau_relative_difference_stability_and_only_tau_step_changes(self):
        config, model, params, geometry, data = case()
        for tau in (1., 2., 120., 999., 1000.):
            candidate = replace(params, observation_tau_ms=tau)
            parsed, vector, scorer, local = objective_case(config, model, candidate, geometry, data)
            with patch.object(fit, "exploration_objective", wraps=fit.exploration_objective) as probes:
                value, gradient = local(vector)
            tau_index = [p.name for p in parsed.free_parameters].index("observation_tau_ms")
            for call in probes.call_args_list:
                shifted = call.args[0]
                index = np.flatnonzero(shifted != vector)[0]
                expected_step = (np.sqrt(np.finfo(float).eps) * max(1., tau)
                                 if index == tau_index else 1e-8)
                self.assertAlmostEqual(abs(shifted[index] - vector[index]), expected_step, delta=1e-12)
            references = []
            for step in (.01, .001, .0001):
                plus, minus = vector.copy(), vector.copy()
                if tau in (1., 1000.):
                    direction = 1. if tau == 1. else -1.
                    plus[tau_index] += direction * step
                    minus[tau_index] += direction * 2. * step
                    numeric = (-3. * value + 4. * fit.exploration_objective(plus, data, geometry, model, parsed, scorer=scorer)
                               - fit.exploration_objective(minus, data, geometry, model, parsed, scorer=scorer)) / (2. * direction * step)
                else:
                    plus[tau_index] += step
                    minus[tau_index] -= step
                    numeric = (fit.exploration_objective(plus, data, geometry, model, parsed, scorer=scorer)
                               - fit.exploration_objective(minus, data, geometry, model, parsed, scorer=scorer)) / (2. * step)
                references.append(numeric)
            self.assertLess(np.ptp(references), 1e-6)
            self.assertAlmostEqual(gradient[tau_index], references[-1], delta=1e-6)

    def test_cache_tau_invalidation_policy_reuse_and_duration_subset_isolation(self):
        config, model, params, geometry, data = case(attention=True)
        values = parameter_values(params)
        for name in ("q_near", "a_far", "gamma"):
            config["fit"]["parameters"][name] = {"fixed": values[name]}
        records = []
        original = fit._prepare_score
        def factory(*args, **kwargs):
            record = original(*args, **kwargs)
            def counted(candidate):
                records.append(candidate)
                return record(candidate)
            return counted
        with patch.object(fit, "_prepare_score", side_effect=factory):
            parsed, vector, _, local = objective_case(config, model, params, geometry, data)
        local(vector)
        vector[0] += .03
        local(vector)
        self.assertEqual(len(records), 1)
        vector[-1] += 20.
        value, _ = local(vector)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[-1].observation_tau_ms, 140.)
        self.assertEqual(value, fit.exploration_objective(vector, data, geometry, model, parsed))
        other_data = replace(data, fixation_duration_ms=data.fixation_duration_ms * 2.)
        other_scorer = gen._prepare_score(other_data, geometry, model, include_accuracy=True, accuracy_tau=.2)
        other_local = fit._prepare_local_objective(other_data, geometry, model, parsed, other_scorer)
        self.assertEqual(other_local(vector)[0], fit.exploration_objective(vector, other_data, geometry, model, parsed))
        self.assertNotEqual(other_local(vector)[0], value)

    def test_disabled_and_saturated_duration_exactly_nest_existing_models(self):
        for attention in (False, True):
            _, model, params, geometry, data = case(attention=attention)
            base_model = replace(model, duration_observation=False)
            base_params = replace(params, observation_tau_ms=None)
            base = gen.run_model(replace(data, fixation_duration_ms=None), geometry, base_model, base_params)
            ignored = gen.run_model(data, geometry, base_model, base_params)
            saturated = gen.run_model(replace(data, fixation_duration_ms=np.full(data.fixations.shape, 1e9)),
                                      geometry, model, params)
            for other in (ignored, saturated):
                for name in ("fixation_probabilities", "belief_trajectory", "terminal_features", "choice_log_probabilities"):
                    np.testing.assert_array_equal(getattr(base, name), getattr(other, name))
                self.assertEqual(base.score.exploration_nll, other.score.exploration_nll)
                self.assertEqual(base.score.choice_nll, other.score.choice_nll)
            belief = base.belief_trajectory[0, 1]
            np.testing.assert_array_equal(gen.policy_logits(belief, 0, geometry, base_model, base_params),
                                          gen.policy_logits(belief, 0, geometry, model, params))

    def test_empty_and_zero_duration_trials(self):
        config, model, params, geometry, data = case(attention=True)
        zero = gen.run_model(replace(data, fixation_duration_ms=np.zeros(data.fixations.shape)), geometry, model, params)
        for trial, length in enumerate(data.lengths):
            for step in range(length):
                np.testing.assert_allclose(zero.belief_trajectory[trial, step + 2], zero.belief_trajectory[trial, 1], atol=1e-15)
        for indices in (np.array([2]), np.array([], dtype=int)):
            empty = replace(data, value_indices=data.value_indices[indices], fixations=data.fixations[indices, :0],
                            lengths=data.lengths[indices], trial_ids=data.trial_ids[indices],
                            chosen_paths=data.chosen_paths[indices], fixation_duration_ms=np.empty((len(indices), 0)))
            run = gen.run_model(empty, geometry, model, params, include_attention=True)
            self.assertEqual(run.attention_prior.shape, (len(indices), 0, 8))
            self.assertEqual(run.score.choice_nll, gen.score_model(empty, geometry, model, params).choice_nll)
            _, vector, _, local = objective_case(config, model, params, geometry, empty)
            value, gradient = local(vector)
            self.assertEqual(value, 0.)
            np.testing.assert_array_equal(gradient, 0.)

    def test_log_lhs_keeps_ms_coordinates_and_existing_parameter_sampling(self):
        config, model, params, geometry, data = case()
        parsed = fit.parse_fit_config(config["fit"], model)
        count = 200
        starts = fit.generate_lbfgsb_starts(parsed, count)
        np.testing.assert_array_equal(starts, fit.generate_lbfgsb_starts(parsed, count))
        unit = qmc.LatinHypercube(d=len(parsed.free_parameters), seed=parsed.seed).random(count)
        for column, parameter in enumerate(parsed.free_parameters):
            if parameter.name in ("gamma", "observation_tau_ms"):
                recovered = (np.log(starts[:, column]) - np.log(parameter.lower)) / np.log(parameter.upper / parameter.lower)
            else:
                recovered = (starts[:, column] - parameter.lower) / (parameter.upper - parameter.lower)
            np.testing.assert_allclose(recovered, unit[:, column], rtol=0., atol=3e-16)
        self.assertEqual(fit.decode_parameters(starts[0], model, parsed).observation_tau_ms, starts[0, -1])
        self.assertLess(starts[:, -1].min(), 2.)
        self.assertGreater(starts[:, -1].max(), 900.)

    def test_simulation_requires_explicit_duration_and_uses_same_channel(self):
        _, model, params, geometry, data = case(attention=True)
        values = model.value_levels[data.value_indices[:1]]
        for length in (0, 3):
            with self.assertRaisesRegex(ValueError, "explicit fixation_duration_ms"):
                gen.simulate_model(values, geometry, model, params, length, 17)
            durations = np.array([[30., 180., 70.]])[:, :length]
            run = gen.simulate_model(values, geometry, model, params, length, 17, fixation_duration_ms=durations)
            repeat = gen.simulate_model(values, geometry, model, params, length, 17, fixation_duration_ms=durations)
            np.testing.assert_array_equal(run.fixations, repeat.fixations)
            np.testing.assert_array_equal(run.observations, repeat.observations)
            for step in range(length):
                fixation = int(run.fixations[0, step])
                for node in range(14):
                    kernel = gen.observation_matrix(geometry.distances[fixation, node + 1], geometry.distances.max(),
                                                    model.confusion, params.q_near, params.a_far, params.gamma)
                    kd = gen._duration_kernel(kernel, durations[0, step], params.observation_tau_ms)
                    observation = int(np.flatnonzero(model.value_levels == run.observations[0, step + 1, node])[0])
                    expected = gen.bayesian_update(run.belief_trajectory[0, step + 1, node], observation, kd)
                    np.testing.assert_allclose(run.belief_trajectory[0, step + 2, node], expected, atol=2e-15)
            if length:
                changed = durations.copy()
                changed[0, 0] = 800.
                other = gen.simulate_model(values, geometry, model, params, length, 17, fixation_duration_ms=changed)
                np.testing.assert_array_equal(run.fixation_probabilities[:, 0], other.fixation_probabilities[:, 0])
                np.testing.assert_array_equal(run.belief_trajectory[:, :2], other.belief_trajectory[:, :2])

    def test_simulation_zero_duration_observation_weights_are_uniform(self):
        _, model, params, geometry, _ = case()
        params = replace(params, q_near=1., a_far=1.)
        values = np.ones((512, 14))
        run = gen.simulate_model(values, geometry, model, params, 1, 73,
                                 fixation_duration_ms=np.zeros((512, 1)))
        # Perfect base K would sample only category 1; K_D at D=0 samples U.
        np.testing.assert_array_equal(run.observations[:, 0], 1.)
        counts = np.array([(run.observations[:, 1] == level).mean() for level in model.value_levels])
        np.testing.assert_allclose(counts, np.full(6, 1. / 6.), rtol=0., atol=.02)
        np.testing.assert_allclose(run.belief_trajectory[:, 2], run.belief_trajectory[:, 1], atol=1e-15)


if __name__ == "__main__":
    unittest.main()
