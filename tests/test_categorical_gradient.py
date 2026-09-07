"""Regression and derivative checks for cached local exploration fitting."""

from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from uncertainty.categorical import decode_parameters, parse_fit_config, parse_model_config, prepare_data, run_model
from uncertainty.categorical import generative, fitting
from uncertainty.task import make_geometry, prepare_trials
from test_categorical_model import _configuration, _params, _trials


class CategoricalGradientTests(unittest.TestCase):
    def setup_case(self, information=True, entropy=True, biases=None, rank=0.0):
        configuration = deepcopy(_configuration())
        configuration["model"]["path_information"] = information
        if biases is not None:
            configuration["model"]["enabled_biases"] = biases
        model = parse_model_config(configuration["model"])
        rules = configuration["fit"]["parameters"]
        for name in ("beta_descendant", "beta_ancestor", "beta_same_level"):
            rules.setdefault(name, {"bounds": [-10., 10.]})
        if information:
            rules["beta_path_information"] = {"bounds": [0., 100.]}
        if not entropy:
            rules["beta_uncertainty"] = {"fixed": 0.}
        configuration["fit"]["parameters"] = {name: rules[name] for name in fitting.parameter_names(model)}
        fit = replace(parse_fit_config(configuration["fit"], model), rank_lambda=rank)
        geometry = make_geometry(1.0)
        trials = _trials() + [dict(_trials()[0], trial_id=3, fixation_seq=[]),
                              dict(_trials()[0], trial_id=4, fixation_seq=[7, 7, 1])]
        data = prepare_data(prepare_trials(trials, geometry), model)
        values = dict(vars(_params()))
        values.update({f"beta_class{i+1}": v for i, v in enumerate(values.pop("beta_class"))})
        values["beta_path_information"] = 3.0
        values.update(beta_descendant=.4, beta_ancestor=-.3, beta_same_level=.2)
        vector = np.array([values[p.name] for p in fit.free_parameters])
        return data, geometry, model, fit, vector

    def test_cached_states_scores_gradients_for_all_three_models(self):
        for information, entropy in ((False, True), (True, False), (True, True)):
            for rank in (0., .3):
                with self.subTest(information=information, entropy=entropy, rank=rank):
                    data, geometry, model, fit, vector = self.setup_case(information, entropy, rank=rank)
                    scorer = generative._prepare_score(data, geometry, model, include_ranking=rank > 0)
                    local = fitting._prepare_local_objective(data, geometry, model, fit, scorer)
                    objective, gradient = local(vector)
                    expected = fitting.exploration_objective(vector, data, geometry, model, fit, scorer=scorer)
                    self.assertEqual(objective, expected)
                    numerical = []
                    for index in range(vector.size):
                        plus, minus = vector.copy(), vector.copy()
                        plus[index] += 1e-5
                        minus[index] -= 1e-5
                        a = fitting.exploration_objective(plus, data, geometry, model, fit, scorer=scorer)
                        b = fitting.exploration_objective(minus, data, geometry, model, fit, scorer=scorer)
                        numerical.append((a-b) / 2e-5)
                    np.testing.assert_allclose(gradient, numerical, atol=5e-5, rtol=1e-5)

    def test_state_order_and_no_mutation_of_saved_replay(self):
        data, geometry, model, fit, vector = self.setup_case()
        params = decode_parameters(vector, model, fit)
        run = run_model(data, geometry, model, params)
        features = np.empty((int(data.lengths.sum()), 14, 3))
        record = generative._prepare_score(data, geometry, model, prediction_features=features)
        self.assertEqual(record(params).exploration_nll, run.score.exploration_nll)
        active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
        np.testing.assert_array_equal(features[:, :, 0], run.value_trajectory[:, 1:-1][active])
        np.testing.assert_array_equal(features[:, :, 1], run.uncertainty_trajectory[:, 1:-1][active])
        beliefs = np.ascontiguousarray(run.belief_trajectory[:, 1:-1][active])
        information = np.empty((len(beliefs), 14))
        native, _ = generative.information_batch_kernel()
        generative.fill_path_information_batch(beliefs, information, native)
        np.testing.assert_allclose(features[:, :, 2], information, rtol=0, atol=1e-12)
        repeat = run_model(data, geometry, model, params)
        np.testing.assert_array_equal(run.belief_trajectory, repeat.belief_trajectory)
        np.testing.assert_array_equal(run.fixation_probabilities, repeat.fixation_probabilities)

    def test_cache_reused_for_policy_and_invalidated_for_every_observation_parameter(self):
        data, geometry, model, fit, vector = self.setup_case()
        scorer = generative._prepare_score(data, geometry, model)
        prepare = fitting._prepare_score
        recorded = []

        def factory(*args, **kwargs):
            record = prepare(*args, **kwargs)
            def counted(params):
                recorded.append((params.q_near, params.a_far, params.gamma))
                return record(params)
            return counted

        with patch.object(fitting, "_prepare_score", side_effect=factory):
            local = fitting._prepare_local_objective(data, geometry, model, fit, scorer)
        first = local(vector)
        changed = vector.copy()
        for index, parameter in enumerate(fit.free_parameters):
            if parameter.name.startswith("beta_"):
                changed[index] += .1
        local(changed)
        self.assertEqual(len(recorded), 1)
        repeated = local(vector)
        np.testing.assert_array_equal(first[1], repeated[1])
        for name in ("q_near", "a_far", "gamma"):
            index = [p.name for p in fit.free_parameters].index(name)
            changed[index] += .01
            objective, _ = local(changed)
            self.assertEqual(objective, fitting.exploration_objective(changed, data, geometry, model, fit))
        self.assertEqual(len(recorded), 4)

    def test_fixed_parameters_empty_predictions_and_observation_bounds(self):
        for biases in (
            (),
            ("distance", "class"),
            ("tree", "descendant", "ancestor", "same_level"),
        ):
            data, geometry, model, fit, vector = self.setup_case(biases=biases)
            for parameter_index in range(3):
                for boundary in (fit.free_parameters[parameter_index].lower, fit.free_parameters[parameter_index].upper):
                    candidate = vector.copy()
                    candidate[parameter_index] = boundary
                    scorer = generative._prepare_score(data, geometry, model)
                    local = fitting._prepare_local_objective(data, geometry, model, fit, scorer)
                    with patch.object(fitting, "exploration_objective", wraps=fitting.exploration_objective) as probe:
                        loss, gradient = local(candidate)
                    self.assertTrue(np.isfinite(loss) and np.all(np.isfinite(gradient)))
                    for call in probe.call_args_list:
                        for value, parameter in zip(call.args[0], fit.free_parameters):
                            self.assertGreaterEqual(value, parameter.lower)
                            self.assertLessEqual(value, parameter.upper)
            fixed = dict(fit.fixed_parameters)
            fixed.update({p.name: float(v) for p, v in zip(fit.free_parameters[:3], vector[:3])})
            fit = replace(fit, free_parameters=fit.free_parameters[3:], fixed_parameters=fixed)
            empty = replace(data, fixations=data.fixations[:, :0], lengths=np.zeros_like(data.lengths))
            scorer = generative._prepare_score(empty, geometry, model)
            local = fitting._prepare_local_objective(empty, geometry, model, fit, scorer)
            loss, gradient = local(vector[3:])
            self.assertEqual(loss, 0.)
            np.testing.assert_array_equal(gradient, np.zeros(len(vector)-3))

    def test_ranking_tie_subgradient_and_extreme_logits(self):
        data, geometry, model, fit, vector = self.setup_case(rank=.7)
        scorer = generative._prepare_score(data, geometry, model, include_ranking=True)
        local = fitting._prepare_local_objective(data, geometry, model, fit, scorer)
        # Every policy coefficient zero produces tied wrong candidates.
        vector[3:] = 0.0
        value, gradient = local(vector)
        rng = np.random.default_rng(983)
        for _ in range(8):
            delta = np.r_[np.zeros(3), rng.uniform(-.01, .01, len(vector)-3)]
            # Keep the nonnegative MI coefficient inside its bounds.
            mi_index = [p.name for p in fit.free_parameters].index("beta_path_information")
            delta[mi_index] = abs(delta[mi_index])
            candidate = fitting.exploration_objective(vector+delta, data, geometry, model, fit, scorer=scorer)
            self.assertGreaterEqual(candidate, value + gradient @ delta - 1e-10)
        for index, parameter in enumerate(fit.free_parameters):
            if parameter.name.startswith("beta_"):
                vector[index] = parameter.upper
        value, gradient = local(vector)
        self.assertTrue(np.isfinite(value) and np.all(np.isfinite(gradient)))
        self.assertEqual(value, fitting.exploration_objective(vector, data, geometry, model, fit, scorer=scorer))


if __name__ == "__main__":
    unittest.main()
