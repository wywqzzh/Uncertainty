"""Fixed feature scales: probability equivalence, gradients and small fits."""

from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import softmax

from uncertainty.categorical import generative as direct, fitting as direct_fit
from uncertainty.categorical_hierarchical import generative as hierarchical, fitting as hierarchical_fit
import test_categorical_gradient as gradient_tests
from test_categorical_hierarchical import example, parameter_values, policy_reference
from test_categorical_model import _configuration


class FeatureNormalizationTests(unittest.TestCase):
    def test_direct_value_scale_endpoints(self):
        _, geometry, raw, _, _ = gradient_tests.CategoricalGradientTests().setup_case()
        for levels in (np.arange(1., 7.), np.arange(2., 14., 2.)):
            model = replace(raw, normalize_features=True, value_levels=levels)
            _, _, (offset, scale) = direct._prepare_policy_features(geometry, model)
            values = np.array([levels[0], (levels[0] + levels[-1]) / 2, levels[-1]])
            assert_allclose((values - offset) * scale, [0., .5, 1.], atol=1e-15)
        self.assertEqual(direct._prepare_policy_features(geometry, raw)[2], (0., 1.))

    def test_configuration_and_parameter_rules_are_unchanged(self):
        for fitting, mapping in ((direct_fit, _configuration()), (hierarchical_fit, example()[0])):
            raw = deepcopy(mapping["model"])
            raw.pop("normalize_features", None)
            model = fitting.parse_model_config(raw)
            self.assertFalse(model.normalize_features)
            normalized = fitting.parse_model_config({**raw, "normalize_features": True})
            self.assertEqual(fitting.parameter_names(model), fitting.parameter_names(normalized))
            fit = fitting.parse_fit_config(mapping["fit"], model)
            self.assertEqual(fit, fitting.parse_fit_config(mapping["fit"], normalized))
            with self.assertRaises(TypeError):
                fitting.parse_model_config({**raw, "normalize_features": "false"})

    def test_direct_manual_logits_and_equivalent_parameters(self):
        for mi in (False, True):
            data, geometry, raw, fit, vector = gradient_tests.CategoricalGradientTests().setup_case(information=mi, rank=1)
            model = replace(raw, normalize_features=True)
            params = direct_fit.decode_parameters(vector, model, fit)
            # Convert normalized coefficients into equivalent raw coefficients.
            equivalent = replace(params, beta_value=params.beta_value / 5,
                                 beta_distance=params.beta_distance / geometry.distances.max(),
                                 beta_tree=params.beta_tree / np.abs(geometry.tree_distances).max())
            run = direct.run_model(data, geometry, model, params)
            reference = direct.run_model(data, geometry, raw, equivalent)
            assert_allclose(run.fixation_probabilities, reference.fixation_probabilities, rtol=0, atol=1e-12)
            assert_array_equal(run.belief_trajectory, reference.belief_trajectory)
            assert_array_equal(run.value_trajectory, reference.value_trajectory)
            for trial, length in enumerate(data.lengths):
                current = 0
                for step in range(length):
                    belief = run.belief_trajectory[trial, step + 1]
                    means, _ = direct.belief_statistics(belief, raw.value_levels)
                    expected = direct.policy_logits(belief, current, geometry, raw, params)
                    expected += params.beta_value * ((means - 1) / 5 - means)
                    expected -= params.beta_distance * geometry.distances[current, 1:] * (1 / geometry.distances.max() - 1)
                    expected += params.beta_tree * geometry.tree_distances[current, 1:] * (1 / np.abs(geometry.tree_distances).max() - 1)
                    actual = direct.policy_logits(belief, current, geometry, model, params)
                    assert_allclose(actual, expected, rtol=0, atol=1e-12)
                    assert_allclose(softmax(actual), run.fixation_probabilities[trial, step], rtol=0, atol=1e-12)
                    current = data.fixations[trial, step]
            score = direct.score_model(data, geometry, model, params, include_accuracy=True)
            self.assertAlmostEqual(score.exploration_nll, run.score.exploration_nll, places=12)
            baseline = direct.score_model(data, geometry, raw, equivalent, include_accuracy=True)
            self.assertAlmostEqual(score.accuracy_loss, baseline.accuracy_loss, places=12)
            simulated = direct.simulate_model(data.value_indices + 1, geometry, model, params, 3, 9)
            expected_sim = direct.simulate_model(data.value_indices + 1, geometry, raw, equivalent, 3, 9)
            assert_array_equal(simulated.fixations, expected_sim.fixations)
            assert_array_equal(simulated.belief_trajectory, expected_sim.belief_trajectory)
            assert_allclose(simulated.fixation_probabilities, expected_sim.fixation_probabilities, rtol=0, atol=1e-12)

    def test_hierarchical_probability_layers_and_raw_statistics(self):
        _, raw, geometry, batch, data, params = example()
        model = replace(raw, normalize_features=True)
        equivalent = replace(params, beta_path_value=params.beta_path_value / 7.5,
                             beta_node_distance=params.beta_node_distance / geometry.distances.max(),
                             beta_node_tree=params.beta_node_tree / np.abs(geometry.tree_distances).max())
        run = hierarchical.run_model(data, geometry, model, params)
        reference = hierarchical.run_model(data, geometry, raw, equivalent)
        for field in ("fixation_probabilities", "path_probabilities", "conditional_probabilities",
                      "belief_trajectory", "value_trajectory", "uncertainty_trajectory"):
            assert_allclose(getattr(run, field), getattr(reference, field), rtol=0, atol=1e-12)
        for current in range(15):
            belief = np.random.default_rng(current).dirichlet(np.ones(6), size=14)
            actual = hierarchical.policy_probabilities(belief, current, geometry, model, params)
            expected = policy_reference(belief, current, geometry, equivalent)
            for a, b in zip(actual, expected):
                assert_allclose(a, b, rtol=0, atol=1e-12)
            _, means, _ = hierarchical.path_statistics(belief, geometry)
            assert_allclose(means, (belief @ raw.value_levels)[geometry.paths - 1].sum(axis=1), atol=1e-12)
        score = hierarchical.score_model(data, geometry, model, params, include_ranking=True)
        baseline = hierarchical.score_model(data, geometry, raw, equivalent, include_ranking=True)
        self.assertAlmostEqual(score.exploration_nll, run.score.exploration_nll, places=12)
        self.assertAlmostEqual(score.ranking_loss, baseline.ranking_loss, places=12)
        simulated = hierarchical.simulate_model(batch.node_values, geometry, model, params, 3, 9)
        expected = hierarchical.simulate_model(batch.node_values, geometry, raw, equivalent, 3, 9)
        assert_array_equal(simulated.fixations, expected.fixations)
        assert_array_equal(simulated.belief_trajectory, expected.belief_trajectory)
        assert_allclose(simulated.fixation_probabilities, expected.fixation_probabilities, rtol=0, atol=1e-12)

    def test_normalized_cached_gradients_and_probe_buffers(self):
        for rank in (0., 1.):
            for mi in (False, True):
                data, geometry, model, fit, vector = gradient_tests.CategoricalGradientTests().setup_case(information=mi, rank=rank)
                model = replace(model, normalize_features=True)
                scorer = direct._prepare_score(data, geometry, model, include_accuracy=rank > 0)
                local = direct_fit._prepare_local_objective(data, geometry, model, fit, scorer)
                objective = lambda x: direct_fit.exploration_objective(x, data, geometry, model, fit, scorer=scorer)
                self.check_gradient(local, objective, vector)
            mapping, model, geometry, _, data, params = example()
            model = replace(model, normalize_features=True)
            fit = replace(hierarchical_fit.parse_fit_config(mapping["fit"], model), rank_lambda=rank)
            vector = np.array([parameter_values(params)[p.name] for p in fit.free_parameters])
            local, _ = hierarchical_fit._prepare_objective(data, geometry, model, fit)
            objective = lambda x: hierarchical_fit.exploration_objective(x, data, geometry, model, fit)
            self.check_gradient(lambda x: local(x, True), objective, vector)

    def check_gradient(self, local, objective, vector):
        loss, gradient = local(vector)
        self.assertAlmostEqual(loss, objective(vector), places=10)
        numerical = np.empty(len(vector))
        for i in range(len(vector)):
            plus, minus = vector.copy(), vector.copy()
            plus[i] += 1e-5
            minus[i] -= 1e-5
            numerical[i] = (objective(plus) - objective(minus)) / 2e-5
        assert_allclose(gradient, numerical, rtol=2e-5, atol=5e-5)
        again = local(vector)
        assert_allclose(again[1], gradient, atol=1e-12)

    def test_both_optimizers_smoke_with_normalization(self):
        for fitting, kind in ((direct_fit, "direct"), (hierarchical_fit, "hierarchical")):
            if kind == "direct":
                data, geometry, model, fit, vector = gradient_tests.CategoricalGradientTests().setup_case(information=False, rank=1)
            else:
                mapping, model, geometry, _, data, params = example()
                fit = fitting.parse_fit_config(mapping["fit"], model)
                vector = np.array([parameter_values(params)[p.name] for p in fit.free_parameters])
            model = replace(model, normalize_features=True)
            free_names = {"q_near", "a_far", "gamma", "beta_value", "beta_path_value"}
            fixed = dict(fit.fixed_parameters)
            fixed.update((p.name, float(v)) for p, v in zip(fit.free_parameters, vector) if p.name not in free_names)
            fit = replace(fit, free_parameters=tuple(p for p in fit.free_parameters if p.name in free_names),
                          fixed_parameters=fixed)
            for optimizer in ("de_lbfgsb", "profile_de_lbfgsb"):
                options = {"population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 2}
                if kind == "hierarchical":
                    options["policy_starts"] = 2
                settings = replace(fit, optimizer=optimizer, optimizer_options=options)
                result = fitting.fit_exploration(data, geometry, model, settings)
                self.assertTrue(np.isfinite(result.score.exploration_nll))
                self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))
                self.assertEqual(result.free_parameter_names, tuple(p.name for p in settings.free_parameters))


if __name__ == "__main__":
    unittest.main()
