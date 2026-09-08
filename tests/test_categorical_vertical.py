"""Opt-in vertical preference: configuration, replay, and cached gradients."""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import test_categorical_gradient as gradient_tests
from test_categorical_model import _configuration, _params, _trials
from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import make_geometry, prepare_trials


class VerticalBiasTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.0)
        self.base = fit.parse_model_config(_configuration()["model"])
        self.model = replace(self.base, enabled_biases=(*self.base.enabled_biases, "vertical"))
        self.data = gen.prepare_data(prepare_trials(_trials(), self.geometry), self.model)

    def test_opt_in_parameter_rules(self):
        raw = _configuration()
        self.assertNotIn("beta_vertical", fit.parameter_names(self.base))
        self.assertIsNone(_params().beta_vertical)
        with self.assertRaisesRegex(ValueError, "beta_vertical.*required"):
            gen.validate_parameters(self.model, _params())
        with self.assertRaisesRegex(ValueError, "beta_vertical.*inactive"):
            gen.validate_parameters(self.base, replace(_params(), beta_vertical=0.))
        with self.assertRaisesRegex(ValueError, "missing"):
            fit.parse_fit_config(raw["fit"], self.model)
        raw["fit"]["parameters"]["beta_vertical"] = {"bounds": [-10., 10.]}
        with self.assertRaisesRegex(ValueError, "inactive"):
            fit.parse_fit_config(raw["fit"], self.base)
        bounded = fit.parse_fit_config(raw["fit"], self.model)
        self.assertEqual(bounded.free_parameters[-1].name, "beta_vertical")
        raw["fit"]["parameters"]["beta_vertical"] = {"fixed": -.4}
        fixed = fit.parse_fit_config(raw["fit"], self.model)
        self.assertNotIn("beta_vertical", [p.name for p in fixed.free_parameters])
        values = np.array([(p.lower + p.upper) / 2 for p in fixed.free_parameters])
        self.assertEqual(fit.decode_parameters(values, self.model, fixed).beta_vertical, -.4)

    def test_signed_geometry_feature_and_zero_regression(self):
        belief = np.tile(self.model.prior, (14, 1))
        feature = .5 * np.sign(self.geometry.coordinates[1:, 1])
        np.testing.assert_array_equal(feature[:2], [0., 0.])
        for beta in (-.6, 0., .6):
            params = replace(_params(), beta_vertical=beta)
            for current in (0, 3, 4):
                old = gen.policy_logits(belief, current, self.geometry, self.base, _params())
                new = gen.policy_logits(belief, current, self.geometry, self.model, params)
                np.testing.assert_allclose(new - old, beta * feature, rtol=0, atol=1e-12)
        for information in (False, True):
            for forgetting in (False, True):
                base = replace(self.base, path_information=information, forgetting=forgetting)
                model = replace(base, enabled_biases=(*base.enabled_biases, "vertical"))
                params = replace(_params(), beta_path_information=.8 if information else None,
                                 retention=.8 if forgetting else None)
                args = (self.data, self.geometry)
                old = gen.run_model(*args, base, params)
                new = gen.run_model(*args, model, replace(params, beta_vertical=0.))
                self.assertEqual(old.score, new.score)
                np.testing.assert_array_equal(old.fixation_probabilities, new.fixation_probabilities)
                np.testing.assert_array_equal(old.belief_trajectory, new.belief_trajectory)
                values = base.value_levels[self.data.value_indices]
                a = gen.simulate_model(values, self.geometry, base, params, 4, 89)
                b = gen.simulate_model(values, self.geometry, model, replace(params, beta_vertical=0.), 4, 89)
                np.testing.assert_array_equal(a.fixations, b.fixations)
                np.testing.assert_array_equal(a.belief_trajectory, b.belief_trajectory)

    def test_public_policy_matches_replay_and_simulation(self):
        model = replace(self.model, path_information=True, forgetting=True,
                        switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
        params = replace(_params(), beta_vertical=-.4, beta_path_information=.8, retention=.8)
        replay = gen.run_model(self.data, self.geometry, model, params)
        score = gen.score_model(self.data, self.geometry, model, params)
        self.assertEqual(score, replay.score)
        sim = gen.simulate_model(model.value_levels[self.data.value_indices], self.geometry,
                                 model, params, 5, 89)
        for run in (replay, sim):
            nll = 0.
            for trial, length in enumerate(run.lengths):
                current = run_length = 0
                for step in range(length):
                    logits = gen.policy_logits(run.belief_trajectory[trial, step + 1], current,
                                               self.geometry, model, params, same_side_run=run_length)
                    probability = np.exp(logits - logits.max())
                    probability /= probability.sum()
                    np.testing.assert_allclose(run.fixation_probabilities[trial, step], probability,
                                               rtol=0, atol=1e-12)
                    target = int(run.fixations[trial, step])
                    nll += gen._nll_from_logits(logits, target - 1)
                    run_length = gen._advance_same_side_run(current, target, run_length, self.geometry.side)
                    current = target
            self.assertAlmostEqual(nll, run.score.exploration_nll, delta=1e-8)

    def test_cached_gradient_and_feature_reuse(self):
        for information in (False, True):
            for accuracy in (0., 1.):
                data, geometry, model, config, values = gradient_tests.CategoricalGradientTests().setup_case(
                    information=information, rank=accuracy)
                model = replace(model, enabled_biases=(*model.enabled_biases, "vertical"),
                                switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437,
                                forgetting=True)
                config = replace(config, free_parameters=(*config.free_parameters,
                                 fit.FreeParameter("beta_vertical", -10., 10.)),
                                 fixed_parameters={**config.fixed_parameters, "retention": .8})
                scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0)
                records = []

                def prepare(*args, **kwargs):
                    record = Mock(wraps=gen._prepare_score(*args, **kwargs))
                    records.append(record)
                    return record

                with patch.object(fit, "_prepare_score", side_effect=prepare):
                    local = fit._prepare_local_objective(data, geometry, model, config, scorer)
                for beta in (-.4, .4):
                    vector = np.append(values, beta)
                    loss, gradient = local(vector)
                    expected = fit.exploration_objective(vector, data, geometry, model, config, scorer=scorer)
                    self.assertAlmostEqual(loss, expected, delta=1e-8)
                    for i, parameter in enumerate(config.free_parameters):
                        if not parameter.name.startswith("beta_"):
                            continue
                        plus, minus = vector.copy(), vector.copy()
                        plus[i] += 1e-5
                        minus[i] -= 1e-5
                        numerical = (local(plus)[0] - local(minus)[0]) / 2e-5
                        self.assertAlmostEqual(gradient[i], numerical, delta=5e-5)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0].call_count, 1)


if __name__ == "__main__":
    unittest.main()
