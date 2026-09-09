"""Target-tree vertical preferences share coefficients across all fixations."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from test_categorical_model import _configuration, _params, _trials
import test_categorical_gradient as gradient_tests
from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import make_geometry, prepare_trials


class TargetVerticalTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.base = fit.parse_model_config(_configuration()["model"])
        self.model = replace(self.base, enabled_biases=(*self.base.enabled_biases, "target_vertical"))
        self.params = replace(_params(), beta_vertical_left=.7, beta_vertical_right=-.4)
        trials = [dict(_trials()[i % 2], trial_id=i, fixation_seq=seq)
                  for i, seq in enumerate(([1, 3, 7, 2, 5], [], [2]))]
        self.data = gen.prepare_data(prepare_trials(trials, self.geometry), self.model)

    def test_target_encoding_all_sources_and_packed_slots(self):
        belief = np.tile(self.base.prior, (14, 1))
        expected = np.array([0, 0, .35, -.35, -.2, .2, .35, .35, -.35, -.35, -.2, -.2, .2, .2])
        for current in range(15):
            old = gen.policy_logits(belief, current, self.geometry, self.base, _params())
            new = gen.policy_logits(belief, current, self.geometry, self.model, self.params)
            np.testing.assert_allclose(new-old, expected, rtol=0, atol=1e-12)
        packed = gen._pack_params(self.model, self.params)
        np.testing.assert_array_equal(packed[:20], gen._pack_params(self.base, _params()))
        np.testing.assert_array_equal(packed[20:26], np.zeros(6))
        np.testing.assert_array_equal(packed[26:], [.7, -.4])
        flags = gen._pack_biases(self.model)
        self.assertFalse(flags[11])
        self.assertTrue(flags[12])

    def test_configuration_and_fixed_parameters(self):
        path = Path(__file__).resolve().parents[1] / "scripts/descriptive/categorical_exploration_target_vertical.yaml"
        raw = yaml.safe_load(path.read_text())
        model = fit.parse_model_config(raw["model"])
        config = fit.parse_fit_config(raw["fit"], model)
        self.assertEqual(len(config.free_parameters), 18)
        self.assertEqual(fit.parameter_names(model)[-2:], ("beta_vertical_left", "beta_vertical_right"))
        self.assertFalse(model.separate_first_biases)
        for changes in ({"separate_first_biases": True},
                        {"enabled_biases": (*self.model.enabled_biases, "vertical")}):
            with self.assertRaises(ValueError):
                replace(self.model, **changes)
        with self.assertRaises(ValueError):
            gen.validate_parameters(self.model, _params())
        with self.assertRaises(ValueError):
            gen.validate_parameters(self.base, self.params)
        raw["fit"]["parameters"]["beta_vertical_left"] = {"fixed": .7}
        fixed = fit.parse_fit_config(raw["fit"], model)
        vector = np.array([(p.lower+p.upper)/2 for p in fixed.free_parameters])
        params = fit.decode_parameters(vector, model, fixed)
        self.assertEqual(len(fixed.free_parameters), 17)
        self.assertEqual(params.beta_vertical_left, .7)

    def test_equivalent_vertical_zero_and_unchanged_beliefs(self):
        for forgetting in (False, True):
            model = replace(self.model, forgetting=forgetting)
            params = replace(self.params, retention=.8 if forgetting else None)
            baseline = gen.run_model(self.data, self.geometry, replace(self.base, forgetting=forgetting),
                                     replace(_params(), retention=params.retention))
            changed = gen.run_model(self.data, self.geometry, model, params)
            np.testing.assert_array_equal(changed.belief_trajectory, baseline.belief_trajectory)
            for coefficient in (0., .6):
                equal = replace(params, beta_vertical_left=coefficient, beta_vertical_right=coefficient)
                old_model = replace(model, enabled_biases=(*self.base.enabled_biases, "vertical"))
                old_params = replace(equal, beta_vertical_left=None, beta_vertical_right=None,
                                     beta_vertical=coefficient)
                new = gen.run_model(self.data, self.geometry, model, equal)
                old = gen.run_model(self.data, self.geometry, old_model, old_params)
                np.testing.assert_allclose(new.fixation_probabilities, old.fixation_probabilities, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(new.belief_trajectory, old.belief_trajectory)
                self.assertAlmostEqual(new.score.exploration_nll, old.score.exploration_nll, delta=1e-8)
                if coefficient == 0:
                    np.testing.assert_array_equal(new.fixation_probabilities, baseline.fixation_probabilities)

    def test_score_replay_simulation_and_public_policy(self):
        model = replace(self.model, forgetting=True, switch_mode="exponential",
                        switch_center=2.66, switch_tau=1.762726437)
        params = replace(self.params, retention=.8)
        replay = gen.run_model(self.data, self.geometry, model, params)
        score = gen.score_model(self.data, self.geometry, model, params, include_accuracy=True)
        simulation = gen.simulate_model(model.value_levels[self.data.value_indices], self.geometry, model, params, 4, 42)
        repeated = gen.simulate_model(model.value_levels[self.data.value_indices], self.geometry, model, params, 4, 42)
        np.testing.assert_array_equal(simulation.fixations, repeated.fixations)
        for run in (replay, simulation):
            nll = accuracy = 0.
            for trial, length in enumerate(run.lengths):
                current = same_run = 0
                for step in range(length):
                    logits = gen.policy_logits(run.belief_trajectory[trial, step+1], current,
                                               self.geometry, model, params, same_side_run=same_run)
                    probability = np.exp(logits-logits.max())
                    probability /= probability.sum()
                    np.testing.assert_allclose(run.fixation_probabilities[trial, step], probability, rtol=0, atol=1e-12)
                    target = int(run.fixations[trial, step])
                    nll += gen._nll_from_logits(logits, target-1)
                    accuracy += gen._accuracy_loss_from_logits(logits, target-1)
                    same_run = gen._advance_same_side_run(current, target, same_run, self.geometry.side)
                    current = target
            self.assertAlmostEqual(run.score.exploration_nll, nll, delta=1e-8)
            if run is replay:
                self.assertAlmostEqual(score.exploration_nll, nll, delta=1e-8)
                self.assertAlmostEqual(score.accuracy_loss, accuracy, delta=1e-8)

    def test_analytic_gradients_and_cache_reuse(self):
        for information, accuracy in ((False, 0.), (False, 2.), (True, 2.)):
            data, geometry, model, config, values = gradient_tests.CategoricalGradientTests().setup_case(information=information, rank=accuracy)
            model = replace(model, enabled_biases=(*model.enabled_biases, "target_vertical"),
                            forgetting=True, switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
            config = replace(config, free_parameters=(*config.free_parameters,
                             fit.FreeParameter("beta_vertical_left", -10., 10.),
                             fit.FreeParameter("beta_vertical_right", -10., 10.)),
                             fixed_parameters={**config.fixed_parameters, "retention": .8})
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0)
            records = []
            def prepare(*args, **kwargs):
                record = Mock(wraps=gen._prepare_score(*args, **kwargs))
                records.append(record)
                return record
            with patch.object(fit, "_prepare_score", side_effect=prepare):
                local = fit._prepare_local_objective(data, geometry, model, config, scorer)
            for sign in (-1., 1.):
                vector = np.r_[values, sign*np.array([.7, -.4])]
                loss, gradient = local(vector)
                self.assertAlmostEqual(loss, fit.exploration_objective(vector, data, geometry, model, config, scorer=scorer), delta=1e-8)
                for i, parameter in enumerate(config.free_parameters):
                    if not parameter.name.startswith("beta_"):
                        continue
                    plus, minus = vector.copy(), vector.copy()
                    plus[i] += 1e-5
                    minus[i] -= 1e-5
                    numerical = (local(plus)[0]-local(minus)[0])/2e-5
                    self.assertAlmostEqual(gradient[i], numerical, delta=5e-5)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].call_count, 1)

    def test_small_fit_smoke(self):
        data, geometry, model, config, vector = gradient_tests.CategoricalGradientTests().setup_case(information=False, rank=2.)
        model = replace(model, enabled_biases=(*model.enabled_biases, "target_vertical"), forgetting=True)
        config = replace(config, optimizer="lbfgsb", free_parameters=(*config.free_parameters,
                         fit.FreeParameter("beta_vertical_left", -10., 10.),
                         fit.FreeParameter("beta_vertical_right", -10., 10.)),
                         fixed_parameters={**config.fixed_parameters, "retention": .8},
                         optimizer_options={"lbfgsb_maxiter": 2})
        result = fit.fit_exploration(data, geometry, model, config, initial_values=np.r_[vector, .7, -.4])
        self.assertTrue(np.isfinite(result.objective_value))
        self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))


if __name__ == "__main__":
    unittest.main()
