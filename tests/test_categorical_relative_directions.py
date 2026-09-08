"""Relative display directions are optional policy features, not metric geometry."""

from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import test_categorical_gradient as gradient_tests
from test_categorical_model import _configuration, _params, _trials
from uncertainty.categorical import generative as gen, fitting as fit
from uncertainty.task import make_geometry, prepare_trials, relative_direction_features


class RelativeDirectionTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.base = fit.parse_model_config(_configuration()["model"])
        self.names = ("relative_vertical", "relative_horizontal")

    def test_display_rows_columns_and_center(self):
        vertical, horizontal = relative_direction_features()
        rows = ((10, 14), (9, 4, 6, 13), (1, 0, 2), (8, 3, 5, 12), (7, 11))
        columns = ((8, 9), (7, 3, 4, 10), (1,), (0,), (2,), (11, 5, 6, 14), (12, 13))
        for table, groups in ((vertical, rows), (horizontal, columns)):
            self.assertEqual(table.shape, (15, 15))
            self.assertEqual(table.dtype, np.float64)
            self.assertFalse(table.flags.writeable)
            np.testing.assert_array_equal(table, -table.T)
            np.testing.assert_array_equal(np.diag(table), 0.)
            for source_level, sources in enumerate(groups):
                for target_level, targets in enumerate(groups):
                    expected = .5 if target_level > source_level else -.5 if target_level < source_level else 0.
                    np.testing.assert_array_equal(table[np.ix_(sources, targets)], expected)
        self.assertEqual((vertical[3, 8], horizontal[3, 8]), (0., -.5))
        self.assertEqual((vertical[3, 7], horizontal[3, 7]), (.5, 0.))
        self.assertEqual((vertical[1, 2], horizontal[1, 2]), (0., .5))

    def test_independent_opt_in_and_fixed_parameters(self):
        for enabled in ((), self.names[:1], self.names[1:], self.names):
            raw = _configuration()
            raw["model"]["enabled_biases"] += list(enabled)
            model = fit.parse_model_config(raw["model"])
            for name in enabled:
                raw["fit"]["parameters"]["beta_" + name] = {"bounds": [-10., 10.]}
            config = fit.parse_fit_config(raw["fit"], model)
            self.assertEqual(len(config.free_parameters), len(fit.parameter_names(self.base)) + len(enabled))
            for name in self.names:
                parameter = "beta_" + name
                self.assertEqual(parameter in fit.parameter_names(model), name in enabled)
                if name in enabled:
                    with self.assertRaisesRegex(ValueError, "required"):
                        gen.validate_parameters(model, _params())
                    raw["fit"]["parameters"][parameter] = {"fixed": -.3}
                else:
                    with self.assertRaises(ValueError):
                        gen.validate_parameters(model, replace(_params(), **{parameter: 1.}))
            fixed = fit.parse_fit_config(raw["fit"], model)
            values = np.array([(p.lower + p.upper) / 2 for p in fixed.free_parameters])
            decoded = fit.decode_parameters(values, model, fixed)
            for name in self.names:
                self.assertEqual(getattr(decoded, "beta_" + name), -.3 if name in enabled else None)
        raw = _configuration()
        raw["fit"]["parameters"]["beta_relative_vertical"] = {"bounds": [-10., 10.]}
        with self.assertRaisesRegex(ValueError, "inactive"):
            fit.parse_fit_config(raw["fit"], self.base)

    def test_policy_direction_sign_and_zero_regression(self):
        belief = np.tile(self.base.prior, (14, 1))
        tables = relative_direction_features()
        data = gen.prepare_data(prepare_trials(_trials(), self.geometry), self.base)
        base_run = gen.run_model(data, self.geometry, self.base, _params())
        for name, table in zip(self.names, tables):
            model = replace(self.base, enabled_biases=(*self.base.enabled_biases, name))
            for beta in (-.4, 0., .4):
                params = replace(_params(), **{"beta_" + name: beta})
                for current in range(15):
                    old = gen.policy_logits(belief, current, self.geometry, self.base, _params())
                    new = gen.policy_logits(belief, current, self.geometry, model, params)
                    np.testing.assert_allclose(new - old, beta * table[current, 1:], rtol=0, atol=1e-12)
                run = gen.run_model(data, self.geometry, model, params)
                np.testing.assert_array_equal(run.belief_trajectory, base_run.belief_trajectory)
                if beta == 0.:
                    self.assertEqual(run.score, base_run.score)
                    np.testing.assert_array_equal(run.fixation_probabilities, base_run.fixation_probabilities)

    def test_replay_and_simulation_use_actual_previous_node(self):
        for information, forgetting in ((False, False), (True, True)):
            model = replace(self.base, enabled_biases=(*self.base.enabled_biases, *self.names),
                            path_information=information, forgetting=forgetting,
                            switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
            params = replace(_params(), beta_relative_vertical=-.4, beta_relative_horizontal=.3,
                             beta_path_information=.8 if information else None,
                             retention=.8 if forgetting else None)
            trials = [dict(_trials()[0], trial_id=i, fixation_seq=seq)
                      for i, seq in enumerate(([3, 8, 7, 7, 12, 2], [], [1]))]
            data = gen.prepare_data(prepare_trials(trials, self.geometry), model)
            replay = gen.run_model(data, self.geometry, model, params)
            sim = gen.simulate_model(model.value_levels[data.value_indices], self.geometry, model, params, 6, 82)
            repeat = gen.simulate_model(model.value_levels[data.value_indices], self.geometry, model, params, 6, 82)
            np.testing.assert_array_equal(sim.fixations, repeat.fixations)
            np.testing.assert_array_equal(sim.belief_trajectory, repeat.belief_trajectory)
            score = gen.score_model(data, self.geometry, model, params, include_accuracy=True)
            self.assertAlmostEqual(score.exploration_nll, replay.score.exploration_nll, delta=1e-8)
            for run in (replay, sim):
                nll = accuracy = 0.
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
                        accuracy += gen._accuracy_loss_from_logits(logits, target - 1)
                        run_length = gen._advance_same_side_run(current, target, run_length, self.geometry.side)
                        current = target
                self.assertAlmostEqual(run.score.exploration_nll, nll, delta=1e-8)
                if run is replay:
                    self.assertAlmostEqual(score.accuracy_loss, accuracy, delta=1e-8)

    def test_cached_gradients_and_belief_feature_reuse(self):
        for information in (False, True):
            for accuracy in (0., 1.):
                data, geometry, model, config, values = gradient_tests.CategoricalGradientTests().setup_case(
                    information=information, rank=accuracy)
                model = replace(model, enabled_biases=(*model.enabled_biases, *self.names), forgetting=True)
                config = replace(config, free_parameters=(*config.free_parameters,
                                 *(fit.FreeParameter("beta_" + name, -10., 10.) for name in self.names)),
                                 fixed_parameters={**config.fixed_parameters, "retention": .8})
                scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0)
                records = []

                def prepare(*args, **kwargs):
                    record = Mock(wraps=gen._prepare_score(*args, **kwargs))
                    records.append(record)
                    return record

                with patch.object(fit, "_prepare_score", side_effect=prepare):
                    local = fit._prepare_local_objective(data, geometry, model, config, scorer)
                for betas in ((-.4, .3), (.4, -.3)):
                    vector = np.r_[values, betas]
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

    def test_three_optimizer_smoke_fits(self):
        data, geometry, model, config, _ = gradient_tests.CategoricalGradientTests().setup_case(
            information=False, rank=1.)
        model = replace(model, enabled_biases=(*model.enabled_biases, *self.names))
        for optimizer in ("lbfgsb", "de_lbfgsb", "profile_de_lbfgsb"):
            short = replace(config, optimizer=optimizer, free_parameters=(*config.free_parameters,
                            *(fit.FreeParameter("beta_" + name, -10., 10.) for name in self.names)),
                            optimizer_options={"population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 2})
            result = fit.fit_exploration(data, geometry, model, short)
            self.assertTrue(np.isfinite(result.objective_value))
            self.assertEqual(result.free_parameter_names, tuple(p.name for p in short.free_parameters))
            self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))


if __name__ == "__main__":
    unittest.main()
