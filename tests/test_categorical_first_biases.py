"""First-fixation policy coefficients share beliefs but not later bias weights."""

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


class FirstBiasTests(unittest.TestCase):
    def setUp(self):
        self.geometry = make_geometry(1.)
        self.base = fit.parse_model_config(_configuration()["model"])
        self.model = replace(self.base, separate_first_biases=True)
        self.params = replace(_params(), beta_first_distance=.3, beta_first_side=.2,
                              beta_first_vertical=0., beta_first_class=(.1, -.2, .05))
        self.names = fit.parameter_names(self.model)[-6:]
        self.trials = [dict(_trials()[i % 2], trial_id=i, fixation_seq=seq)
                       for i, seq in enumerate(([1, 3, 7, 2, 5], [], [1]))]
        self.data = gen.prepare_data(prepare_trials(self.trials, self.geometry), self.model)

    def test_config_parameter_count_fixed_values_and_inactive_rejection(self):
        path = Path(__file__).resolve().parents[1] / "scripts/descriptive/categorical_entropy.yaml"
        raw = yaml.safe_load(path.read_text())
        raw["model"].update(separate_first_biases=True, forgetting=True)
        biases = raw["model"]["enabled_biases"]
        biases.remove("target_vertical")
        biases.extend(("vertical", "relative_vertical", "relative_horizontal"))
        rules = raw["fit"]["parameters"]
        del rules["beta_vertical_left"], rules["beta_vertical_right"]
        rules["retention"] = {"bounds": [0., 1.]}
        for key in ("beta_vertical", "beta_relative_vertical", "beta_relative_horizontal",
                    "beta_first_side", "beta_first_vertical", "beta_first_class1",
                    "beta_first_class2", "beta_first_class3"):
            rules[key] = {"bounds": [-10., 10.]}
        rules["beta_first_distance"] = {"bounds": [0., 20.]}
        model = fit.parse_model_config(raw["model"])
        config = fit.parse_fit_config(raw["fit"], model)
        self.assertEqual(len(config.free_parameters), 25)
        self.assertEqual(fit.parameter_names(model)[-6:], self.names)
        self.assertEqual(fit.parameter_names(replace(model, separate_first_biases=False)),
                         fit.parameter_names(model)[:-6])
        with self.assertRaisesRegex(ValueError, "required"):
            gen.validate_parameters(self.model, _params())
        with self.assertRaises(ValueError):
            gen.validate_parameters(self.base, self.params)
        raw["model"]["separate_first_biases"] = False
        with self.assertRaisesRegex(ValueError, "inactive"):
            fit.parse_fit_config(raw["fit"], fit.parse_model_config(raw["model"]))
        raw["model"]["separate_first_biases"] = True
        raw["fit"]["parameters"]["beta_first_class2"] = {"fixed": -.2}
        fixed = fit.parse_fit_config(raw["fit"], model)
        vector = np.array([(p.lower + p.upper) / 2 for p in fixed.free_parameters])
        self.assertEqual(len(fixed.free_parameters), 24)
        self.assertEqual(fit.decode_parameters(vector, model, fixed).beta_first_class[1], -.2)
        del raw["fit"]["parameters"]["beta_first_side"]
        with self.assertRaisesRegex(ValueError, "missing"):
            fit.parse_fit_config(raw["fit"], model)

    def test_equivalent_center_coefficients_reproduce_entire_replay(self):
        old_model = replace(self.base, enabled_biases=(*self.base.enabled_biases,
                            "vertical", "relative_vertical", "relative_horizontal"))
        old_params = replace(_params(), beta_vertical=.4, beta_relative_vertical=-.1,
                             beta_relative_horizontal=.3)
        model = replace(old_model, separate_first_biases=True)
        params = replace(old_params, beta_first_distance=old_params.beta_distance,
                         beta_first_side=old_params.beta_side - old_params.beta_relative_horizontal,
                         beta_first_vertical=old_params.beta_vertical + old_params.beta_relative_vertical,
                         beta_first_class=old_params.beta_class)
        old = gen.run_model(self.data, self.geometry, old_model, old_params)
        new = gen.run_model(self.data, self.geometry, model, params)
        np.testing.assert_array_equal(old.belief_trajectory, new.belief_trajectory)
        np.testing.assert_allclose(old.fixation_probabilities, new.fixation_probabilities,
                                   rtol=0, atol=1e-12)
        self.assertAlmostEqual(old.score.exploration_nll, new.score.exploration_nll, delta=1e-8)
        # Opt-in cannot change the packed indices or behavior of an old model.
        np.testing.assert_array_equal(gen._pack_params(old_model, old_params), gen._pack_params(model, params)[:20])
        self.assertFalse(fit.parse_model_config(_configuration()["model"]).separate_first_biases)

    def test_stage_isolation_and_independent_first_bias_set(self):
        reference = gen.run_model(self.data, self.geometry, self.model, self.params)
        for key, value, first in (("beta_first_side", 1., True), ("beta_side", 1., False)):
            run = gen.run_model(self.data, self.geometry, self.model, replace(self.params, **{key: value}))
            np.testing.assert_array_equal(run.belief_trajectory, reference.belief_trajectory)
            unchanged = slice(1, None) if first else 0
            np.testing.assert_array_equal(run.fixation_probabilities[:, unchanged],
                                          reference.fixation_probabilities[:, unchanged])
            self.assertFalse(np.allclose(run.fixation_probabilities[0], reference.fixation_probabilities[0]))
        no_later = replace(self.model, enabled_biases=())
        params = replace(self.params, beta_distance=None, beta_side=None, beta_switch=None,
                         beta_class=None, beta_tree=None)
        run = gen.run_model(self.data, self.geometry, no_later, params)
        np.testing.assert_array_equal(run.fixation_probabilities[:, 0], reference.fixation_probabilities[:, 0])

    def test_score_public_policy_and_simulation_agree(self):
        for information, forgetting in ((False, False), (True, True)):
            model = replace(self.model, path_information=information, forgetting=forgetting,
                            switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
            params = replace(self.params, beta_path_information=.8 if information else None,
                             retention=.8 if forgetting else None)
            replay = gen.run_model(self.data, self.geometry, model, params)
            score = gen.score_model(self.data, self.geometry, model, params, include_accuracy=True)
            self.assertAlmostEqual(score.exploration_nll, replay.score.exploration_nll, delta=1e-8)
            old = gen.run_model(self.data, self.geometry, replace(model, separate_first_biases=False),
                                replace(params, beta_first_distance=None, beta_first_side=None,
                                        beta_first_vertical=None, beta_first_class=None))
            np.testing.assert_array_equal(replay.belief_trajectory, old.belief_trajectory)
            values = model.value_levels[self.data.value_indices]
            sim = gen.simulate_model(values, self.geometry, model, params, 4, 42)
            again = gen.simulate_model(values, self.geometry, model, params, 4, 42)
            np.testing.assert_array_equal(sim.fixations, again.fixations)
            np.testing.assert_array_equal(sim.belief_trajectory, again.belief_trajectory)
            for run in (replay, sim):
                nll = accuracy = 0.
                for trial, length in enumerate(run.lengths):
                    current = same_run = 0
                    for step in range(length):
                        logits = gen.policy_logits(run.belief_trajectory[trial, step + 1], current,
                                                   self.geometry, model, params, same_side_run=same_run)
                        probability = np.exp(logits - logits.max())
                        probability /= probability.sum()
                        np.testing.assert_allclose(run.fixation_probabilities[trial, step], probability,
                                                   rtol=0, atol=1e-12)
                        target = int(run.fixations[trial, step])
                        nll += gen._nll_from_logits(logits, target - 1)
                        accuracy += gen._accuracy_loss_from_logits(logits, target - 1)
                        same_run = gen._advance_same_side_run(current, target, same_run, self.geometry.side)
                        current = target
                self.assertAlmostEqual(run.score.exploration_nll, nll, delta=1e-8)
                if run is replay:
                    self.assertAlmostEqual(score.accuracy_loss, accuracy, delta=1e-8)

    def test_analytic_gradients_and_policy_only_cache_reuse(self):
        for information, accuracy in ((False, 0.), (False, 2.), (True, 0.), (True, 2.)):
            data, geometry, model, config, values = gradient_tests.CategoricalGradientTests().setup_case(
                information=information, rank=accuracy)
            model = replace(model, separate_first_biases=True, forgetting=True,
                            switch_mode="exponential", switch_center=2.66, switch_tau=1.762726437)
            config = replace(config, free_parameters=(*config.free_parameters,
                             *(fit.FreeParameter(name, -10., 10.) for name in self.names)),
                             fixed_parameters={**config.fixed_parameters, "retention": .8})
            scorer = gen._prepare_score(data, geometry, model, include_accuracy=accuracy > 0)
            records = []

            def prepare(*args, **kwargs):
                record = Mock(wraps=gen._prepare_score(*args, **kwargs))
                records.append(record)
                return record

            with patch.object(fit, "_prepare_score", side_effect=prepare):
                local = fit._prepare_local_objective(data, geometry, model, config, scorer)
            with self.subTest(information=information, accuracy=accuracy):
                for sign in (-1., 1.):
                    vector = np.r_[values, sign * np.array([.3, .2, .1, .4, -.2, .05])]
                    loss, gradient = local(vector)
                    for i, parameter in enumerate(config.free_parameters):
                        if not parameter.name.startswith("beta_"):
                            continue
                        plus, minus = vector.copy(), vector.copy()
                        plus[i] += 1e-5
                        minus[i] -= 1e-5
                        numerical = (local(plus)[0] - local(minus)[0]) / 2e-5
                        self.assertAlmostEqual(gradient[i], numerical, delta=5e-5)
                    expected = fit.exploration_objective(vector, data, geometry, model, config, scorer=scorer)
                    self.assertAlmostEqual(loss, expected, delta=1e-8)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].call_count, 1)

    def test_three_small_optimizer_smokes(self):
        data, geometry, model, config, _ = gradient_tests.CategoricalGradientTests().setup_case(information=False, rank=2.)
        model = replace(model, separate_first_biases=True)
        for optimizer in ("lbfgsb", "de_lbfgsb", "profile_de_lbfgsb"):
            short = replace(config, optimizer=optimizer, free_parameters=(*config.free_parameters,
                            *(fit.FreeParameter(name, -10., 10.) for name in self.names)),
                            optimizer_options={"population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 2})
            result = fit.fit_exploration(data, geometry, model, short)
            self.assertTrue(np.isfinite(result.objective_value))
            self.assertEqual(result.free_parameter_names, tuple(p.name for p in short.free_parameters))
            self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))


if __name__ == "__main__":
    unittest.main()
