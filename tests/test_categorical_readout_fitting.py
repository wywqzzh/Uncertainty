"""Readout configuration, packed-gradient mapping, and observation-cache checks."""

from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from uncertainty.categorical import fitting, generative, prepare_data
from uncertainty.categorical.readout import parameter_count, parameter_names
from uncertainty.task import make_geometry, prepare_trials
from test_categorical_model import _configuration, _trials


class ReadoutFittingTests(unittest.TestCase):
    def case(self, kind="linear"):
        configuration = _configuration()
        configuration["model"].update(readout=kind, readout_hidden_size=2, forgetting=True)
        model = fitting.parse_model_config(configuration["model"])
        rules = {name: {"bounds": [-1., 1.]} for name in fitting.parameter_names(model)
                 if not name.startswith("readout_")}
        rules.update(q_near={"bounds": [.6, .95]}, a_far={"bounds": [.1, .9]},
                     gamma={"bounds": [.5, 2.]}, retention={"bounds": [.2, .95]})
        if kind != "local":
            rules["readout"] = {"bounds": [-1., 1.]}
        mapping = dict(optimizer="lbfgsb", seed=7, optimizer_options={"lbfgsb_maxiter": 2},
                       parameters=rules)
        fit = fitting.parse_fit_config(mapping, model)
        values = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        rng = np.random.default_rng(4)
        for index, parameter in enumerate(fit.free_parameters):
            if parameter.name.startswith("readout_"):
                values[index] = rng.uniform(-.15, .15)
        return model, mapping, fit, values

    def test_shorthand_explicit_rules_and_decode(self):
        for kind in ("linear", "mlp"):
            with self.subTest(kind=kind):
                model, mapping, fit, values = self.case(kind)
                names = parameter_names(kind, 2)
                self.assertEqual(len(names), parameter_count(kind, 2))
                self.assertEqual(fitting.parameter_names(model)[-len(names):], names)
                self.assertNotIn("beta_value", fitting.parameter_names(model))
                self.assertNotIn("beta_uncertainty", fitting.parameter_names(model))
                self.assertIn("readout", mapping["parameters"])
                explicit = deepcopy(mapping)
                rule = explicit["parameters"].pop("readout")
                explicit["parameters"].update({name: rule for name in names})
                self.assertEqual(fitting.parse_fit_config(explicit, model), fit)
                explicit["parameters"][names[0]] = {"fixed": .3}
                mixed = fitting.parse_fit_config(explicit, model)
                original = dict(zip((p.name for p in fit.free_parameters), values))
                params = fitting.decode_parameters(np.array([
                    original[p.name]
                    for p in mixed.free_parameters]), model, mixed)
                self.assertIsNone(params.beta_value)
                self.assertIsNone(params.beta_uncertainty)
                self.assertEqual(params.readout_parameters.dtype, np.float64)
                self.assertEqual(params.readout_parameters[0], .3)
                np.testing.assert_array_equal(params.readout_parameters[1:], values[-len(names)+1:])

    def test_invalid_shorthand(self):
        model, mapping, _, _ = self.case()
        for rule in ({"fixed": 0.}, {"bounds": [1., -1.]}, {"bounds": [0., np.inf]},
                     {"bounds": [-1., 1.], "initial": 0.}):
            bad = deepcopy(mapping)
            bad["parameters"]["readout"] = rule
            with self.assertRaises(ValueError):
                fitting.parse_fit_config(bad, model)
        mapping["parameters"]["readout_0"] = {"fixed": 0.}
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            fitting.parse_fit_config(mapping, model)
        model, mapping, _, _ = self.case("local")
        mapping["parameters"]["readout"] = {"bounds": [-1., 1.]}
        with self.assertRaisesRegex(ValueError, "inactive"):
            fitting.parse_fit_config(mapping, model)

    def test_local_defaults_and_starts_unchanged(self):
        configuration = _configuration()
        default = fitting.parse_model_config(configuration["model"])
        explicit = fitting.parse_model_config(dict(configuration["model"], readout="local",
                                                  readout_hidden_size=16))
        self.assertEqual(default.readout, "local")
        self.assertEqual(default.readout_hidden_size, 16)
        first = fitting.parse_fit_config(configuration["fit"], default)
        second = fitting.parse_fit_config(configuration["fit"], explicit)
        self.assertEqual(first, second)
        np.testing.assert_array_equal(fitting.generate_lbfgsb_starts(first, 3),
                                      fitting.generate_lbfgsb_starts(second, 3))

    def test_real_gradient_and_cache(self):
        for kind in ("linear", "mlp"):
            with self.subTest(kind=kind):
                model, _, fit, values = self.case(kind)
                fit = replace(fit, gamma_lambda=.02, accuracy_lambda=.1)
                geometry = make_geometry(1.)
                data = prepare_data(prepare_trials(_trials(), geometry), model)
                scorer = generative._prepare_score(data, geometry, model, include_accuracy=True)
                records = []
                prepare = fitting._prepare_score

                def factory(*args, **kwargs):
                    record = prepare(*args, **kwargs)

                    def counted(params):
                        records.append(params)
                        return record(params)
                    return counted

                with patch.object(fitting, "_prepare_score", side_effect=factory):
                    local = fitting._prepare_local_objective(data, geometry, model, fit, scorer)
                loss, gradient = local(values)
                objective = lambda x: fitting.exploration_objective(
                    x, data, geometry, model, fit, scorer=scorer)
                self.assertAlmostEqual(loss, objective(values), places=11)
                names = [p.name for p in fit.free_parameters]
                count = parameter_count(kind, 2)
                checks = list(range(len(values) - count)) + list(range(len(values) - count, len(values), 17))
                checks.append(len(values) - 1)
                for index in checks:
                    plus, minus = values.copy(), values.copy()
                    plus[index] += 1e-5
                    minus[index] -= 1e-5
                    self.assertAlmostEqual(gradient[index], (objective(plus) - objective(minus)) / 2e-5,
                                           delta=5e-5, msg=names[index])
                changed = values.copy()
                changed[-count:] += .02
                local(changed)
                self.assertEqual(len(records), 1)
                for calls, name in enumerate(("q_near", "a_far", "gamma", "retention"), start=2):
                    changed[names.index(name)] += .01
                    local(changed)
                    self.assertEqual(len(records), calls)

    def profile_starts(self, model, fit, values):
        geometry = make_geometry(1.)
        data = prepare_data(prepare_trials(_trials(), geometry), model)
        scorer = generative._prepare_score(data, geometry, model)
        starts, gradients = [], []
        minimize = fitting.minimize

        def capture(fun, x0, **kwargs):
            starts.append(x0.copy())
            gradients.append(fun(x0)[1].copy())
            return minimize(fun, x0, **kwargs)

        with patch.object(fitting, "minimize", side_effect=capture):
            objective, indices, best = fitting._prepare_profile_objective(
                data, geometry, model, fit, scorer)
            first = objective(values[indices])
            second = objective(values[indices] + .001)
        self.assertTrue(np.isfinite(first) and np.isfinite(second))
        self.assertIsNotNone(best["values"])
        np.testing.assert_array_equal(starts[0], starts[1])
        return starts[0], gradients[0]

    def test_profile_mlp_seeded_initialization_and_weight_gradients(self):
        model, _, fit, values = self.case("mlp")
        first, gradient = self.profile_starts(model, fit, values)
        repeated, _ = self.profile_starts(model, fit, values)
        other, _ = self.profile_starts(model, replace(fit, seed=fit.seed + 1), values)
        np.testing.assert_array_equal(first, repeated)
        count = parameter_count("mlp", 2)
        weights, derivatives = first[-count:], gradient[-count:]
        for block in (slice(0, 56), slice(58, 86)):
            self.assertTrue(np.all(weights[block] != 0.))
            self.assertGreater(np.linalg.norm(derivatives[block]), 1e-8)
            self.assertFalse(np.array_equal(weights[block], other[-count:][block]))
        self.assertLessEqual(np.max(np.abs(weights[:58])), 1 / np.sqrt(28))
        self.assertLessEqual(np.max(np.abs(weights[58:])), 1 / np.sqrt(2))
        np.testing.assert_array_equal(first[:-count], 0.)

        # Fixed entries and free-parameter ordering must not change the random draws.
        fixed = {"readout_0": .12}
        narrowed = replace(fit, fixed_parameters=fixed, free_parameters=tuple(
            replace(p, lower=.01, upper=.02) if p.name == "readout_1" else p
            for p in reversed(fit.free_parameters) if p.name not in fixed))
        by_name = dict(zip((p.name for p in fit.free_parameters), values))
        candidate = np.array([np.clip(by_name[p.name], p.lower, p.upper)
                              for p in narrowed.free_parameters])
        altered, _ = self.profile_starts(model, narrowed, candidate)
        policy_names = [p.name for p in narrowed.free_parameters
                        if p.name not in generative._observation_parameter_names]
        self.assertEqual(altered[policy_names.index("readout_1")], np.clip(weights[1], .01, .02))
        self.assertEqual(altered[policy_names.index("readout_2")], weights[2])

    def test_profile_local_and_linear_still_start_at_clipped_zero(self):
        for kind in ("local", "linear"):
            model, _, fit, values = self.case(kind)
            first, _ = self.profile_starts(model, fit, values)
            expected = [np.clip(0., p.lower, p.upper) for p in fit.free_parameters
                        if p.name not in generative._observation_parameter_names]
            np.testing.assert_array_equal(first, expected)

    def test_small_profile_de_and_lbfgsb_fits(self):
        model, _, fit, values = self.case("mlp")
        geometry = make_geometry(1.)
        data = prepare_data(prepare_trials(_trials(), geometry), model)
        # An explicit five-member population keeps the DE smoke budget tiny.
        for optimizer in ("profile_de_lbfgsb", "de_lbfgsb", "lbfgsb"):
            with self.subTest(optimizer=optimizer):
                columns = ([i for i, p in enumerate(fit.free_parameters)
                            if p.name in generative._observation_parameter_names]
                           if optimizer == "profile_de_lbfgsb" else list(range(len(values))))
                population = np.tile(values[columns], (5, 1))
                population += np.arange(5)[:, None] * .001
                trial_fit = replace(fit, optimizer=optimizer, optimizer_options={
                    "population_init": population, "de_maxiter": 0, "lbfgsb_maxiter": 2})
                result = fitting.fit_exploration(
                    data, geometry, model, trial_fit,
                    **({"initial_values": values} if optimizer == "lbfgsb" else {}))
                self.assertTrue(np.isfinite(result.objective_value))
                self.assertIsNotNone(result.params.readout_parameters)
                if optimizer != "profile_de_lbfgsb":
                    baseline = fitting.exploration_objective(values, data, geometry, model, trial_fit)
                    self.assertLessEqual(result.objective_value, baseline + 1e-10)

    def test_mixed_gradient_mapping_with_information_and_path_gain(self):
        for kind in ("linear", "mlp"):
            for information, gain in ((True, False), (False, True), (True, True)):
                with self.subTest(kind=kind, information=information, gain=gain):
                    model, _, fit, values = self.case(kind)
                    model = replace(model, path_information=information, path_choice_gain=gain)
                    by_name = dict(zip((p.name for p in fit.free_parameters), values))
                    additions = []
                    if information:
                        additions.append(fitting.FreeParameter("beta_path_information", 0., 2.))
                        by_name["beta_path_information"] = .3
                    if gain:
                        additions.append(fitting.FreeParameter("beta_path_gain", -1., 1.))
                        by_name["beta_path_gain"] = .2
                    fit = replace(fit, free_parameters=tuple(reversed(fit.free_parameters + tuple(additions))),
                                  gamma_lambda=.02, accuracy_lambda=.1, accuracy_tau=.2)
                    # Holes in both legacy and readout layouts exercise name-based selection.
                    fixed = {name: by_name[name] for name in ("beta_side", "readout_0", "readout_57")}
                    fit = replace(fit, fixed_parameters=fixed, free_parameters=tuple(
                        p for p in fit.free_parameters if p.name not in fixed))
                    values = np.array([by_name[p.name] for p in fit.free_parameters])
                    geometry = make_geometry(1.)
                    data = prepare_data(prepare_trials(_trials(), geometry), model)
                    scorer = generative._prepare_score(data, geometry, model, include_accuracy=True,
                                                       accuracy_tau=fit.accuracy_tau)
                    local = fitting._prepare_local_objective(data, geometry, model, fit, scorer)
                    loss, gradient = local(values)
                    objective = lambda x: fitting.exploration_objective(
                        x, data, geometry, model, fit, scorer=scorer)
                    self.assertAlmostEqual(loss, objective(values), places=10)
                    for index, parameter in enumerate(fit.free_parameters):
                        if parameter.name.startswith("readout_") and parameter.name not in (
                                "readout_1", "readout_55", "readout_56", "readout_58", "readout_85",
                                "readout_86", "readout_99", "readout_391", "readout_392", "readout_405"):
                            continue
                        plus, minus = values.copy(), values.copy()
                        plus[index] += 1e-5
                        minus[index] -= 1e-5
                        numerical = (objective(plus) - objective(minus)) / 2e-5
                        self.assertAlmostEqual(gradient[index], numerical, delta=5e-5,
                                               msg=parameter.name)


if __name__ == "__main__":
    unittest.main()
