from __future__ import annotations

import builtins
import copy
import unittest
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from uncertainty.categorical import fitting
from uncertainty.categorical.generative import prepare_data
from uncertainty.task import make_geometry, prepare_trials
from test_categorical_model import _trials


def ga_configuration():
    path = Path(__file__).resolve().parents[1] / "scripts/descriptive/categorical_entropy_static_raw.yaml"
    configuration = yaml.safe_load(path.read_text())
    configuration["fit"]["optimizer"] = "ga"
    configuration["fit"]["optimizer_options"] = {
        "ga_population_size": 128,
        "ga_max_generations": 200,
        "ga_crossover_probability": 0.9,
        "ga_crossover_eta": 15.0,
        "ga_mutation_probability": 1.0,
        "ga_mutation_probability_per_parameter": None,
        "ga_mutation_eta": 20.0,
    }
    return configuration


class CategoricalGATests(unittest.TestCase):
    def setUp(self):
        self.config = ga_configuration()
        self.config["fit"]["optimizer_options"].update(ga_population_size=8, ga_max_generations=2)
        self.model = fitting.parse_model_config(self.config["model"])
        self.fit = fitting.parse_fit_config(self.config["fit"], self.model)
        self.geometry = make_geometry(1.0)
        self.data = prepare_data(prepare_trials(_trials(), self.geometry), self.model)

    def test_yaml_only_changes_optimizer(self):
        path = Path(__file__).resolve().parents[1] / "scripts/descriptive/categorical_entropy_static_raw.yaml"
        base = yaml.safe_load(path.read_text())
        ga = ga_configuration()
        for configuration in (base, ga):
            del configuration["fit"]["optimizer"]
            del configuration["fit"]["optimizer_options"]
        self.assertEqual(base, ga)

    def test_required_options_and_domains(self):
        for name in self.fit.optimizer_options:
            bad = copy.deepcopy(self.config["fit"])
            del bad["optimizer_options"][name]
            with self.subTest(missing=name), self.assertRaises(ValueError):
                fitting.parse_fit_config(bad, self.model)
        invalid = {
            "de_maxiter": 2, "lbfgsb_maxiter": 1,
            "ga_population_size": 1, "ga_max_generations": 1.5,
            "ga_crossover_probability": -0.01, "ga_mutation_probability": 1.01,
            "ga_mutation_probability_per_parameter": -0.1,
            "ga_crossover_eta": 0, "ga_mutation_eta": np.inf,
        }
        for name, value in invalid.items():
            bad = copy.deepcopy(self.config["fit"])
            bad["optimizer_options"][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                fitting.parse_fit_config(bad, self.model)
        for probability in (0.0, 1.0, None):
            good = copy.deepcopy(self.config["fit"])
            good["optimizer_options"]["ga_mutation_probability_per_parameter"] = probability
            fitting.parse_fit_config(good, self.model)

    def test_uniform_initial_population_seeds_and_unit_mapping(self):
        bounds = [(-20.0, 10.0), (0.1, 0.9)]
        fit = replace(self.fit, optimizer_options={**self.fit.optimizer_options, "ga_max_generations": 1})

        def population(seed):
            seen = []
            result = fitting._run_ga(lambda x: seen.append(x.copy()) or float(x @ x),
                                     bounds, replace(fit, seed=seed))
            self.assertEqual(result[2:], (8, 1))
            return np.asarray(seen)

        first = population(1234)
        np.testing.assert_array_equal(first, population(1234))
        self.assertFalse(np.array_equal(first, population(1235)))
        # pymoo's FloatRandomSampling uses this seed's uniform draws, not LHS.
        unit = np.random.default_rng(1234).random((8, 2))
        np.testing.assert_array_equal(first, np.array([-20, 0.1]) + unit * np.array([30, 0.8]))

    def test_elitism_counts_and_finite_failure(self):
        best = []
        for generations in (1, 2, 4):
            fit = replace(self.fit, optimizer_options={**self.fit.optimizer_options,
                                                       "ga_max_generations": generations})
            values, value, evaluations, count = fitting._run_ga(lambda x: float(x @ x), [(-5, 5)] * 3, fit)
            self.assertTrue(np.all(np.abs(values) <= 5))
            self.assertEqual(evaluations, generations * 8)
            self.assertEqual(count, generations)
            best.append(value)
        self.assertTrue(np.all(np.diff(best) <= 0))
        with self.assertRaisesRegex(RuntimeError, "finite"):
            fitting._run_ga(lambda x: np.inf, [(-1, 1)], self.fit)
        sterile = replace(self.fit, optimizer_options={**self.fit.optimizer_options,
                          "ga_crossover_probability": 0.0, "ga_mutation_probability": 0.0})
        with self.assertRaisesRegex(RuntimeError, "generation budget"):
            fitting._run_ga(lambda x: float(x @ x), [(-1, 1)], sterile)

    def test_pure_ga_fit_fixed_parameter_and_status(self):
        config = copy.deepcopy(self.config["fit"])
        config["parameters"]["gamma"] = {"fixed": 1.0}
        fit = fitting.parse_fit_config(config, self.model)
        with patch.object(fitting, "differential_evolution", side_effect=AssertionError("DE called")), \
                patch.object(fitting, "minimize", side_effect=AssertionError("local called")), \
                patch.object(fitting, "_prepare_local_objective", side_effect=AssertionError("gradient called")):
            result = fitting.fit_exploration(self.data, self.geometry, self.model, fit)
            repeat = fitting.fit_exploration(self.data, self.geometry, self.model, fit)
        np.testing.assert_array_equal(result.free_parameter_values, repeat.free_parameter_values)
        self.assertEqual(result.params.gamma, 1.0)
        self.assertNotIn("gamma", result.free_parameter_names)
        self.assertEqual(result.free_parameter_names, tuple(p.name for p in fit.free_parameters))
        self.assertEqual((result.selected_stage, result.ga_generations, result.evaluations), ("ga", 2, 16))
        self.assertTrue(result.success)
        self.assertFalse(result.converged)
        self.assertIn("generation budget", result.message)
        for field in ("de_converged", "de_message", "lbfgsb_converged", "lbfgsb_message", "initial_parameter_values"):
            self.assertIsNone(getattr(result, field))
        expected = fitting.exploration_objective(result.free_parameter_values, self.data, self.geometry, self.model, fit)
        self.assertAlmostEqual(result.objective_value, expected, delta=1e-8)
        legacy = asdict(result)
        del legacy["ga_generations"]
        legacy.update(params=result.params, score=result.score)
        self.assertIsNone(fitting.FitResult(**legacy).ga_generations)

    def test_ga_evaluates_existing_full_objective_for_model_switches(self):
        for mi, forgetting, normalized, regularized in product((False, True), repeat=4):
            configuration = copy.deepcopy(self.config)
            configuration["model"].update(path_information=mi, forgetting=forgetting, normalize_features=normalized)
            if mi:
                configuration["fit"]["parameters"]["beta_path_information"] = {"bounds": [0, 100]}
            if forgetting:
                configuration["fit"]["parameters"]["retention"] = {"bounds": [0, 1]}
            if not regularized:
                configuration["fit"]["regularization"].update(gamma_lambda=0, accuracy_lambda=0)
            model = fitting.parse_model_config(configuration["model"])
            fit = fitting.parse_fit_config(configuration["fit"], model)
            def inspect_objective(objective, bounds, passed_fit):
                points = np.random.default_rng(2).uniform(*np.asarray(bounds).T, size=(3, len(bounds)))
                for values in points:
                    expected = fitting.exploration_objective(values, self.data, self.geometry, model, fit)
                    self.assertAlmostEqual(objective(values), expected, delta=1e-8)
                return points[-1], objective(points[-1]), 3, 2
            with self.subTest(mi=mi, forgetting=forgetting, normalized=normalized, regularized=regularized), \
                    patch.object(fitting, "_run_ga", side_effect=inspect_objective):
                fitting.fit_exploration(self.data, self.geometry, model, fit)

    def test_old_optimizers_and_all_fixed_never_import_pymoo(self):
        original_import = builtins.__import__
        def without_pymoo(name, *args, **kwargs):
            if name.startswith("pymoo"):
                raise ImportError("pymoo unavailable")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=without_pymoo):
            with self.assertRaisesRegex(ImportError, "pymoo==0.6.2"):
                fitting.fit_exploration(self.data, self.geometry, self.model, self.fit)
            fixed = {p.name: (p.lower + p.upper) / 2 for p in self.fit.free_parameters}
            result = fitting.fit_exploration(self.data, self.geometry, self.model,
                                            replace(self.fit, free_parameters=(), fixed_parameters=fixed))
            self.assertEqual(result.evaluations, 1)
            self.assertEqual(result.selected_stage, "fixed")
            self.assertIsNone(result.ga_generations)
            for optimizer in ("lbfgsb", "de_lbfgsb", "profile_de_lbfgsb"):
                fit = replace(self.fit, optimizer=optimizer, optimizer_options={
                    "population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 1,
                })
                result = fitting.fit_exploration(self.data, self.geometry, self.model, fit)
                self.assertIsNone(result.ga_generations)

    def test_population_processes_match_serial_ga(self):
        serial_curve, parallel_curve = [], []
        serial = fitting.fit_exploration(
            self.data, self.geometry, self.model, self.fit,
            ga_progress=lambda generation, loss: serial_curve.append((generation, loss)))
        parallel = fitting.fit_exploration(
            self.data, self.geometry, self.model, self.fit, ga_workers=2,
            ga_progress=lambda generation, loss: parallel_curve.append((generation, loss)))
        self.assertEqual(serial_curve, parallel_curve)
        np.testing.assert_array_equal(serial.free_parameter_values, parallel.free_parameter_values)
        self.assertEqual(serial.objective_value, parallel.objective_value)
        self.assertEqual((parallel.ga_generations, parallel.evaluations), (2, 16))


if __name__ == "__main__":
    unittest.main()
