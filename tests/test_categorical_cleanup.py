"""Retired model options are rejected; inactive fields in saved fits remain readable."""

import copy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np

from test_categorical_model import _configuration, _params
from uncertainty.categorical import fitting as fit, generative as gen
from scripts.descriptive.categorical import fit_multiseed as runner, plot_diagnostics as plot


class CleanupTests(unittest.TestCase):
    def test_model_rejects_removed_fields_and_biases(self):
        raw = _configuration()["model"]
        for name, value in (("separate_first_biases", False), ("class_mode", "fixed"),
                            ("class_probabilities", None)):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unknown"):
                fit.parse_model_config({**raw, name: value})
        for bias in ("vertical", "relative_vertical", "relative_horizontal"):
            with self.subTest(bias=bias), self.assertRaisesRegex(ValueError, "invalid"):
                fit.parse_model_config({**raw, "enabled_biases": [*raw["enabled_biases"], bias]})

    def test_removed_parameters_are_not_optimization_options(self):
        raw = _configuration()
        model = fit.parse_model_config(raw["model"])
        retired = ("beta_vertical", "beta_relative_vertical", "beta_relative_horizontal",
                   "beta_class_time", "beta_first_distance", "beta_first_side", "beta_first_vertical",
                   "beta_first_class1", "beta_first_class2", "beta_first_class3")
        for name in retired:
            mapping = copy.deepcopy(raw["fit"])
            mapping["parameters"][name] = {"fixed": 0.}
            with self.subTest(name=name), self.assertRaises(ValueError):
                fit.parse_fit_config(mapping, model)
        self.assertEqual(gen._pack_params(model, _params()).shape, (len(gen._parameter_names),))
        self.assertEqual(gen._pack_biases(model).shape, (9,))

    def test_packed_names_match_parameters_and_bias_gradient_columns(self):
        from dataclasses import replace
        raw = _configuration()["model"]
        model = fit.parse_model_config({**raw, "enabled_biases": [*raw["enabled_biases"], "target_vertical"],
                                        "path_information": True, "forgetting": True})
        params = replace(_params(), beta_path_information=.9, retention=.8,
                         beta_vertical_left=.4, beta_vertical_right=-.6)
        packed = gen._pack_params(model, params)
        expected = asdict(params)
        expected.update({f"beta_class{i}": value for i, value in enumerate(params.beta_class, 1)})
        for name in gen._parameter_names:
            index = getattr(gen._parameter_index, name)
            value = expected[name]
            self.assertEqual(packed[index], 0. if value is None else value)
        bias_names = [gen._parameter_names[index] for index in gen._bias_parameter_indices]
        self.assertEqual(bias_names, [name for name in gen._parameter_names if name.startswith("beta_")
                                     and name not in ("beta_value", "beta_uncertainty", "beta_path_information", "beta_path_gain")])

    def test_score_and_replay_share_preparation_once(self):
        from test_categorical_model import _trials
        from uncertainty.task import make_geometry, prepare_trials
        from unittest.mock import patch
        geometry = make_geometry(1.)
        model = fit.parse_model_config(_configuration()["model"])
        data = gen.prepare_data(prepare_trials(_trials(), geometry), model)
        with patch.object(gen, "_prepare_replay", wraps=gen._prepare_replay) as prepare:
            scorer = gen._prepare_score(data, geometry, model)
            first = scorer(_params())
            scorer(_params())
            self.assertEqual(prepare.call_count, 1)
            replay = gen.run_model(data, geometry, model, _params())
            self.assertEqual(prepare.call_count, 2)
            self.assertEqual(first.exploration_nll, replay.score.exploration_nll)

    def test_retained_optimizers_small_smoke(self):
        from test_categorical_model import _trials, CONFIG_PATH
        from uncertainty.task import make_geometry, prepare_trials
        import yaml
        raw = yaml.safe_load(CONFIG_PATH.read_text())
        model = fit.parse_model_config(raw["model"])
        geometry = make_geometry(1.)
        data = gen.prepare_data(prepare_trials(_trials(), geometry), model)
        raw["fit"]["optimizer_options"] = dict(population_size=1, de_maxiter=0, lbfgsb_maxiter=2)
        for optimizer in ("lbfgsb", "de_lbfgsb", "profile_de_lbfgsb"):
            with self.subTest(optimizer=optimizer):
                raw["fit"]["optimizer"] = optimizer
                config = fit.parse_fit_config(raw["fit"], model)
                result = fit.fit_exploration(data, geometry, model, config)
                self.assertTrue(np.isfinite(result.objective_value))
                self.assertEqual(result.score.prediction_count, int(data.lengths.sum()))
                self.assertEqual(result.free_parameter_names, fit.parameter_names(model))
                self.assertEqual(len(result.free_parameter_names), 17)

    def legacy_payload(self):
        configuration = _configuration()
        configuration["model"].update(separate_first_biases=False, class_mode="fixed", class_probabilities=None)
        params = asdict(_params())
        params.update(beta_vertical=None, beta_relative_vertical=None, beta_relative_horizontal=None,
                      beta_class_time=None, beta_first_distance=None, beta_first_side=None,
                      beta_first_vertical=None, beta_first_class=None)
        return dict(schema_version="categorical-exploration-v4-accuracy", config=configuration,
                    fit_seed=1234, fit_result=dict(params=params, score=dict(exploration_nll=12.)))

    def test_saved_default_fields_are_removed_only_in_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.joblib"
            joblib.dump(self.legacy_payload(), path)
            before = path.read_bytes()
            loaded = plot._load_results(Path(directory))[0]
            model = fit.parse_model_config(loaded["config"]["model"])
            gen.validate_parameters(model, plot._params(loaded))
            self.assertEqual(plot._params(loaded), _params())
            self.assertEqual(path.read_bytes(), before)
            self.assertNotIn("separate_first_biases", loaded["config"]["model"])

    def test_saved_active_retired_models_are_rejected(self):
        for name, value in (("separate_first_biases", True), ("class_mode", "time_table"),
                            ("class_probabilities", [[1., 0., 0.]])):
            payload = self.legacy_payload()
            payload["config"]["model"][name] = value
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "retired"):
                runner.normalize_saved_result(payload)
        payload = self.legacy_payload()
        payload["fit_result"]["params"]["beta_vertical"] = 0.
        with self.assertRaisesRegex(ValueError, "retired"):
            runner.normalize_saved_result(payload)
        payload = self.legacy_payload()
        payload["config"]["model"]["enabled_biases"].append("relative_horizontal")
        with self.assertRaisesRegex(ValueError, "retired"):
            runner.normalize_saved_result(payload)

    def test_resume_accepts_inactive_saved_fields(self):
        from test_categorical_fit_script import CategoricalFitScriptTests, mock_fit
        from unittest.mock import patch
        case = CategoricalFitScriptTests()
        case.setUp()
        try:
            with patch.object(runner, "fit_exploration", side_effect=mock_fit) as optimizer:
                case.run_script()
                for name in case.names:
                    path = case.result_path(name)
                    payload = joblib.load(path)
                    payload["config"]["model"].update(separate_first_biases=False, class_mode="fixed")
                    payload["fit_result"]["params"]["beta_first_class"] = None
                    joblib.dump(payload, path)
                optimizer.reset_mock()
                self.assertIn("pending=0", case.run_script())
                optimizer.assert_not_called()
        finally:
            case.doCleanups()
