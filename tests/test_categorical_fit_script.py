from __future__ import annotations

import contextlib
import copy
import io
import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

from scripts.descriptive.categorical import fit_multiseed as script
from uncertainty.categorical import decode_parameters, parse_model_config
from uncertainty.categorical.fitting import FitResult
from uncertainty.categorical.generative import CategoricalScore
from uncertainty.task import make_geometry
from test_categorical_model import _configuration


def mock_fit(data, geometry, model, fit, *, initial_values=None):
    """Return a valid result without running an optimizer or model replay."""
    values = np.asarray([(p.lower + p.upper) / 2 for p in fit.free_parameters])
    params = decode_parameters(values, model, fit)
    return FitResult(
        params=params,
        score=CategoricalScore(12.0, int(data.lengths.sum()), 3.0 if fit.accuracy_lambda > 0 else None),
        free_parameter_names=tuple(p.name for p in fit.free_parameters),
        free_parameter_values=values,
        fixed_parameters=dict(fit.fixed_parameters),
        success=True,
        message="mock optimizer",
        evaluations=1,
        seed=fit.seed,
        regularization_penalty=int(data.lengths.sum()) * fit.gamma_lambda * params.gamma,
        accuracy_penalty=fit.accuracy_lambda * 3.0,
        initial_parameter_values=None if initial_values is None else initial_values.copy(),
    )


class CategoricalFitScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.output = self.directory / "fits"
        self.configuration = _configuration()
        self.configuration["model"].update(switch_mode="exponential", switch_center=2.66,
                                           switch_tau=1.762726437)
        self.config_path = self.directory / "config.yaml"
        with self.config_path.open("w") as stream:
            yaml.safe_dump(self.configuration, stream)
        self.names = ["Example", "Example_mask-15"]
        self.frame = pd.DataFrame(
            {
                "trial_uid": [20, 8, 31, 4, 19, 92],
                "node_values": [(1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2)] * 6,
                "fixation_seq": [(), (1,), (1, 3), (2,), (7, 7, 7), (14,)],
                "chosen_path": [(1, 3, 7), (), (1, 3, 7), (1, 3, 7), (1, 3, 7), (1, 3, 7)],
                "optimal_path": [(1, 3, 7)] * 6,
                "choice_valid": [True, False, True, True, True, True],
            }
        )
        for name in self.names:
            joblib.dump(self.frame, self.directory / f"{name}.joblib")
        self.base_args = [
            "--datasets",
            *self.names,
            "--data-dir",
            str(self.directory),
            "--output-dir",
            str(self.output),
            "--config",
            str(self.config_path),
            "--max-workers",
            "1",
        ]

    def run_script(self, *extra: str) -> str:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(script.main([*self.base_args, *extra]), 0)
        return output.getvalue()

    def result_path(self, name: str, seed: int = 1234) -> Path:
        return self.output / name / f"{name}_seed-{seed}.joblib"

    def test_main_defaults_select_canonical_experiment(self) -> None:
        self.assertEqual(
            self.configuration["fit"]["regularization"],
            {"gamma_lambda": 0.01, "accuracy_lambda": 0.0, "accuracy_tau": 0.02},
        )
        self.assertEqual(self.configuration["fit"]["parameters"]["gamma"], {"bounds": [0.05, 100.0]})
        self.assertEqual(
            script.DEFAULT_OUTPUT,
            script.PROJECT_ROOT / "exploration/categorical_entropy/data",
        )
        self.assertFalse(self.configuration["model"]["path_information"])

    def test_time_tables_per_dataset_seeds_and_resume(self):
        self.configuration["model"]["class_mode"] = "time_table"
        rules = self.configuration["fit"]["parameters"]
        for index in (1, 2, 3):
            rules.pop(f"beta_class{index}")
        rules["beta_class_time"] = {"bounds": [-10., 10.]}
        self.config_path.write_text(yaml.safe_dump(self.configuration))
        other = self.frame.copy()
        other["fixation_seq"] = [(2,), (1,), (3, 7), (7,), (3, 7, 8), (2,)]
        joblib.dump(other, self.directory / f"{self.names[1]}.joblib")
        with patch.object(script, "class_time_counts", wraps=script.class_time_counts) as count, \
                patch.object(script, "fit_exploration", side_effect=mock_fit) as optimize:
            self.run_script("--n-seeds", "2", "--dry-run")
            self.assertEqual(count.call_count, 2)
            optimize.assert_not_called()
            self.assertFalse(self.output.exists())
            count.reset_mock()
            self.run_script("--n-seeds", "2")
            self.assertEqual(count.call_count, 2)
            self.assertEqual(optimize.call_count, 4)
        tables = []
        for name in self.names:
            first = joblib.load(self.result_path(name))
            second = joblib.load(self.result_path(name, 1235))
            self.assertEqual(first["config"]["model"], second["config"]["model"])
            self.assertEqual(first["class_time_counts"], second["class_time_counts"])
            self.assertNotIn("class_time_counts", first["config"])
            tables.append(first["config"]["model"]["class_probabilities"])
        np.testing.assert_array_equal(joblib.load(self.result_path(self.names[0]))["class_time_counts"],
                                      [[2, 0, 2], [0, 1, 1], [0, 0, 1]])
        self.assertNotEqual(tables[0], tables[1])
        with patch.object(script, "fit_exploration") as optimize:
            self.run_script("--n-seeds", "2")
            optimize.assert_not_called()
        first = joblib.load(self.result_path(self.names[0]))
        first["config"]["model"]["class_probabilities"][0] = [0., 0., 1.]
        joblib.dump(first, self.result_path(self.names[0]))
        with self.assertRaisesRegex(ValueError, "Existing result does not match"):
            self.run_script("--n-seeds", "2")

    def test_load_data_filters_choice_without_renumbering(self) -> None:
        model = parse_model_config(self.configuration["model"])
        geometry = make_geometry(1.0)
        data = script.load_data(self.directory / "Example.joblib", geometry, model)
        np.testing.assert_array_equal(data.trial_ids, [20, 31, 4, 19, 92])
        np.testing.assert_array_equal(data.lengths, [0, 2, 1, 3, 1])
        np.testing.assert_array_equal(data.fixations[1], [1, 3, -1])
        small = script.load_data(self.directory / "Example.joblib", geometry, model, trial_limit=3)
        np.testing.assert_array_equal(small.trial_ids, [31, 4, 19])
        np.testing.assert_array_equal(small.lengths, [2, 1, 3])

    def test_datasets_are_required(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            script.main([])
        self.assertEqual(raised.exception.code, 2)

    def test_lbfgsb_starts_are_paired_across_datasets_and_resume(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["optimizer"] = "lbfgsb"
        configuration["model"]["normalize_features"] = True
        self.config_path.write_text(yaml.safe_dump(configuration))
        with patch.object(script, "fit_exploration", side_effect=mock_fit) as optimizer:
            self.run_script("--n-seeds", "4")
            self.assertEqual(optimizer.call_count, 8)
            for index in range(4):
                first = joblib.load(self.result_path(self.names[0], 1234 + index))
                second = joblib.load(self.result_path(self.names[1], 1234 + index))
                self.assertEqual(first["initialization"], {
                    "method": "lhs_v1", "seed": 1234, "count": 4,
                    "start_id": index,
                })
                np.testing.assert_array_equal(first["fit_result"]["initial_parameter_values"],
                                              second["fit_result"]["initial_parameter_values"])
                np.testing.assert_array_equal(first["fit_result"]["initial_parameter_values"],
                                              optimizer.call_args_list[index].kwargs["initial_values"])
            optimizer.reset_mock()
            self.assertIn("pending=0", self.run_script("--n-seeds", "4"))
            optimizer.assert_not_called()
            with self.assertRaisesRegex(ValueError, "LHS start"):
                self.run_script("--n-seeds", "6")

    def test_lbfgsb_two_workers_on_temporary_small_data(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["optimizer"] = "lbfgsb"
        configuration["model"]["normalize_features"] = True
        configuration["fit"]["optimizer_options"] = {"lbfgsb_maxiter": 2}
        self.config_path.write_text(yaml.safe_dump(configuration))
        output = self.run_script("--datasets", self.names[0], "--n-seeds", "2", "--max-workers", "2")
        self.assertIn("pending=2 workers=2", output)
        for seed in (1234, 1235):
            result = joblib.load(self.result_path(self.names[0], seed))["fit_result"]
            self.assertIsNone(result["de_message"])
            self.assertIsInstance(result["lbfgsb_converged"], bool)
            self.assertIsNotNone(result["initial_parameter_values"])
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_normalization_resume_defaults_and_mismatch(self) -> None:
        with patch.object(script, "fit_exploration", side_effect=mock_fit) as optimizer:
            self.run_script("--n-seeds", "1")
            for name in self.names:
                path = self.result_path(name)
                payload = joblib.load(path)
                self.assertIs(payload["config"]["model"].pop("normalize_features"), False)
                joblib.dump(payload, path)
            optimizer.reset_mock()
            self.run_script("--n-seeds", "1")
            optimizer.assert_not_called()
            configuration = copy.deepcopy(self.configuration)
            configuration["model"]["normalize_features"] = True
            self.config_path.write_text(yaml.safe_dump(configuration))
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.run_script("--n-seeds", "1")
            self.run_script("--n-seeds", "1", "--no-skip-existing")
            self.assertIs(joblib.load(self.result_path(self.names[0]))["config"]["model"]["normalize_features"], True)

    def test_dry_run_reports_paired_seeds_without_writes(self) -> None:
        with patch.object(script, "fit_exploration") as fit:
            output = self.run_script("--n-seeds", "2", "--max-workers", "100", "--dry-run")
        fit.assert_not_called()
        self.assertIn("pending=4 workers=4", output)
        for name in self.names:
            for seed in (1234, 1235):
                self.assertIn(str(self.result_path(name, seed)), output)
        self.assertFalse(self.output.exists())

    def test_switch_configuration_is_saved_and_prevents_mixed_resume(self) -> None:
        with patch.object(script, "fit_exploration", side_effect=mock_fit):
            self.run_script("--n-seeds", "1")
            saved = joblib.load(self.result_path(self.names[0]))
            self.assertEqual(saved["config"]["model"]["switch_mode"], "exponential")
            legacy = copy.deepcopy(self.configuration)
            for field in ("switch_mode", "switch_center", "switch_tau"):
                legacy["model"].pop(field)
            self.config_path.write_text(yaml.safe_dump(legacy))
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.run_script("--n-seeds", "1")
            self.run_script("--n-seeds", "1", "--no-skip-existing")
            self.assertIn("pending=0", self.run_script("--n-seeds", "1"))

    def test_save_paired_seeds_and_skip_matching_results(self) -> None:
        with patch.object(script, "fit_exploration", side_effect=mock_fit) as fit:
            self.run_script("--n-seeds", "2")
            self.assertEqual([call.args[3].seed for call in fit.call_args_list], [1234, 1235, 1234, 1235])
            self.assertIn("pending=0", self.run_script("--n-seeds", "2"))
            self.assertEqual(fit.call_count, 4)
        self.assertEqual(len(list(self.output.rglob("*.*"))), 4)
        for name in self.names:
            saved = joblib.load(self.result_path(name))
            self.assertEqual(saved["schema_version"], "categorical-exploration-v4-accuracy")
            np.testing.assert_array_equal(saved["trial_ids"], [20, 31, 4, 19, 92])
            self.assertEqual(saved["dataset"], name)
            expected = copy.deepcopy(self.configuration)
            expected["model"]["separate_first_biases"] = False
            self.assertEqual(saved["config"], expected)
            self.assertEqual(saved["fit_result"]["score"]["prediction_count"], 7)
            self.assertNotIn("belief_trajectory", saved)

    def test_mismatches_are_not_silently_skipped_and_can_be_overwritten(self) -> None:
        with patch.object(script, "fit_exploration", side_effect=mock_fit):
            self.run_script()
            path = self.result_path(self.names[0])
            original = joblib.load(path)
            for key, value in [
                ("fit_seed", 999),
                ("trial_ids", np.asarray([99])),
                ("config", {}),
                ("dataset", "wrong"),
                ("schema_version", "categorical-exploration-v1"),
            ]:
                with self.subTest(key=key):
                    joblib.dump({**original, key: value}, path)
                    with self.assertRaisesRegex(ValueError, "does not match"):
                        self.run_script()
            self.run_script("--no-skip-existing")
            self.assertEqual(joblib.load(path)["fit_seed"], 1234)

    def test_regularized_short_fit_saves_separate_loss_fields_and_resumes(self) -> None:
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["regularization"] = {"gamma_lambda": 0.01, "accuracy_lambda": 0.3}
        configuration["fit"]["optimizer_options"].update(population_size=1, de_maxiter=0, lbfgsb_maxiter=1)
        with self.config_path.open("w") as stream:
            yaml.safe_dump(configuration, stream)
        self.run_script()
        for name in self.names:
            result = joblib.load(self.result_path(name))["fit_result"]
            self.assertAlmostEqual(result["regularization_penalty"], 7 * 0.01 * result["params"]["gamma"])
            self.assertGreater(result["score"]["accuracy_loss"], 0.0)
            self.assertAlmostEqual(result["accuracy_penalty"], 0.3 * result["score"]["accuracy_loss"])
            self.assertAlmostEqual(
                result["objective_value"],
                result["score"]["exploration_nll"]
                + result["regularization_penalty"]
                + result["accuracy_penalty"],
            )
        with patch.object(script, "fit_exploration") as optimizer:
            self.assertIn("pending=0", self.run_script())
            optimizer.assert_not_called()
            configuration["fit"]["regularization"]["gamma_lambda"] = 0.02
            with self.config_path.open("w") as stream:
                yaml.safe_dump(configuration, stream)
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.run_script()

    def test_smoke_visits_every_dataset_and_never_saves(self) -> None:
        with patch.object(script, "fit_exploration", side_effect=mock_fit) as fit:
            self.run_script("--smoke-test", "--n-seeds", "10")
        self.assertEqual(fit.call_count, 2)
        for call in fit.call_args_list:
            np.testing.assert_array_equal(call.args[0].trial_ids, [31, 4, 19])
            self.assertEqual(call.args[3].seed, 1234)
            self.assertEqual(call.args[3].optimizer_options["de_maxiter"], 0)
        self.assertFalse(self.output.exists())

    def test_accuracy_fields_saved_and_changed_weight_rejected_on_resume(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["regularization"]["accuracy_lambda"] = 0.3
        self.config_path.write_text(yaml.safe_dump(configuration))
        with patch.object(script, "fit_exploration", side_effect=mock_fit):
            self.run_script()
        for name in self.names:
            result = joblib.load(self.result_path(name))["fit_result"]
            self.assertEqual(result["score"]["accuracy_loss"], 3.0)
            self.assertAlmostEqual(result["accuracy_penalty"], 0.9)
            self.assertAlmostEqual(result["objective_value"], 12.0 + result["regularization_penalty"] + 0.9)
        configuration["fit"]["regularization"]["accuracy_lambda"] = 0.1
        self.config_path.write_text(yaml.safe_dump(configuration))
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_script()

    def test_legacy_missing_rank_weight_resumes_with_explicit_zero(self):
        with patch.object(script, "fit_exploration", side_effect=mock_fit):
            self.run_script()
        for name in self.names:
            path = self.result_path(name)
            payload = joblib.load(path)
            del payload["config"]["fit"]["regularization"]["accuracy_lambda"]
            del payload["fit_result"]["score"]["accuracy_loss"]
            del payload["fit_result"]["accuracy_penalty"]
            joblib.dump(payload, path)
        with patch.object(script, "fit_exploration") as optimizer:
            self.assertIn("pending=0", self.run_script())
            optimizer.assert_not_called()

    def test_legacy_missing_path_information_resumes_as_disabled(self):
        with patch.object(script, "fit_exploration", side_effect=mock_fit):
            self.run_script()
        for name in self.names:
            path = self.result_path(name)
            payload = joblib.load(path)
            self.assertEqual(payload["parallel_mode"], "outer_seed_trial_batch")
            self.assertIsNone(payload["path_information_backend"])
            payload["parallel_mode"] = "outer_seed_numba_serial_trials"
            del payload["path_information_backend"]
            del payload["config"]["model"]["path_information"]
            payload["fit_result"]["params"].pop("beta_path_information", None)
            joblib.dump(payload, path)
        with patch.object(script, "fit_exploration") as optimizer:
            self.assertIn("pending=0", self.run_script())
            optimizer.assert_not_called()

    def test_outer_pool_is_capped_and_uses_spawn(self) -> None:
        with patch.object(script, "ProcessPoolExecutor") as pool:

            def submit(function, task):
                future = Future()
                future.set_result(task[1])
                return future

            pool.return_value.__enter__.return_value.submit.side_effect = submit
            self.run_script("--max-workers", "150", "--n-seeds", "2")
        self.assertEqual(pool.call_args.kwargs["max_workers"], 4)
        self.assertEqual(pool.call_args.kwargs["mp_context"].get_start_method(), "spawn")
        self.assertEqual(pool.return_value.__enter__.return_value.submit.call_count, 4)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            self.assertEqual(os.environ[name], "1")

    def test_failed_atomic_write_does_not_damage_previous_result(self) -> None:
        with patch.object(script, "fit_exploration", side_effect=mock_fit):
            self.run_script()
            path = self.result_path(self.names[0])
            before = path.read_bytes()
            with patch.object(script.joblib, "dump", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    self.run_script("--no-skip-existing")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_yaml_fixed_parameters_remain_fixed(self) -> None:
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["parameters"]["gamma"] = {"fixed": 1.0}
        with self.config_path.open("w") as stream:
            yaml.safe_dump(configuration, stream)
        with patch.object(script, "fit_exploration", side_effect=mock_fit) as fit:
            self.run_script()
        self.assertEqual(fit.call_args.args[3].fixed_parameters, {"gamma": 1.0})
        saved = joblib.load(self.result_path(self.names[0]))
        self.assertNotIn("gamma", saved["fit_result"]["free_parameter_names"])
        self.assertEqual(saved["fit_result"]["params"]["gamma"], 1.0)

    def test_first_bias_legacy_resume_and_new_configuration(self):
        with patch.object(script, "fit_exploration", side_effect=mock_fit) as optimizer:
            self.run_script()
            for name in self.names:
                path = self.result_path(name)
                payload = joblib.load(path)
                payload["config"]["model"].pop("separate_first_biases")
                for key in list(payload["fit_result"]["params"]):
                    if key.startswith("beta_first_"):
                        del payload["fit_result"]["params"][key]
                joblib.dump(payload, path)
            optimizer.reset_mock()
            self.assertIn("pending=0", self.run_script())
            optimizer.assert_not_called()
            # Keep this legacy-interface check independent of archived experiment YAMLs.
            independent = yaml.safe_load((script.DEFAULT_CONFIG.parent / "categorical_entropy.yaml").read_text())
            independent["model"]["forgetting"] = True
            independent["fit"]["parameters"]["retention"] = {"bounds": [0., 1.]}
            independent["model"]["separate_first_biases"] = True
            biases = independent["model"]["enabled_biases"]
            biases.remove("target_vertical")
            biases.extend(("vertical", "relative_vertical", "relative_horizontal"))
            rules = independent["fit"]["parameters"]
            rules.pop("beta_vertical_left")
            rules.pop("beta_vertical_right")
            for key in ("beta_vertical", "beta_relative_vertical", "beta_relative_horizontal",
                        "beta_first_side", "beta_first_vertical", "beta_first_class1",
                        "beta_first_class2", "beta_first_class3"):
                rules[key] = {"bounds": [-10., 10.]}
            rules["beta_first_distance"] = {"bounds": [0., 20.]}
            new_path = self.directory / "first_biases.yaml"
            new_path.write_text(yaml.safe_dump(independent))
            self.config_path.write_text(new_path.read_text())
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.run_script()
            self.run_script("--no-skip-existing")
            saved = joblib.load(self.result_path(self.names[0]))
            self.assertTrue(saved["config"]["model"]["separate_first_biases"])
            self.assertEqual(len(saved["fit_result"]["free_parameter_names"]), 25)
            self.assertEqual(len(saved["fit_result"]["params"]["beta_first_class"]), 3)
            optimizer.reset_mock()
            self.assertIn("pending=0", self.run_script())
            optimizer.assert_not_called()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            script.main(["--datasets", self.names[0], "--data-dir", str(self.directory),
                         "--config", str(new_path), "--dry-run"])
        self.assertIn("exploration/categorical_entropy/data/Example/", output.getvalue())


if __name__ == "__main__":
    unittest.main()
