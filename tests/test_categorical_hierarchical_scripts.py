from __future__ import annotations

import contextlib
import copy
from dataclasses import asdict
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import yaml

from scripts.descriptive.categorical_hierarchical import fit_multiseed as fit_script
from scripts.descriptive.categorical_hierarchical import plot_diagnostics as plot_script
from uncertainty.categorical_hierarchical import decode_parameters, parse_fit_config, parse_model_config, score_model
from uncertainty.categorical_hierarchical.fitting import FitResult
from uncertainty.task import make_geometry


def mock_fit(data, geometry, model, fit, *, initial_values=None):
    values = np.asarray([(parameter.lower + parameter.upper) / 2 for parameter in fit.free_parameters])
    params = decode_parameters(values, model, fit)
    score = score_model(data, geometry, model, params, include_ranking=fit.rank_lambda > 0)
    ranking = fit.rank_lambda * (score.ranking_loss or 0.0)
    regularization = score.prediction_count * fit.gamma_lambda * params.gamma
    return FitResult(
        params=params,
        score=score,
        free_parameter_names=tuple(parameter.name for parameter in fit.free_parameters),
        free_parameter_values=values,
        fixed_parameters=dict(fit.fixed_parameters),
        regularization_penalty=regularization,
        ranking_penalty=ranking,
        success=True,
        message="mock optimizer",
        selected_stage="mock",
        stages=(),
        evaluations=1,
        belief_replays=1,
        seconds=0.01,
        seed=fit.seed,
        initial_parameter_values=None if initial_values is None else initial_values.copy(),
    )


class HierarchicalScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile the small replay once; all filesystem work remains temporary.
        cls.configuration = yaml.safe_load(fit_script.DEFAULT_CONFIG.read_text())

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        self.output = self.root / "fits"
        self.figures = self.root / "figures"
        self.config_path = self.root / "config.yaml"
        self.config_path.write_text(yaml.safe_dump(self.configuration), encoding="utf-8")
        self.frame = pd.DataFrame({
            "trial_uid": [20, 8, 31, 4],
            "node_values": [tuple(np.resize(np.arange(1, 7), 14))] * 4,
            "fixation_seq": [(), (1,), (1, 3, 7), (2, 6)],
            "chosen_path": [(1, 3, 7), (), (1, 3, 7), (2, 6, 14)],
            "optimal_path": [(1, 3, 7), (1, 3, 7), (1, 3, 7), (2, 6, 14)],
            "choice_valid": [True, False, True, True],
        })
        joblib.dump(self.frame, self.data_dir / "Example.joblib")
        self.base_args = [
            "--datasets", "Example", "--config", str(self.config_path),
            "--data-dir", str(self.data_dir), "--output-dir", str(self.output),
            "--max-workers", "1",
        ]

    def run_fit(self, *extra: str) -> str:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(fit_script.main([*self.base_args, *extra]), 0)
        return stdout.getvalue()

    def result_path(self, seed: int = 1234) -> Path:
        return self.output / "Example" / f"Example_seed-{seed}.joblib"

    def test_normalization_resume_defaults_and_mismatch(self):
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit) as optimizer:
            self.run_fit("--n-seeds", "1")
            payload = joblib.load(self.result_path())
            self.assertIs(payload["config"]["model"].pop("normalize_features"), False)
            joblib.dump(payload, self.result_path())
            optimizer.reset_mock()
            self.run_fit("--n-seeds", "1")
            optimizer.assert_not_called()
            configuration = copy.deepcopy(self.configuration)
            configuration["model"]["normalize_features"] = True
            self.config_path.write_text(yaml.safe_dump(configuration))
            with self.assertRaises(ValueError):
                self.run_fit("--n-seeds", "1")
            self.run_fit("--n-seeds", "1", "--no-skip-existing")
            self.assertIs(joblib.load(self.result_path())["config"]["model"]["normalize_features"], True)

    def test_load_data_filters_choice_and_preserves_trial_order(self):
        geometry = make_geometry(1.0)
        model = parse_model_config(self.configuration["model"])
        data = fit_script.load_data(self.data_dir / "Example.joblib", geometry, model)
        np.testing.assert_array_equal(data.trial_ids, [20, 31, 4])
        np.testing.assert_array_equal(data.lengths, [0, 3, 2])
        np.testing.assert_array_equal(data.fixations[1], [1, 3, 7])

    def test_dry_run_uses_paired_seeds_without_writing(self):
        with patch.object(fit_script, "fit_exploration") as optimizer:
            output = self.run_fit("--n-seeds", "2", "--max-workers", "200", "--dry-run")
        optimizer.assert_not_called()
        self.assertIn("pending=2 workers=2", output)
        self.assertIn(str(self.result_path(1234)), output)
        self.assertIn(str(self.result_path(1235)), output)
        self.assertFalse(self.output.exists())

    def test_lbfgsb_start_metadata_and_resume(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["optimizer"] = "lbfgsb"
        configuration["model"]["normalize_features"] = True
        self.config_path.write_text(yaml.safe_dump(configuration))
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit) as optimizer:
            self.run_fit("--n-seeds", "4")
            self.assertEqual(optimizer.call_count, 4)
            for index, call in enumerate(optimizer.call_args_list):
                payload = joblib.load(self.result_path(1234 + index))
                self.assertEqual(payload["initialization"], {
                    "method": "paired_lhs_v1", "seed": 1234, "count": 4,
                    "start_id": index, "kind": "small" if index % 2 == 0 else "full",
                })
                np.testing.assert_array_equal(payload["fit_result"]["initial_parameter_values"], call.kwargs["initial_values"])
            optimizer.reset_mock()
            self.assertIn("pending=0", self.run_fit("--n-seeds", "4"))
            optimizer.assert_not_called()
            # Changing the design size changes the LHS points, even with the same seed.
            with self.assertRaisesRegex(ValueError, "Existing result does not match"):
                self.run_fit("--n-seeds", "6")
            payload = joblib.load(self.result_path())
            payload["fit_result"]["initial_parameter_values"][0] += .01
            joblib.dump(payload, self.result_path())
            with self.assertRaisesRegex(ValueError, "Existing result does not match"):
                self.run_fit("--n-seeds", "4")

    def test_lbfgsb_initialization_plot_includes_all_starts(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["optimizer"] = "lbfgsb"
        self.config_path.write_text(yaml.safe_dump(configuration))
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit):
            self.run_fit("--n-seeds", "4")
        results = [joblib.load(self.result_path(seed)) for seed in range(1234, 1238)]
        with contextlib.redirect_stdout(io.StringIO()):
            plot_script.plot_initializations(results, results[:2], self.figures, "Temporary toy dataset")
        with Image.open(self.figures / "initialization_diagnostics.png") as image:
            image.load()
            self.assertGreater(image.width, 1000)
            self.assertGreater(image.height, 1000)

    def test_parameter_plot_counts_actual_bounds_not_one_percent(self):
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit):
            self.run_fit()
        result = joblib.load(self.result_path())
        result["config"]["fit"]["parameters"]["beta_path_same_path"]["bounds"] = [-100., 10.]
        result["config"]["fit"]["parameters"]["beta_node_distance"]["bounds"] = [0., 100.]
        result["fit_result"]["params"].update(gamma=.7, beta_path_same_path=-100., beta_node_distance=100.)
        model = parse_model_config(result["config"]["model"])
        with patch.object(plot_script, "_save") as save:
            plot_script.plot_parameters([result], model, self.figures, "Boundary test")
        figure = save.call_args.args[0]
        try:
            names = result["fit_result"]["free_parameter_names"]
            bars = figure.axes[4].patches
            self.assertEqual(bars[names.index("gamma")].get_width(), 0.)
            self.assertEqual(bars[names.index("beta_path_same_path")].get_width(), 1.)
            self.assertEqual(bars[len(names) + names.index("beta_node_distance")].get_width(), 1.)
        finally:
            plot_script.plt.close(figure)

    def test_lbfgsb_dry_run_pairs_across_datasets_and_caps_workers(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["fit"]["optimizer"] = "lbfgsb"
        self.config_path.write_text(yaml.safe_dump(configuration))
        joblib.dump(self.frame, self.data_dir / "Second.joblib")
        with patch.object(fit_script, "generate_lbfgsb_starts", wraps=fit_script.generate_lbfgsb_starts) as generate:
            output = self.run_fit("--datasets", "Example", "Second", "--n-seeds", "4", "--max-workers", "220", "--dry-run")
        generate.assert_called_once()
        self.assertIn("pending=8 workers=8", output)
        self.assertEqual(output.count("kind=small"), 4)
        self.assertEqual(output.count("kind=full"), 4)
        self.assertFalse(self.output.exists())

    def test_lbfgsb_two_workers_on_temporary_small_data(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["model"]["normalize_features"] = True
        configuration["fit"]["optimizer"] = "lbfgsb"
        configuration["fit"]["optimizer_options"] = {"lbfgsb_maxiter": 2}
        self.config_path.write_text(yaml.safe_dump(configuration))
        output = self.run_fit("--n-seeds", "2", "--max-workers", "2")
        self.assertIn("pending=2 workers=2", output)
        for seed in (1234, 1235):
            payload = joblib.load(self.result_path(seed))
            stages = payload["fit_result"]["stages"]
            self.assertEqual([stage["name"] for stage in stages], ["initial", "lbfgsb"])
            model = parse_model_config(configuration["model"])
            geometry = make_geometry(configuration["task"]["scale"])
            data = fit_script.load_data(self.data_dir / "Example.joblib", geometry, model)
            fit_script.validate_result(payload, "Example", configuration, data, seed)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

    def test_results_are_atomic_validated_and_reused(self):
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit) as optimizer:
            self.run_fit("--n-seeds", "2")
            self.assertEqual(optimizer.call_count, 2)
            self.assertIn("pending=0", self.run_fit("--n-seeds", "2"))
            self.assertEqual(optimizer.call_count, 2)
        payload = joblib.load(self.result_path())
        self.assertEqual(payload["schema_version"], fit_script.SCHEMA_VERSION)
        self.assertEqual(payload["parallel_mode"], "outer_seed_numba_serial_trials")
        np.testing.assert_array_equal(payload["trial_ids"], [20, 31, 4])
        self.assertEqual(payload["fit_result"]["score"]["prediction_count"], 5)
        self.assertNotIn("belief_trajectory", payload)
        self.assertEqual(list(self.output.rglob("*.tmp")), [])

        changed = copy.deepcopy(payload)
        changed["fit_seed"] = 999
        joblib.dump(changed, self.result_path())
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.run_fit()

    def test_smoke_fits_three_nonempty_trials_without_saving(self):
        extra = pd.DataFrame({
            "trial_uid": [50, 51],
            "node_values": [tuple(np.resize(np.arange(1, 7), 14))] * 2,
            "fixation_seq": [(5,), (6,)],
            "chosen_path": [(1, 3, 7), (2, 6, 14)],
            "optimal_path": [(1, 3, 7), (2, 6, 14)],
            "choice_valid": [True, True],
        })
        joblib.dump(pd.concat([self.frame, extra], ignore_index=True), self.data_dir / "Example.joblib")
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit) as optimizer:
            output = self.run_fit("--smoke-test", "--n-seeds", "20")
        self.assertEqual(optimizer.call_count, 1)
        self.assertEqual(optimizer.call_args.args[0].trial_count, 3)
        self.assertIn("smoke completed; not saved", output)
        self.assertFalse(self.output.exists())

    def test_path_predictions_respect_shared_nodes_and_trial_major_order(self):
        paths = make_geometry(1.0).paths
        fixations = np.array([[1, 7], [4, -1], [-1, -1]])
        lengths = np.array([2, 1, 0])
        probabilities = np.full((3, 2, 8), np.nan)
        probabilities[0, 0] = [.6, .4, 0, 0, 0, 0, 0, 0]
        probabilities[0, 1] = [.4, .6, 0, 0, 0, 0, 0, 0]
        probabilities[1, 0] = [.4, .6, 0, 0, 0, 0, 0, 0]
        chosen = paths[[0, 1, 7]]
        stats = plot_script.path_prediction_metrics(probabilities, fixations, lengths, paths, chosen, 20)
        np.testing.assert_array_equal(stats["counts"], [[2, 0], [1, 1]])
        np.testing.assert_allclose(stats["compatibility"][:, 0], [.5, 0.])
        np.testing.assert_allclose(stats["chance"], [.375, .125])
        self.assertAlmostEqual(stats["overall_compatibility"], 1 / 3)
        self.assertTrue(np.isnan(stats["leaf_accuracy"][0]).all())
        np.testing.assert_allclose(stats["overall_leaf_accuracy"], [0., 1., 1.])
        np.testing.assert_allclose(stats["overall_chosen_agreement"], [2 / 3, 1., 1.])
        other = plot_script.path_prediction_metrics(probabilities, fixations, lengths, paths, paths[[7, 7, 7]], 20)
        np.testing.assert_allclose(other["compatibility"], stats["compatibility"])
        np.testing.assert_allclose(other["leaf_accuracy"], stats["leaf_accuracy"], equal_nan=True)
        np.testing.assert_allclose(other["overall_chosen_agreement"], 0.)

    def test_plot_script_writes_six_readable_figures(self):
        configuration = copy.deepcopy(self.configuration)
        configuration["model"]["normalize_features"] = True
        self.config_path.write_text(yaml.safe_dump(configuration))
        with patch.object(fit_script, "fit_exploration", side_effect=mock_fit):
            self.run_fit()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = plot_script.main([
                "--datasets", "Example", "--results-dir", str(self.output),
                "--data-dir", str(self.data_dir), "--output-dir", str(self.figures),
                "--bootstrap-draws", "20",
            ])
        self.assertEqual(code, 0)
        self.assertIn("selected 1/1", stdout.getvalue())
        expected = {
            "parameter_diagnostics.png", "prediction_diagnostics.png", "belief_diagnostics.png",
            "observation_diagnostics.png", "hierarchical_diagnostics.png",
            "path_prediction_diagnostics.png",
        }
        files = list((self.figures / "Example").glob("*.png"))
        self.assertEqual({path.name for path in files}, expected)
        for path in files:
            with Image.open(path) as image:
                self.assertGreater(image.width, 1500)
                self.assertGreater(image.height, 1000)
                self.assertGreater(np.asarray(image).std(), 1)


if __name__ == "__main__":
    unittest.main()
