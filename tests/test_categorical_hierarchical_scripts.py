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


def mock_fit(data, geometry, model, fit):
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

    def test_plot_script_writes_five_readable_figures(self):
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
