from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.simulation import plot_recovery as plot_script  # noqa: E402
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402
from uncertainty.outputs import fit_result_path, simulation_data_path, simulation_metadata_path  # noqa: E402


class PlotSimulationRecoveryTests(unittest.TestCase):
    def test_parser_does_not_expose_retired_grid_options(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(["--datasets", "Yaya_mask,Xixi"])

        self.assertEqual(plot_script.fit_recovery.parse_datasets(args.datasets), ["Yaya_mask", "Xixi"])
        for old_name in ("simulation_update_modes", "simulation_normalizations", "sigma_prior_mode", "sigma_prior"):
            self.assertFalse(hasattr(args, old_name), old_name)

    def test_discover_simulation_joblib_paths_uses_current_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spec = normalize_model_spec({"enabled_biases": ("distance", "class")})
            path = simulation_data_path(root, "Yaya_mask", spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

            resolved = plot_script.discover_simulation_joblib_paths(["Yaya_mask"], root)

            self.assertEqual(resolved, [path])

    def test_fit_result_path_uses_fit_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spec = normalize_model_spec({"enabled_biases": ("distance",)})
            data_path = simulation_data_path(root / "simulation", "Yaya_mask", spec)
            expected = fit_result_path(root / "fit", data_path, "de_lbfgsb", spec, 0)

            actual = plot_script._fit_result_path(data_path, root / "fit", "de_lbfgsb", spec, 0)

            self.assertEqual(actual, expected)

    def test_expand_tasks_reads_metadata_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spec = normalize_model_spec({"enabled_biases": ("distance", "tree"), "forgetting": True})
            data_path = simulation_data_path(root / "simulation", "Xixi", spec)
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.touch()
            joblib.dump(
                {"dataset": "Xixi", "model_spec": spec, "explore_params": {"beta_v": 1.0}},
                simulation_metadata_path(root / "simulation", "Xixi", spec),
                compress=3,
            )

            tasks = plot_script.expand_tasks(
                datasets=["Xixi"],
                simulation_data_dir=root / "simulation",
                fit_output_dir=root / "fit",
                figs_dir=root / "figs",
                optimizer="de_lbfgsb",
                fit_seed=0,
            )

            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].fit_model_spec, spec)
            self.assertEqual(tasks[0].simulation_path, data_path)
            self.assertEqual(tasks[0].output_path.parent, root / "figs")

    def test_plot_parameter_recovery_writes_png(self) -> None:
        inputs = {
            "metadata": {
                "explore_params": {
                    "beta_v": 1.0,
                    "beta_u": 2.0,
                    "beta_d": 0.5,
                    "mu_prior": 3.5,
                    "sigma_prior": 5.0,
                }
            },
            "fit_params": {
                "params": {"beta_v": 1.2, "beta_u": 1.8, "beta_d": 0.4},
                "ll": -12.0,
            },
            "accuracy": {"overall_accuracy": 0.25},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "recovery.png"
            saved = plot_script.plot_parameter_recovery(inputs, output)

            self.assertEqual(saved, output)
            self.assertTrue(output.exists())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
