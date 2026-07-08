from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib

from uncertainty.model.descriptive.params import normalize_model_spec
from uncertainty.outputs import fit_result_path, simulation_data_path, simulation_metadata_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.simulation import plot_diagnostics as plot_script  # noqa: E402


class PlotSimulationCombinedDiagnosticsTests(unittest.TestCase):
    def test_parser_accepts_simulation_and_fit_grids(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(
            [
                "--datasets",
                "Yaya_mask,Xixi",
            ]
        )

        self.assertEqual(plot_script.parse_datasets(args.datasets), ["Yaya_mask", "Xixi"])
        self.assertEqual(args.simulation_update_modes, "single,init_sigma,separate")
        self.assertEqual(args.simulation_normalizations, "raw,global_scaling,stepwise_zscore")
        self.assertEqual(args.sigma_prior_mode, "learn")

    def test_discover_simulation_joblib_paths_uses_metadata_based_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spec = normalize_model_spec(
                {
                    "update_mode": "init_sigma",
                    "normalization": "global_scaling",
                    "enabled_biases": ("side", "switch", "class"),
                }
            )
            path = simulation_data_path(root, "Yaya_mask", spec)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

            resolved = plot_script.discover_simulation_joblib_paths(["Yaya_mask"], root)

            self.assertIn(path, resolved)

    def test_base_dataset_token_uses_filename_when_dataset_is_path(self) -> None:
        spec = normalize_model_spec(
            {"update_mode": "init_sigma", "normalization": "stepwise_zscore", "enabled_biases": ("side", "switch", "class")}
        )
        data_path = simulation_data_path(plot_script.SIMULATION_DIR, "Yaya_mask", spec)
        self.assertEqual(plot_script._base_dataset_token(data_path), "Yaya_mask")

    def test_fit_paths_read_from_simulation_fit_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spec = normalize_model_spec(
                {
                    "update_mode": "init_sigma",
                    "normalization": "stepwise_zscore",
                    "enabled_biases": ("side", "switch", "class"),
                }
            )
            data_path = simulation_data_path(root / "simulation", "Yaya_mask", spec)
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.touch()
            joblib.dump({"model_spec": spec}, simulation_metadata_path(root / "simulation", "Yaya_mask", spec), compress=3)
            fit_dir = root / "simulation_fit"
            fit_dir.mkdir(parents=True, exist_ok=True)
            expected_belief_path = fit_result_path(fit_dir, data_path, "de_lbfgsb", spec, "exploration_belief")
            expected_exploration_path = fit_result_path(fit_dir, data_path, "de_lbfgsb", spec, "exploration_params")
            expected_choice_path = fit_result_path(fit_dir, data_path, "de_lbfgsb", spec, "choice_params")
            expected_belief_path.touch()
            expected_exploration_path.touch()
            expected_choice_path.touch()

            belief_path, exploration_path, choice_path = plot_script._fit_paths(
                data_path,
                "de_lbfgsb",
                root / "simulation_fit",
            )

            self.assertEqual(belief_path, expected_belief_path)
            self.assertEqual(exploration_path, expected_exploration_path)
            self.assertEqual(choice_path, expected_choice_path)

    def test_expand_tasks_can_plot_fixed_fit_sigma_for_same_simulation_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            spec = normalize_model_spec(
                {"update_mode": "single", "normalization": "raw", "enabled_biases": ("side",)}
            )
            data_path = simulation_data_path(simulation_dir, "Yaya_mask", spec)
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.touch()
            joblib.dump({"model_spec": spec}, simulation_metadata_path(simulation_dir, "Yaya_mask", spec), compress=3)

            tasks = plot_script.expand_tasks(
                datasets=["Yaya_mask"],
                optimizer="de_lbfgsb",
                simulation_data_dir=simulation_dir,
                fit_output_dir=root / "simulation_fit",
                fixation_node=3,
                title="Simulation Combined Diagnostics",
                trim_largest=9,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                sigma_prior_modes=["fixed"],
                sigma_prior_value=4.0,
                figs_dir=root / "figs",
            )

            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].sigma_prior_mode, "fixed")
            self.assertIn("spf-4.0", str(tasks[0].output_path))
            self.assertIn("__fit-spf-4.0-upd-single_norm-raw_bias-side__", tasks[0].output_path.name)

    def test_true_behavioral_params_are_read_from_simulation_metadata(self) -> None:
        metadata = {
            "explore_params": {
                "beta_u": 1.0,
                "beta_v": 2.0,
                "beta_d": 3.0,
                "beta_side": 0.5,
                "beta_switch": -0.5,
            },
            "choice_params": {
                "beta_choice_v": 4.0,
                "beta_choice_u": 5.0,
            },
        }

        params = plot_script._true_behavioral_params_from_metadata(metadata)

        self.assertIsNotNone(params)
        self.assertEqual(dict(params["exploration"])["beta_v"], 2.0)
        self.assertEqual(dict(params["choice"])["beta_choice_u"], 5.0)


if __name__ == "__main__":
    unittest.main()
