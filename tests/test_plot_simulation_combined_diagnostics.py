from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import joblib

from model.utils import model_spec_suffix, normalize_model_spec


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "3.6.plot_simulation_combined_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("plot_simulation_combined_diagnostics", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = plot_script
SPEC.loader.exec_module(plot_script)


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
            path = root / model_spec_suffix(spec) / "Yaya_mask_sim_clean.joblib"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

            resolved = plot_script.discover_simulation_joblib_paths(["Yaya_mask"], root)

            self.assertIn(path, resolved)

    def test_result_prefix_uses_filename_when_dataset_is_path(self) -> None:
        data_path = (
            plot_script.SIMULATION_DIR
            / "upd-init_sigma_norm-stepwise_zscore_bias-side-switch-class"
            / "Yaya_mask_sim_clean.joblib"
        )

        prefix = plot_script._result_prefix(data_path, "de_lbfgsb")

        self.assertEqual(prefix, "Yaya_mask_sim_de_lbfgsb")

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
            data_path = root / "simulation" / model_spec_suffix(spec) / "Yaya_mask_sim_clean.joblib"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.touch()
            joblib.dump({"model_spec": spec}, data_path.with_name("Yaya_mask_sim_metadata.joblib"), compress=3)
            fit_dir = root / "simulation_fit" / model_spec_suffix(spec)
            fit_dir.mkdir(parents=True, exist_ok=True)
            prefix = "Yaya_mask_sim_de_lbfgsb"
            expected_belief_path = fit_dir / f"{prefix}_exploration_belief.joblib"
            expected_exploration_path = fit_dir / f"{prefix}_exploration_params.joblib"
            expected_choice_path = fit_dir / f"{prefix}_choice_params.joblib"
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
            data_path = simulation_dir / model_spec_suffix(spec) / "Yaya_mask_sim_clean.joblib"
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.touch()
            joblib.dump({"model_spec": spec}, data_path.with_name("Yaya_mask_sim_metadata.joblib"), compress=3)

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
