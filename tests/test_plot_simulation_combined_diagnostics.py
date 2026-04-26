from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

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

    def test_discover_simulation_joblib_paths_uses_metadata_based_files(self) -> None:
        spec = normalize_model_spec(
            {"update_mode": "init_sigma", "normalization": "global_scaling", "enabled_biases": ("side", "switch", "class")}
        )
        path = plot_script.SIMULATION_DIR / model_spec_suffix(spec) / "Yaya_mask_sim_clean.joblib"

        resolved = plot_script.discover_simulation_joblib_paths(["Yaya_mask"], plot_script.SIMULATION_DIR)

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
        spec = normalize_model_spec(
            {"update_mode": "init_sigma", "normalization": "stepwise_zscore", "enabled_biases": ("side", "switch", "class")}
        )
        data_path = plot_script.SIMULATION_DIR / model_spec_suffix(spec) / "Yaya_mask_sim_clean.joblib"

        belief_path, exploration_path, choice_path = plot_script._fit_paths(
            data_path,
            "de_lbfgsb",
            plot_script.SIMULATION_DIR,
        )

        self.assertTrue(str(belief_path).startswith(str(plot_script.SIMULATION_FIT_DIR)))
        self.assertTrue(str(exploration_path).startswith(str(plot_script.SIMULATION_FIT_DIR)))
        self.assertTrue(str(choice_path).startswith(str(plot_script.SIMULATION_FIT_DIR)))
        self.assertTrue(belief_path.exists())
        self.assertTrue(exploration_path.exists())
        self.assertTrue(choice_path.exists())


if __name__ == "__main__":
    unittest.main()
