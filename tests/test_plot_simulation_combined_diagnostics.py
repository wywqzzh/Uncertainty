from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from model.utils import model_spec_suffix, normalize_model_spec


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "3.6plot_simulation_combined_diagnostics.py"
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
                "--simulation-update-modes",
                "single,separate",
                "--simulation-normalizations",
                "raw,stepwise_zscore",
                "--update-mode",
                "single",
                "--normalization",
                "raw",
                "--biases",
                "side;none",
            ]
        )

        self.assertEqual(plot_script.parse_datasets(args.datasets), ["Yaya_mask", "Xixi"])
        self.assertEqual(args.simulation_update_modes, "single,separate")
        self.assertEqual(args.update_modes, "single")
        self.assertEqual(plot_script.parse_bias_specs(args.biases), ["side", "none"])

    def test_fit_paths_include_simulation_and_fit_spec_subdirectories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sim_spec = normalize_model_spec(
                {"update_mode": "single", "normalization": "raw", "enabled_biases": ("side",)}
            )
            fit_spec = normalize_model_spec(
                {"update_mode": "separate", "normalization": "stepwise_zscore", "enabled_biases": ("side",)}
            )
            result_dir = root / model_spec_suffix(sim_spec) / model_spec_suffix(fit_spec)
            result_dir.mkdir(parents=True)
            prefix = "Yaya_mask_sim_de_lbfgsb"
            belief_path = result_dir / f"{prefix}_exploration_belief.joblib"
            exploration_path = result_dir / f"{prefix}_exploration_params.joblib"
            choice_path = result_dir / f"{prefix}_choice_params.joblib"
            for path in (belief_path, exploration_path, choice_path):
                path.touch()

            resolved = plot_script._fit_paths(
                dataset="Yaya_mask",
                optimizer="de_lbfgsb",
                output_dir=root,
                simulation_update_mode="single",
                simulation_normalization="raw",
                simulation_biases="side",
                update_mode="separate",
                normalization="stepwise_zscore",
                biases="side",
            )

            self.assertEqual(resolved, (belief_path, exploration_path, choice_path))

    def test_simulation_data_path_uses_simulation_spec_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            spec = normalize_model_spec(
                {"update_mode": "single", "normalization": "raw", "enabled_biases": ("side",)}
            )
            path = root / model_spec_suffix(spec) / "Yaya_mask_sim_clean.joblib"
            path.parent.mkdir(parents=True)
            path.touch()

            resolved = plot_script._simulation_data_path(
                "Yaya_mask",
                root,
                "single",
                "raw",
                "side",
            )

            self.assertEqual(resolved, path)


if __name__ == "__main__":
    unittest.main()
