from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from model.utils import DEFAULT_MODEL_SPEC, model_spec_suffix


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "3.5.plot_combined_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("plot_combined_diagnostics", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = plot_script
SPEC.loader.exec_module(plot_script)


class PlotCombinedDiagnosticsTests(unittest.TestCase):
    def test_figure_dir_uses_model_spec_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            figs_dir = Path(tmpdir)
            resolved = plot_script._figure_dir(
                figs_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
            )

            self.assertEqual(resolved, figs_dir / model_spec_suffix(DEFAULT_MODEL_SPEC))

    def test_parser_accepts_grid_style_inputs(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(
            [
                "--file-prefix",
                "Yaya_mask,Xixi",
                "--update-mode",
                "single,separate",
                "--normalization",
                "raw,stepwise_zscore",
                "--biases",
                "side,switch,class;side;none",
            ]
        )

        self.assertEqual(args.file_prefixes, "Yaya_mask,Xixi")
        self.assertEqual(args.update_modes, "single,separate")
        self.assertEqual(args.normalizations, "raw,stepwise_zscore")
        self.assertEqual(plot_script._parse_bias_specs(args.biases), ["side,switch,class", "side", "none"])
        self.assertEqual(args.sigma_prior_mode, "learn")

    def test_plot_combined_diagnostics_creates_output_file(self) -> None:
        time_index = np.arange(3, dtype=np.int64)
        diagnostics = {
            "exploration_metrics": {
                "step_index": np.array([1, 2, 3], dtype=np.int64),
                "accuracy": np.array([0.4, 0.35, 0.3], dtype=np.float64),
                "total_counts": np.array([10, 8, 6], dtype=np.int64),
                "overall_accuracy": 0.35,
                "random_accuracy": 1.0 / 14.0,
            },
            "choice_metrics": {
                "overall_accuracy": 0.7,
                "random_accuracy": 1.0 / 8.0,
            },
            "behavioral_params": {
                "exploration": [
                    ("beta_u", 1.0),
                    ("beta_v", 0.5),
                    ("beta_side", 0.2),
                    ("beta_switch", -0.3),
                    ("beta_d", 0.1),
                ],
                "choice": [("beta_choice_u", 2.0), ("beta_choice_v", 1.5)],
            },
            "obs_profiles": [
                {
                    "fixation_node": 3,
                    "stage": "explore",
                    "sigma_min": 0.1,
                    "alpha_obs": 1.0,
                    "distances": np.linspace(0.0, 2.0, 14, dtype=np.float64),
                }
            ],
            "belief_metrics": {
                "time_index": time_index,
                "mean_mu_diff": np.tile(np.linspace(-2.0, 0.0, 3, dtype=np.float64)[:, None], (1, 14)),
                "sem_mu_diff": np.full((3, 14), 0.1, dtype=np.float64),
                "mean_sigma": np.tile(np.linspace(3.0, 1.0, 3, dtype=np.float64)[:, None], (1, 14)),
                "sem_sigma": np.full((3, 14), 0.1, dtype=np.float64),
                "counts_by_time": np.array([10, 8, 6], dtype=np.int64),
                "n_trials": 10,
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "combined.png"
            saved_path = plot_script.plot_combined_diagnostics(diagnostics, output_path, "Demo")

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
