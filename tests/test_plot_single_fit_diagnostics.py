from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uncertainty.model.descriptive.params import normalize_model_spec


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import plot_single_fit_diagnostics as plot_script  # noqa: E402


class PlotCombinedDiagnosticsTests(unittest.TestCase):
    def test_output_path_uses_compact_model_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            figs_dir = Path(tmpdir)
            spec = normalize_model_spec(
                {
                    "enabled_biases": ("distance", "class", "tree"),
                    "forgetting": True,
                    "fixed_gamma_obs": 1.0,
                }
            )
            resolved = plot_script._output_path_for_task(
                figs_dir,
                "demo",
                "lbfgsb",
                spec,
                12,
            )

            self.assertIn("bias-distance-class-tree", resolved.name)
            self.assertIn("gamma-1.0", resolved.name)
            self.assertIn("forget", resolved.name)
            self.assertIn("fit-seed-12", resolved.name)
            self.assertNotIn("obs-", resolved.name)

    def test_parser_accepts_current_inputs_and_rejects_removed_options(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(
            [
                "--file-prefix",
                "Yaya_mask,Xixi",
                "--biases",
                "side,switch,class;side;none",
                "--forgetting",
                "--fixed-gamma-obs",
                "1",
            ]
        )

        self.assertEqual(args.file_prefixes, "Yaya_mask,Xixi")
        self.assertTrue(args.forgetting)
        self.assertEqual(args.fixed_gamma_obs, 1.0)
        self.assertEqual(plot_script._parse_bias_specs(args.biases), ["side,switch,class", "side", "none"])

        for removed_args in (
            ["--update-mode", "single"],
            ["--normalization", "raw"],
            ["--observation-mode", "expected"],
            ["--observation-samples", "1"],
            ["--observation-seed", "0"],
            ["--sigma-prior", "5"],
        ):
            with self.subTest(args=removed_args):
                with self.assertRaises(SystemExit):
                    parser.parse_args(removed_args)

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
                    "log_sigma_min_obs": float(np.log(0.1)),
                    "sigma_max_frac_obs": 0.5,
                    "gamma_obs": 1.5,
                    "sigma_min_obs": 0.1,
                    "sigma_max_obs": 2.5,
                    "dmax": 2.0,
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
