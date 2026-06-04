from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.figures import plot_optimal_fit_diagnostics as plot_script  # noqa: E402


class PlotOptimalFitDiagnosticsTests(unittest.TestCase):
    def test_plot_all_replays_beliefs_and_writes_only_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_path = root / "synthetic_clean.joblib"
            payload_path = root / "synthetic_expected_value_optimal_fit.joblib"
            summary_path = root / "summary.csv"
            output_dir = root / "figs"

            frame = pd.DataFrame(
                {
                    "trial_uid": [1, 2],
                    "trial_error": [0, 0],
                    "condition": [1, 1],
                    "node_rewards": [
                        np.array([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2], dtype=np.float64),
                        np.array([6, 5, 4, 3, 2, 1, 6, 5, 4, 3, 2, 1, 6, 5], dtype=np.float64),
                    ],
                    "fixation_seq": [[1, 5], [14]],
                    "chosen_path": [(1, 3, 7), (2, 5, 11)],
                }
            )
            joblib.dump(frame, data_path, compress=3)
            joblib.dump(
                {
                    "utility_mode": "expected_value",
                    "params": {
                        "sigma_min_init": 0.5,
                        "alpha_obs_init": 0.2,
                        "sigma_min_explore": 0.8,
                        "alpha_obs_explore": 0.1,
                        "fixation_cost": 1.0,
                        "saccade_cost": 0.2,
                        "action_beta": 0.7,
                        "stop_bias": 0.0,
                    },
                    "fixed": {
                        "mu_prior": 3.5,
                        "sigma_prior": 10.0,
                        "prob_best_terminal_scale": 30.0,
                        "observation_samples": 3,
                        "observation_seed": 7,
                        "planning_seed": 11,
                        "mc_samples": 1,
                        "pcs_samples": 4,
                        "planning_depth": 1,
                        "execution_observation_mode": "sampled_mean",
                    },
                },
                payload_path,
                compress=3,
            )
            with summary_path.open("w", newline="", encoding="utf-8") as handle:
                fieldnames = [
                    "dataset",
                    "utility_mode",
                    "joblib_path",
                    "payload_path",
                    "trial_filter",
                    "mu_prior",
                    "sigma_prior",
                    "observation_samples",
                    "observation_seed",
                    "planning_seed",
                    "mc_samples",
                    "pcs_samples",
                    "prob_best_terminal_scale",
                ]
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "dataset": "synthetic",
                        "utility_mode": "expected_value",
                        "joblib_path": str(data_path),
                        "payload_path": str(payload_path),
                        "trial_filter": "all",
                        "mu_prior": "3.5",
                        "sigma_prior": "10.0",
                        "observation_samples": "3",
                        "observation_seed": "7",
                        "planning_seed": "11",
                        "mc_samples": "1",
                        "pcs_samples": "4",
                        "prob_best_terminal_scale": "30.0",
                    }
                )

            paths = plot_script.plot_all(
                summary_path=summary_path,
                output_dir=output_dir,
                fixation_node=3,
                l=1.0,
            )

            self.assertEqual(len(paths), 1)
            self.assertTrue(paths[0].exists())
            self.assertEqual(paths[0].suffix, ".png")
            self.assertGreater(paths[0].stat().st_size, 0)
            actual_files = [path for path in output_dir.iterdir() if path.is_file()]
            self.assertEqual(actual_files, paths)


if __name__ == "__main__":
    unittest.main()
