from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model.utils import DEFAULT_MODEL_SPEC, model_spec_suffix


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.9.plot_t0_belief_quality.py"
SPEC = importlib.util.spec_from_file_location("plot_t0_belief_quality", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotT0BeliefQualityTests(unittest.TestCase):
    def test_result_path_resolution_uses_model_spec_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            result_dir = output_dir / model_spec_suffix(DEFAULT_MODEL_SPEC)
            result_dir.mkdir(parents=True, exist_ok=True)
            target = result_dir / "demo_lbfgsb_exploration_belief.joblib"
            target.touch()

            resolved = plot_script._belief_path_from_prefix(
                "demo",
                "lbfgsb",
                output_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
            )
            self.assertEqual(resolved, target)

    def test_compute_t0_belief_quality_returns_expected_shapes(self) -> None:
        belief_payload = {
            "belief_trajs": [
                {
                    "mu_traj": np.vstack([np.arange(14, dtype=np.float64), np.arange(14, dtype=np.float64)]),
                    "sigma_traj": np.vstack([np.ones(14, dtype=np.float64), np.ones(14, dtype=np.float64)]),
                },
                {
                    "mu_traj": np.vstack([np.arange(14, dtype=np.float64) + 1.0, np.arange(14, dtype=np.float64)]),
                    "sigma_traj": np.vstack([np.ones(14, dtype=np.float64) * 2.0, np.ones(14, dtype=np.float64)]),
                },
            ],
            "trial_ids": [1, 2],
            "metadata": {"trial_filter": "all", "trial_id_column": "trial_uid"},
        }
        df = pd.DataFrame(
            {
                "trial_uid": [1, 2],
                "trial_error": [0, 0],
                "node_rewards": [
                    list(np.arange(14, dtype=np.float64)),
                    list(np.arange(14, dtype=np.float64)),
                ],
            }
        )

        metrics = plot_script.compute_t0_belief_quality(belief_payload, df)

        self.assertEqual(metrics["node_index"].shape, (14,))
        self.assertEqual(metrics["mean_abs_error_by_node"].shape, (14,))
        self.assertEqual(metrics["sem_abs_error_by_node"].shape, (14,))
        self.assertEqual(metrics["mean_sigma_by_node"].shape, (14,))
        self.assertEqual(metrics["sem_sigma_by_node"].shape, (14,))
        self.assertEqual(metrics["mean_sigma_t1_by_node"].shape, (14,))
        self.assertEqual(metrics["sem_sigma_t1_by_node"].shape, (14,))
        self.assertEqual(metrics["mean_sigma_t2_by_node"].shape, (14,))
        self.assertEqual(metrics["sem_sigma_t2_by_node"].shape, (14,))
        self.assertEqual(metrics["mean_sigma_delta_by_node"].shape, (14,))
        self.assertEqual(metrics["sem_sigma_delta_by_node"].shape, (14,))
        self.assertEqual(metrics["mean_sigma_t1_delta_by_node"].shape, (14,))
        self.assertEqual(metrics["sem_sigma_t1_delta_by_node"].shape, (14,))
        self.assertEqual(metrics["n_trials"], 2)
        self.assertEqual(metrics["n_trials_sigma_t1"], 2)
        self.assertEqual(metrics["n_trials_sigma_t2"], 0)
        self.assertEqual(metrics["n_trials_t1"], 2)
        self.assertAlmostEqual(metrics["overall_mean_abs_error"], 0.5)
        self.assertAlmostEqual(metrics["overall_mean_sigma"], 1.5)
        self.assertAlmostEqual(metrics["overall_mean_sigma_t1"], 1.0)
        self.assertTrue(np.isnan(metrics["overall_mean_sigma_t2"]))
        self.assertAlmostEqual(metrics["overall_mean_sigma_delta"], 0.5)
        self.assertAlmostEqual(metrics["overall_mean_sigma_t1_delta"], 0.0)

    def test_plot_t0_belief_quality_creates_output_file(self) -> None:
        metrics = {
            "node_index": np.arange(1, 15, dtype=np.int64),
            "mean_abs_error_by_node": np.linspace(0.1, 0.5, 14, dtype=np.float64),
            "sem_abs_error_by_node": np.full(14, 0.02, dtype=np.float64),
            "mean_sigma_by_node": np.linspace(0.2, 0.8, 14, dtype=np.float64),
            "sem_sigma_by_node": np.full(14, 0.03, dtype=np.float64),
            "mean_sigma_t1_by_node": np.linspace(0.18, 0.72, 14, dtype=np.float64),
            "sem_sigma_t1_by_node": np.full(14, 0.03, dtype=np.float64),
            "mean_sigma_t2_by_node": np.linspace(0.16, 0.64, 14, dtype=np.float64),
            "sem_sigma_t2_by_node": np.full(14, 0.03, dtype=np.float64),
            "mean_sigma_delta_by_node": np.linspace(0.05, 0.25, 14, dtype=np.float64),
            "sem_sigma_delta_by_node": np.full(14, 0.01, dtype=np.float64),
            "mean_sigma_t1_delta_by_node": np.linspace(0.02, 0.12, 14, dtype=np.float64),
            "sem_sigma_t1_delta_by_node": np.full(14, 0.01, dtype=np.float64),
            "overall_mean_abs_error": 0.3,
            "overall_mean_sigma": 0.5,
            "overall_mean_sigma_t1": 0.45,
            "overall_mean_sigma_t2": 0.40,
            "overall_mean_sigma_delta": 0.15,
            "overall_mean_sigma_t1_delta": 0.07,
            "n_trials": 10,
            "n_trials_sigma_t1": 10,
            "n_trials_sigma_t2": 8,
            "n_trials_t1": 10,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "t0_belief_quality.png"
            saved_path = plot_script.plot_t0_belief_quality(metrics, output_path, "Demo")
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
