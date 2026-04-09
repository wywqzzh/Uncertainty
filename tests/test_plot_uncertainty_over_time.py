from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "3.3.plot_uncertainty_over_time.py"
SPEC = importlib.util.spec_from_file_location("plot_uncertainty_over_time", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotUncertaintyOverTimeTests(unittest.TestCase):
    def test_compute_belief_over_time_returns_expected_shapes(self) -> None:
        belief_payload = {
            "belief_trajs": [
                {
                    "mu_traj": np.vstack([np.full(14, 1.0), np.full(14, 2.0), np.full(14, 3.0)]),
                    "sigma_traj": np.vstack([np.full(14, 3.0), np.full(14, 2.0), np.full(14, 1.0)]),
                },
                {
                    "mu_traj": np.vstack([np.full(14, 2.0), np.full(14, 2.0)]),
                    "sigma_traj": np.vstack([np.full(14, 4.0), np.full(14, 2.0)]),
                },
            ]
        }
        params_payload = {"params": {"mu_prior": 3.5, "sigma_prior": 10.0}}

        metrics = plot_script.compute_belief_over_time(belief_payload, params_payload=params_payload)

        self.assertEqual(metrics["time_index"].shape, (4,))
        self.assertEqual(metrics["mean_mu_diff"].shape, (4, 14))
        self.assertEqual(metrics["sem_mu_diff"].shape, (4, 14))
        self.assertEqual(metrics["mean_sigma"].shape, (4, 14))
        self.assertEqual(metrics["sem_sigma"].shape, (4, 14))
        self.assertTrue(np.array_equal(metrics["time_index"], np.array([-1, 0, 1, 2], dtype=np.int64)))
        self.assertTrue(np.array_equal(metrics["counts_by_time"], np.array([2, 2, 2, 1], dtype=np.int64)))
        self.assertEqual(metrics["n_trials"], 2)
        self.assertAlmostEqual(metrics["mean_mu_diff"][0, 0], 1.0)
        self.assertAlmostEqual(metrics["mean_sigma"][0, 0], 10.0)
        self.assertAlmostEqual(metrics["mean_mu_diff"][1, 0], -1.0)
        self.assertAlmostEqual(metrics["mean_sigma"][1, 0], 3.5)
        self.assertAlmostEqual(metrics["mean_mu_diff"][3, 0], 0.0)
        self.assertAlmostEqual(metrics["mean_sigma"][3, 0], 1.0)

    def test_compute_uncertainty_over_time_returns_expected_shapes(self) -> None:
        belief_payload = {
            "belief_trajs": [
                {"mu_traj": np.vstack([np.full(14, 1.0)]), "sigma_traj": np.vstack([np.full(14, 3.0)])},
                {"mu_traj": np.vstack([np.full(14, 2.0)]), "sigma_traj": np.vstack([np.full(14, 5.0)])},
            ]
        }

        metrics = plot_script.compute_uncertainty_over_time(belief_payload)
        self.assertEqual(metrics["time_index"].shape, (1,))
        self.assertEqual(metrics["mean_sigma"].shape, (1, 14))
        self.assertEqual(metrics["sem_sigma"].shape, (1, 14))
        self.assertAlmostEqual(metrics["mean_sigma"][0, 0], 4.0)

    def test_plot_belief_over_time_creates_output_file(self) -> None:
        metrics = {
            "time_index": np.arange(4, dtype=np.int64),
            "mean_mu_diff": np.tile(np.linspace(-2.0, 0.0, 4, dtype=np.float64)[:, None], (1, 14)),
            "sem_mu_diff": np.full((4, 14), 0.1, dtype=np.float64),
            "mean_sigma": np.tile(np.linspace(3.0, 1.0, 4, dtype=np.float64)[:, None], (1, 14)),
            "sem_sigma": np.full((4, 14), 0.1, dtype=np.float64),
            "counts_by_time": np.array([10, 10, 8, 6], dtype=np.int64),
            "n_trials": 10,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "belief_over_time.png"
            saved_path = plot_script.plot_belief_over_time(metrics, output_path, "Demo")
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
