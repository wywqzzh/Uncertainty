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

from scripts.figures import plot_optimal_agent_diagnostics as script  # noqa: E402
from uncertainty.model.task import build_geometry  # noqa: E402
from uncertainty.plotting import optimal_agent as plot_module  # noqa: E402


def _path_reward(node_rewards: np.ndarray, path: tuple[int, int, int]) -> float:
    return float(sum(float(node_rewards[node - 1]) for node in path))


def _fake_result(trial_id: int = 101, repeat: int = 0) -> dict:
    node_rewards = np.array(
        [2.0, 1.0, 3.0, 0.5, 1.5, 2.5, 0.0, 4.0, 0.5, 1.0, 2.0, 3.0, 1.0, 5.0],
        dtype=np.float64,
    )
    chosen_path = (1, 3, 8)
    reward = _path_reward(node_rewards, chosen_path)
    mu_traj = np.vstack(
        [
            np.full(14, 3.5, dtype=np.float64),
            np.linspace(2.0, 4.0, 14, dtype=np.float64),
            node_rewards,
        ]
    )
    sigma_traj = np.vstack(
        [
            np.full(14, 10.0, dtype=np.float64),
            np.full(14, 4.0, dtype=np.float64),
            np.full(14, 1.0, dtype=np.float64),
        ]
    )
    mu_path_traj = np.array(
        [
            [10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5],
            [9.0, 9.5, 5.0, 6.0, 7.0, 8.0, 8.5, 9.2],
            [5.0, reward, 3.0, 3.5, 4.5, 5.5, 4.5, 8.5],
        ],
        dtype=np.float64,
    )
    sigma_path_traj = np.full((3, 8), 2.0, dtype=np.float64)
    return {
        "trial_id": trial_id,
        "repeat": repeat,
        "node_rewards": node_rewards,
        "fixation_seq": [1, 3],
        "chosen_path": chosen_path,
        "reward": reward,
        "utility": reward - 0.1,
        "total_cost": 0.1,
        "forced_stop": False,
        "init_observation": node_rewards.copy(),
        "observation_seq": np.vstack([node_rewards, node_rewards]),
        "mu_traj": mu_traj,
        "sigma_traj": sigma_traj,
        "mu_path_traj": mu_path_traj,
        "sigma_path_traj": sigma_path_traj,
        "action_value_traj": [
            {
                "action": "fixate",
                "fixation_node": 1,
                "value": 1.5,
                "stop_value": 1.0,
                "fixation_values": np.linspace(0.0, 1.5, 14, dtype=np.float64),
                "best_fixation": 1,
                "best_fixation_value": 1.5,
            },
            {
                "action": "stop",
                "fixation_node": None,
                "value": 2.0,
                "stop_value": 2.0,
                "fixation_values": np.linspace(0.0, 1.0, 14, dtype=np.float64),
                "best_fixation": 14,
                "best_fixation_value": 1.0,
            },
        ],
        "stop_value_traj": [1.0, 2.0],
        "config": {"utility_mode": "expected_value"},
        "agent_params": {},
        "max_steps_used": 2,
    }


def _fake_payload() -> dict:
    return {
        "metadata": {"l": 1.0, "seed": 0},
        "agent_params": {},
        "config": {"utility_mode": "expected_value"},
        "results": [_fake_result(), _fake_result(trial_id=102, repeat=0)],
        "summary_rows": [],
    }


class PlotOptimalAgentDiagnosticsTests(unittest.TestCase):
    def test_compute_batch_metrics_returns_expected_fields(self) -> None:
        payload = _fake_payload()
        metrics = plot_module.compute_batch_metrics(payload, build_geometry())

        self.assertEqual(metrics["n_results"], 2)
        self.assertIn("accuracy", metrics)
        self.assertIn("mean_regret", metrics)
        self.assertEqual(metrics["n_fixations"].shape, (2,))
        self.assertTrue(np.all(np.isfinite(metrics["reward"])))

    def test_select_trial_result_by_trial_and_repeat(self) -> None:
        payload = _fake_payload()
        selected = plot_module.select_trial_result(payload, trial_id=102, repeat=0)

        self.assertEqual(selected["trial_id"], 102)

    def test_plot_functions_create_output_files(self) -> None:
        payload = _fake_payload()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            trial_path = root / "trial.png"
            batch_path = root / "batch.png"

            self.assertEqual(
                plot_module.plot_optimal_trial_diagnostics(payload["results"][0], trial_path, geom=build_geometry()),
                trial_path,
            )
            self.assertEqual(
                plot_module.plot_optimal_batch_summary(payload, batch_path, geom=build_geometry()),
                batch_path,
            )
            self.assertTrue(trial_path.exists())
            self.assertTrue(batch_path.exists())

    def test_cli_writes_batch_and_trial_figures(self) -> None:
        payload = _fake_payload()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            payload_path = root / "demo_optimal_agent_results.joblib"
            output_dir = root / "figs"
            joblib.dump(payload, payload_path)

            exit_code = script.main(
                [
                    "--payload-path",
                    str(payload_path),
                    "--output-dir",
                    str(output_dir),
                    "--plot",
                    "both",
                    "--trial-id",
                    "101",
                    "--repeat",
                    "0",
                ]
            )

            self.assertEqual(exit_code, 0)
            self.assertTrue((output_dir / "demo_optimal_agent_batch_diagnostics.png").exists())
            self.assertTrue((output_dir / "demo_trial-101_repeat-0_optimal_agent_diagnostics.png").exists())


if __name__ == "__main__":
    unittest.main()
