from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "2.3.plot_exploration_accuracy.py"
)
SPEC = importlib.util.spec_from_file_location("plot_exploration_accuracy", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotExplorationAccuracyTests(unittest.TestCase):
    def test_compute_stepwise_top1_accuracy_matches_true_next_fixation(self) -> None:
        payload = {
            "metadata": {
                "trial_filter": "all",
                "trial_id_column": "trial_uid",
            },
            "trial_ids": [10, 11],
            "belief_trajs": [
                {
                    "fix_prob_seq": [
                        np.array([0.1, 0.7, 0.2] + [0.0] * 11, dtype=np.float64),
                        np.array([0.6, 0.2, 0.2] + [0.0] * 11, dtype=np.float64),
                    ]
                },
                {
                    "fix_prob_seq": [
                        np.array([0.8, 0.1, 0.1] + [0.0] * 11, dtype=np.float64),
                    ]
                },
            ],
        }
        df = pd.DataFrame(
            {
                "trial_uid": [10, 11],
                "trial_num": [1, 1],
                "fixation_seq": [
                    [1, 2, 1],
                    [2, 1],
                ]
            },
            index=[100, 101],
        )

        metrics = plot_script.compute_stepwise_top1_accuracy(payload, df)

        self.assertEqual(metrics["step_index"].tolist(), [1, 2])
        self.assertEqual(metrics["total_counts"].tolist(), [2, 1])
        self.assertEqual(metrics["correct_counts"].tolist(), [2, 1])
        self.assertAlmostEqual(metrics["accuracy"][0], 1.0)
        self.assertAlmostEqual(metrics["accuracy"][1], 1.0)
        self.assertAlmostEqual(metrics["overall_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
