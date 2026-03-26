from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.4.plot_choice_accuracy.py"
SPEC = importlib.util.spec_from_file_location("plot_choice_accuracy", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotChoiceAccuracyTests(unittest.TestCase):
    def test_compute_choice_accuracy_uses_argmax_path_prediction(self) -> None:
        choice_payload = {
            "params": {
                "beta_choice_v": 1.0,
                "beta_choice_u": 0.0,
            }
        }
        belief_payload = {
            "metadata": {
                "trial_filter": "all",
                "trial_id_column": "trial_uid",
            },
            "trial_ids": [10, 11],
            "final_beliefs": [
                {
                    "mu_path": np.array([5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                    "sigma_path": np.ones(8),
                },
                {
                    "mu_path": np.array([0.0, 0.0, 0.0, 0.0, 6.0, 1.0, 0.0, 0.0]),
                    "sigma_path": np.ones(8),
                },
            ],
        }
        df = pd.DataFrame(
            {
                "trial_uid": [10, 11],
                "trial_num": [1, 1],
                "trial_error": [0, 0],
                "chosen_path": [
                    [1, 3, 7],
                    [2, 5, 11],
                ],
            }
        )

        metrics = plot_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)

        self.assertAlmostEqual(metrics["overall_accuracy"], 1.0)
        self.assertEqual(metrics["overall_correct"], 2.0)
        self.assertEqual(metrics["overall_total"], 2.0)
        self.assertAlmostEqual(metrics["random_accuracy"], 1.0 / 8.0)

    def test_compute_choice_accuracy_matches_positive_sigma_formula_with_negative_beta_u(self) -> None:
        choice_payload = {
            "params": {
                "beta_choice_v": 0.0,
                "beta_choice_u": -1.0,
            }
        }
        belief_payload = {
            "metadata": {
                "trial_filter": "all",
                "trial_id_column": "trial_uid",
            },
            "trial_ids": [10],
            "final_beliefs": [
                {
                    "mu_path": np.zeros(8),
                    "sigma_path": np.array([1.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]),
                },
            ],
        }
        df = pd.DataFrame(
            {
                "trial_uid": [10],
                "trial_num": [1],
                "trial_error": [0],
                "chosen_path": [[1, 3, 7]],
            }
        )

        metrics = plot_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)

        self.assertAlmostEqual(metrics["overall_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
