from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "3.1.plot_model_summary.py"
SPEC = importlib.util.spec_from_file_location("plot_model_summary", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotModelSummaryTests(unittest.TestCase):
    def test_ordered_behavioral_params_places_u_and_v_pairs_adjacent(self) -> None:
        behavioral_params = {
            "exploration": [
                ("beta_u", 1.0),
                ("beta_v", 2.0),
                ("beta_class1", 3.0),
                ("beta_class2", 4.0),
                ("beta_class3", 5.0),
                ("beta_side", 6.0),
                ("beta_switch", 7.0),
                ("beta_d", 8.0),
            ],
            "choice": [
                ("beta_choice_v", 9.0),
                ("beta_choice_u", 10.0),
            ],
        }

        ordered = plot_script._ordered_behavioral_params(behavioral_params)
        ordered_names = [name for name, _, _ in ordered]

        self.assertEqual(
            ordered_names,
            [
                "beta_u",
                "beta_choice_u",
                "beta_v",
                "beta_choice_v",
                "beta_class1",
                "beta_class2",
                "beta_class3",
                "beta_side",
                "beta_switch",
                "beta_d",
            ],
        )

    def test_plot_model_summary_creates_output_file(self) -> None:
        exploration_metrics = {
            "step_index": np.array([1, 2, 3], dtype=np.int64),
            "accuracy": np.array([0.4, 0.3, 0.2], dtype=np.float64),
            "total_counts": np.array([10, 8, 6], dtype=np.int64),
            "overall_accuracy": 0.33,
            "random_accuracy": 1.0 / 14.0,
        }
        choice_metrics = {
            "overall_accuracy": 0.7,
            "random_accuracy": 1.0 / 8.0,
        }
        behavioral_params = {
            "exploration": [
                ("beta_u", 1.0),
                ("beta_v", 0.5),
                ("beta_side", 0.2),
                ("beta_switch", -0.3),
                ("beta_d", 0.1),
            ],
            "choice": [("beta_choice_u", 2.0), ("beta_choice_v", 1.5)],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "model_summary.png"
            saved_path = plot_script.plot_model_summary(
                exploration_metrics,
                choice_metrics,
                behavioral_params,
                output_path,
                "Demo",
            )

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
