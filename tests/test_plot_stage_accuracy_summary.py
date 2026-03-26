from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.5.plot_stage_accuracy_summary.py"
SPEC = importlib.util.spec_from_file_location("plot_stage_accuracy_summary", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotStageAccuracySummaryTests(unittest.TestCase):
    def test_plot_stage_accuracy_summary_creates_output_file(self) -> None:
        exploration_metrics = {
            "step_index": np.array([1, 2, 3], dtype=np.int64),
            "accuracy": np.array([0.4, 0.3, 0.2], dtype=np.float64),
            "overall_accuracy": 0.33,
            "random_accuracy": 1.0 / 14.0,
        }
        choice_metrics = {
            "overall_accuracy": 0.7,
            "random_accuracy": 1.0 / 8.0,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "summary.png"
            saved_path = plot_script.plot_stage_accuracy_summary(
                exploration_metrics,
                choice_metrics,
                output_path,
                "Demo",
            )

            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
