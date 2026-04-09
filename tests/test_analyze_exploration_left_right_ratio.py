from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import pandas as pd


SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "2.10.analyze_exploration_left_right_ratio.py"
)
SPEC = importlib.util.spec_from_file_location("analyze_exploration_left_right_ratio", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
analysis_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis_script)


class AnalyzeExplorationLeftRightRatioTests(unittest.TestCase):
    def test_analyze_left_right_fixation_ratio_counts_expected_values(self) -> None:
        df = pd.DataFrame(
            {
                "trial_error": [0, 1],
                "fixation_seq": [
                    [1, 3, 2, 5],
                    [7, 8, 11],
                ],
            }
        )

        metrics_all = analysis_script.analyze_left_right_fixation_ratio(df, trial_filter="all")
        self.assertEqual(metrics_all["n_trials"], 2)
        self.assertEqual(metrics_all["n_fixations"], 7)
        self.assertEqual(metrics_all["left_count"], 4)
        self.assertEqual(metrics_all["right_count"], 3)
        self.assertAlmostEqual(metrics_all["left_proportion"], 4.0 / 7.0)
        self.assertAlmostEqual(metrics_all["right_proportion"], 3.0 / 7.0)
        self.assertAlmostEqual(metrics_all["left_right_ratio"], 4.0 / 3.0)

        metrics_correct = analysis_script.analyze_left_right_fixation_ratio(
            df,
            trial_filter="correct_only",
        )
        self.assertEqual(metrics_correct["n_trials"], 1)
        self.assertEqual(metrics_correct["n_fixations"], 4)
        self.assertEqual(metrics_correct["left_count"], 2)
        self.assertEqual(metrics_correct["right_count"], 2)


if __name__ == "__main__":
    unittest.main()
