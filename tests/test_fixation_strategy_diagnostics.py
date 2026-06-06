from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.analysis.fixation_strategy import (  # noqa: E402
    high_value_percentile,
    strategy_records_from_trials,
    summarize_disambiguation_by_gap,
    summarize_metric_by_step,
)


class FixationStrategyDiagnosticsTests(unittest.TestCase):
    def test_high_value_percentile_uses_midrank_ties(self) -> None:
        values = np.array([1.0, 2.0, 2.0, 4.0])

        self.assertAlmostEqual(high_value_percentile(values, 0), 0.125)
        self.assertAlmostEqual(high_value_percentile(values, 1), 0.5)
        self.assertAlmostEqual(high_value_percentile(values, 3), 0.875)

    def test_strategy_records_align_fixation_with_pre_fixation_belief(self) -> None:
        trial = {
            "trial_uid": 7,
            "node_rewards": np.arange(1, 15, dtype=np.float64),
            "fixation_seq": [1, 3],
            "mu_traj": np.vstack([
                np.arange(14, dtype=np.float64),
                np.arange(14, dtype=np.float64) + 10.0,
                np.arange(14, dtype=np.float64) + 20.0,
            ]),
            "sigma_traj": np.vstack([
                np.linspace(1.0, 14.0, 14),
                np.linspace(14.0, 1.0, 14),
                np.ones(14),
            ]),
            "mu_path_traj": np.array(
                [
                    [10, 9, 1, 0, 0, 0, 0, 0],
                    [4, 8, 3, 2, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=np.float64,
            ),
        }

        records = strategy_records_from_trials([trial], dataset="demo", source="real")

        self.assertEqual(list(records["step"]), [1, 2])
        self.assertEqual(list(records["chosen_node"]), [1, 3])
        self.assertAlmostEqual(float(records["mu_chosen"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(records["mu_chosen"].iloc[1]), 12.0)
        self.assertIn("discriminative", records.columns)
        self.assertIn("top_two_path", records.columns)
        self.assertIn("true_discriminative", records.columns)
        self.assertIn("true_top_two_path", records.columns)
        self.assertIn("true_path_gap", records.columns)

    def test_summaries_return_expected_columns(self) -> None:
        trial = {
            "node_rewards": np.arange(1, 15, dtype=np.float64),
            "fixation_seq": [1, 3],
            "mu_traj": np.ones((3, 14), dtype=np.float64),
            "sigma_traj": np.ones((3, 14), dtype=np.float64),
            "mu_path_traj": np.array(
                [[10, 9, 1, 0, 0, 0, 0, 0], [8, 7, 1, 0, 0, 0, 0, 0], [0] * 8],
                dtype=np.float64,
            ),
        }
        records = strategy_records_from_trials([trial], dataset="demo", source="real")

        by_step = summarize_metric_by_step(records, "value_percentile")
        by_gap = summarize_disambiguation_by_gap(
            records,
            gap_column="path_gap",
            discriminative_column="top_two_path",
        )
        by_true_gap = summarize_disambiguation_by_gap(
            records,
            gap_column="true_path_gap",
            discriminative_column="true_top_two_path",
        )

        self.assertEqual(set(["dataset", "source", "step", "mean", "se", "n"]).issubset(by_step.columns), True)
        self.assertEqual(set(["dataset", "source", "path_gap_bin", "p_fixation"]).issubset(by_gap.columns), True)
        self.assertEqual(
            set(["dataset", "source", "path_gap_bin", "p_fixation"]).issubset(by_true_gap.columns),
            True,
        )
        self.assertEqual(set(by_gap["path_gap_bin"]).issubset({"0-1", "1-2", "2-3", "3-4", "4+"}), True)


if __name__ == "__main__":
    unittest.main()
