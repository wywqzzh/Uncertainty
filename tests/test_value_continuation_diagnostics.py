from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis import plot_value_continuation_diagnostics as value_script  # noqa: E402
from uncertainty.analysis.value_continuation import (  # noqa: E402
    continuation_records_from_trials,
    summarize_value_continuation,
)
from uncertainty.plotting.value_continuation import plot_dataset_value_continuation  # noqa: E402


class ValueContinuationDiagnosticsTests(unittest.TestCase):
    def test_continuation_records_use_next_layer_fixation(self) -> None:
        records = continuation_records_from_trials(
            [
                {
                    "trial_uid": 1,
                    "node_rewards": [1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1, 1, 1],
                    "fixation_seq": [1, 2, 3, 4, 8],
                }
            ],
            dataset="demo",
            source="real",
        )

        self.assertEqual(list(records["node"]), [1, 2, 3, 4])
        self.assertEqual(list(records["next_node"]), [2, 3, 4, 8])
        self.assertEqual(list(records["layer"]), [1, 1, 2, 2])
        self.assertEqual(list(records["next_layer"]), [1, 2, 2, 3])
        self.assertEqual(list(records["continued"]), [0, 1, 0, 1])
        self.assertEqual(list(records["value"]), [1.0, 2.0, 3.0, 4.0])

    def test_summary_computes_next_layer_transition_probability_by_value(self) -> None:
        records = continuation_records_from_trials(
            [
                {
                    "trial_uid": 1,
                    "node_rewards": [1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1, 1, 1],
                    "fixation_seq": [1, 2, 3, 4],
                },
                {
                    "trial_uid": 2,
                    "node_rewards": [1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1, 1, 1],
                    "fixation_seq": [1, 3],
                },
            ],
            dataset="demo",
            source="real",
        )
        summary = summarize_value_continuation(records, value_levels=[1, 2, 3, 4])
        row = summary.loc[
            (summary["source"] == "real")
            & (summary["layer"] == 1)
            & (summary["value"] == 1.0)
        ].iloc[0]

        self.assertEqual(int(row["n"]), 2)
        self.assertAlmostEqual(float(row["p_continue"]), 0.5)

    def test_script_loads_three_sources_and_plots_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            fitted_dir = root / "fitted"
            optimal_dir = root / "optimal"
            output_dir = root / "out"
            data_dir.mkdir()
            fitted_dir.mkdir()
            optimal_dir.mkdir()

            real_df = pd.DataFrame(
                {
                    "trial_uid": [1, 2],
                    "node_rewards": [
                        [1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1, 1, 1],
                        [2, 1, 4, 3, 5, 6, 1, 1, 1, 1, 1, 1, 1, 1],
                    ],
                    "fixation_seq": [[1, 3, 7], [2, 5]],
                    "trial_error": [0, 0],
                    "condition": ["a", "b"],
                }
            )
            fitted_df = pd.DataFrame(
                {
                    "trial_uid": [1, 2],
                    "node_rewards": real_df["node_rewards"],
                    "fixation_seq": [[1, 4], [2]],
                }
            )
            optimal_payload = {
                "results": [
                    {
                        "trial_id": 1,
                        "node_rewards": real_df["node_rewards"].iloc[0],
                        "fixation_seq": [3, 4],
                    },
                    {
                        "trial_id": 2,
                        "node_rewards": real_df["node_rewards"].iloc[1],
                        "fixation_seq": [5],
                    },
                ]
            }
            joblib.dump(real_df, data_dir / "demo_clean.joblib")
            joblib.dump(fitted_df, fitted_dir / "demo_fitted_agent_sim.joblib")
            joblib.dump(optimal_payload, optimal_dir / "demo_optimal_agent_results.joblib")

            records, summary = value_script.compute_dataset_value_continuation(
                "demo",
                data_dir=data_dir,
                fitted_sim_dir=fitted_dir,
                optimal_sim_dir=optimal_dir,
                trial_filter="all",
            )
            figure_path = output_dir / "demo.png"
            saved = plot_dataset_value_continuation(
                summary,
                dataset="demo",
                output_path=figure_path,
                show=False,
            )

            self.assertEqual(set(records["source"]), {"real", "fitted_agent", "optimal_agent"})
            self.assertEqual(saved, figure_path)
            self.assertTrue(figure_path.exists())

    def test_script_loads_multiple_optimal_replay_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            fitted_dir = root / "fitted"
            replay_root = root / "optimal_replay"
            output_dir = root / "out"
            data_dir.mkdir()
            fitted_dir.mkdir()

            real_df = pd.DataFrame(
                {
                    "trial_uid": [1],
                    "node_rewards": [[1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 1, 1, 1]],
                    "fixation_seq": [[1, 3, 7]],
                    "trial_error": [0],
                    "condition": ["a"],
                }
            )
            fitted_df = pd.DataFrame(
                {
                    "trial_uid": [1],
                    "node_rewards": real_df["node_rewards"],
                    "fixation_seq": [[1, 4]],
                }
            )
            payload_a = {
                "results": [
                    {
                        "trial_id": 1,
                        "node_rewards": real_df["node_rewards"].iloc[0],
                        "fixation_seq": [3, 4],
                    }
                ]
            }
            payload_b = {
                "results": [
                    {
                        "trial_id": 1,
                        "node_rewards": real_df["node_rewards"].iloc[0],
                        "fixation_seq": [5, 6],
                    }
                ]
            }
            joblib.dump(real_df, data_dir / "demo_clean.joblib")
            joblib.dump(fitted_df, fitted_dir / "demo_fitted_agent_sim.joblib")
            for utility, payload in {"expected_value": payload_a, "prob_best": payload_b}.items():
                target = replay_root / "oracle_r" / utility / "suffix"
                target.mkdir(parents=True)
                joblib.dump(payload, target / "demo_optimal_agent_results.joblib")

            records, summary = value_script.compute_dataset_value_continuation_for_version(
                "demo",
                data_dir=data_dir,
                fitted_sim_dir=fitted_dir,
                optimal_replay_root=replay_root,
                optimal_version="oracle_r",
                optimal_utility_modes=("expected_value", "prob_best"),
                trial_filter="all",
            )
            figure_path = output_dir / "demo_multi.png"
            saved = plot_dataset_value_continuation(
                summary,
                dataset="demo",
                output_path=figure_path,
                show=False,
            )

            self.assertEqual(
                set(records["source"]),
                {"real", "fitted_agent", "optimal_expected_value", "optimal_prob_best"},
            )
            self.assertEqual(saved, figure_path)
            self.assertTrue(figure_path.exists())


if __name__ == "__main__":
    unittest.main()
