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

from scripts.analysis import compare_fixation_transition_metrics as compare_script  # noqa: E402
from scripts.analysis import plot_transition_metrics_real_fitted_optimal as three_source_script  # noqa: E402
from uncertainty.analysis.fixation_transitions import (  # noqa: E402
    TRANSITION_TYPE_ORDER,
    classify_transition,
    compare_transition_type_summaries,
    summarize_transition_types,
    summarize_transition_types_by_current_node,
)


class FixationTransitionMetricTests(unittest.TestCase):
    def test_classify_transition_tree_relations(self) -> None:
        self.assertEqual(classify_transition(1, 3), "child")
        self.assertEqual(classify_transition(3, 1), "parent")
        self.assertEqual(classify_transition(3, 4), "sibling")
        self.assertEqual(classify_transition(5, 5), "same")
        self.assertEqual(classify_transition(7, 9), "cousin")
        self.assertEqual(classify_transition(1, 2), "cross")

    def test_summarize_transition_types_counts_all_categories(self) -> None:
        summary = summarize_transition_types(
            [[1, 3, 4, 1, 2, 2, 5], [7, 9]],
            dataset="demo",
            source="real",
            n_trials=2,
        )

        self.assertEqual(list(summary["transition_type"]), list(TRANSITION_TYPE_ORDER))
        counts = dict(zip(summary["transition_type"], summary["count"]))
        self.assertEqual(
            counts,
            {
                "child": 2,
                "parent": 1,
                "sibling": 1,
                "same": 1,
                "cousin": 1,
                "cross": 1,
            },
        )
        self.assertEqual(int(summary["n_transitions"].iloc[0]), 7)
        self.assertAlmostEqual(float(summary["percentage"].sum()), 100.0)

    def test_compare_transition_type_summaries_adds_delta(self) -> None:
        long_summary = pd.concat(
            [
                summarize_transition_types([[1, 3, 4]], dataset="demo", source="real", n_trials=1),
                summarize_transition_types([[1, 2, 2]], dataset="demo", source="simulated", n_trials=1),
            ],
            ignore_index=True,
        )

        comparison = compare_transition_type_summaries(long_summary)
        child_row = comparison.loc[comparison["transition_type"] == "child"].iloc[0]
        cross_row = comparison.loc[comparison["transition_type"] == "cross"].iloc[0]

        self.assertAlmostEqual(float(child_row["percentage_delta_sim_minus_real"]), -50.0)
        self.assertAlmostEqual(float(cross_row["percentage_delta_sim_minus_real"]), 50.0)

    def test_by_current_node_summary_has_all_node_type_pairs(self) -> None:
        by_node = summarize_transition_types_by_current_node(
            [[1, 3, 4], [1, 2]],
            dataset="demo",
            source="real",
        )

        self.assertEqual(len(by_node), 14 * len(TRANSITION_TYPE_ORDER))
        node_one = by_node.loc[by_node["current_node"] == 1]
        self.assertEqual(int(node_one["n_transitions_from_current"].iloc[0]), 2)

    def test_script_integration_writes_metric_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            sim_dir = root / "sim"
            output_dir = root / "out"
            data_dir.mkdir()
            sim_dir.mkdir()

            real_df = pd.DataFrame(
                {
                    "fixation_seq": [[1, 3, 4], [1, 2]],
                    "trial_error": [0, 0],
                    "condition": ["a", "b"],
                }
            )
            sim_df = pd.DataFrame(
                {
                    "fixation_seq": [[1, 2, 2], [7, 9]],
                }
            )
            joblib.dump(real_df, data_dir / "demo_clean.joblib")
            joblib.dump(sim_df, sim_dir / "demo_fitted_agent_sim.joblib")

            long_summary, comparison, dataset_info = compare_script.compute_all_metrics(
                ["demo"],
                data_dir=data_dir,
                sim_dir=sim_dir,
                trial_filter="all",
            )
            figure_path = output_dir / "metrics.png"
            saved_path = compare_script.plot_transition_type_comparison(
                comparison,
                output_path=figure_path,
                show=False,
            )

            self.assertFalse(long_summary.empty)
            self.assertEqual(saved_path, figure_path)
            self.assertTrue(figure_path.exists())
            self.assertEqual(sorted(path.name for path in output_dir.iterdir()), ["metrics.png"])
            self.assertEqual(bool(dataset_info["trial_count_matches"].iloc[0]), True)
            self.assertIn("percentage_delta_sim_minus_real", comparison.columns)

    def test_script_loads_optimal_agent_payload_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sim_dir = Path(tmpdir)
            joblib.dump(
                {
                    "results": [
                        {"fixation_seq": [1, 3, 4]},
                        {"fixation_seq": [1, 2, 2]},
                    ]
                },
                sim_dir / "demo_optimal_agent_results.joblib",
            )

            sequences, n_rows = compare_script.load_simulated_sequences(
                "demo",
                sim_dir,
                sim_source="optimal_agent",
            )

            self.assertEqual(sequences, [[1, 3, 4], [1, 2, 2]])
            self.assertEqual(n_rows, 2)

    def test_three_source_script_plots_real_fitted_and_optimal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            fitted_dir = root / "fitted"
            optimal_dir = root / "optimal"
            output_dir = root / "out"
            data_dir.mkdir()
            fitted_dir.mkdir()
            optimal_dir.mkdir()

            joblib.dump(
                pd.DataFrame(
                    {
                        "fixation_seq": [[1, 3, 4], [1, 2]],
                        "trial_error": [0, 0],
                        "condition": ["a", "b"],
                    }
                ),
                data_dir / "demo_clean.joblib",
            )
            joblib.dump(
                pd.DataFrame({"fixation_seq": [[1, 2, 2], [7, 9]]}),
                fitted_dir / "demo_fitted_agent_sim.joblib",
            )
            joblib.dump(
                {"results": [{"fixation_seq": [1, 3]}, {"fixation_seq": [5, 6]}]},
                optimal_dir / "demo_optimal_agent_results.joblib",
            )

            summary, info = three_source_script.compute_three_source_transition_summary(
                ["demo"],
                data_dir=data_dir,
                fitted_sim_dir=fitted_dir,
                optimal_sim_dir=optimal_dir,
                trial_filter="all",
            )
            figure_path = output_dir / "three_sources.png"
            saved = three_source_script.plot_transition_type_source_comparison(
                summary,
                output_path=figure_path,
                show=False,
            )

            self.assertEqual(set(summary["source"]), {"real", "fitted_agent", "optimal_agent"})
            self.assertEqual(bool(info["trial_count_matches"].iloc[0]), True)
            self.assertEqual(saved, figure_path)
            self.assertTrue(figure_path.exists())

    def test_three_source_script_loads_multiple_optimal_replay_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            fitted_dir = root / "fitted"
            replay_root = root / "optimal_replay"
            output_dir = root / "out"
            data_dir.mkdir()
            fitted_dir.mkdir()

            joblib.dump(
                pd.DataFrame(
                    {
                        "fixation_seq": [[1, 3, 4], [1, 2]],
                        "trial_error": [0, 0],
                        "condition": ["a", "b"],
                    }
                ),
                data_dir / "demo_clean.joblib",
            )
            joblib.dump(
                pd.DataFrame({"fixation_seq": [[1, 2, 2], [7, 9]]}),
                fitted_dir / "demo_fitted_agent_sim.joblib",
            )
            for utility, sequences in {
                "expected_value": [[1, 3], [5, 6]],
                "prob_best": [[2, 5], [7, 9]],
            }.items():
                target = replay_root / "oracle_r" / utility / "suffix"
                target.mkdir(parents=True)
                joblib.dump(
                    {"results": [{"fixation_seq": seq} for seq in sequences]},
                    target / "demo_optimal_agent_results.joblib",
                )

            summary, info = three_source_script.compute_replay_version_transition_summary(
                ["demo"],
                data_dir=data_dir,
                fitted_sim_dir=fitted_dir,
                optimal_replay_root=replay_root,
                optimal_version="oracle_r",
                optimal_utility_modes=("expected_value", "prob_best"),
                trial_filter="all",
            )
            figure_path = output_dir / "multi_optimal.png"
            saved = three_source_script.plot_transition_type_source_comparison(
                summary,
                source_order=(
                    "real",
                    "fitted_agent",
                    "optimal_expected_value",
                    "optimal_prob_best",
                ),
                output_path=figure_path,
                show=False,
            )

            self.assertEqual(
                set(summary["source"]),
                {"real", "fitted_agent", "optimal_expected_value", "optimal_prob_best"},
            )
            self.assertEqual(bool(info["trial_count_matches"].iloc[0]), True)
            self.assertEqual(saved, figure_path)
            self.assertTrue(figure_path.exists())


if __name__ == "__main__":
    unittest.main()
