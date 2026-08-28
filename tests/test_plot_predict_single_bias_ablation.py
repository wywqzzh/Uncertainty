from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis
from scripts.descriptive.predict_single import plot_predict_single_bias_ablation as ablation


class PlotPredictSingleBiasAblationTests(unittest.TestCase):
    def test_bic_uses_prediction_count(self) -> None:
        expected = 20.0 + 3.0 * np.log(100)
        self.assertAlmostEqual(ablation.bic_from_log_likelihood(-10.0, 3, 100), expected)

    def test_summary_uses_best_nll_and_selected_accuracy(self) -> None:
        ranked = [
            analysis.FitScore(
                "demo",
                1,
                -10.0,
                Path("one.joblib"),
                optimizer_param_keys=("a", "b"),
                n_predictions=100,
            ),
            analysis.FitScore(
                "demo",
                2,
                -12.0,
                Path("two.joblib"),
                optimizer_param_keys=("a", "b"),
                n_predictions=100,
            ),
        ]
        selected = [
            analysis.FitScore(
                "demo",
                1,
                -10.0,
                Path("one.joblib"),
                step_accuracy=np.array([0.4, 0.5]),
                overall_accuracy=0.45,
            ),
            analysis.FitScore(
                "demo",
                2,
                -12.0,
                Path("two.joblib"),
                step_accuracy=np.array([0.6, 0.7]),
                overall_accuracy=0.65,
            ),
        ]

        summary = ablation.summarize_model_dataset(
            "none", "demo", ranked, selected
        )

        self.assertEqual(summary.selected_count, 2)
        self.assertEqual(summary.best_log_likelihood, -10.0)
        self.assertEqual(summary.n_parameters, 2)
        self.assertEqual(summary.n_predictions, 100)
        self.assertAlmostEqual(summary.accuracy_mean, 0.55)
        self.assertAlmostEqual(summary.accuracy_std, 0.10)

    def test_delta_bic_is_dataset_specific(self) -> None:
        rows = [
            ablation.ModelDatasetSummary("a", "x", 1, -1.0, 10, 1, 20.0, 0.2, 0.0),
            ablation.ModelDatasetSummary("b", "x", 1, -1.0, 10, 1, 23.0, 0.2, 0.0),
            ablation.ModelDatasetSummary("a", "y", 1, -1.0, 10, 1, 40.0, 0.2, 0.0),
            ablation.ModelDatasetSummary("b", "y", 1, -1.0, 10, 1, 35.0, 0.2, 0.0),
        ]

        updated = ablation.add_delta_bic(rows, ("x", "y"))

        self.assertEqual([item.delta_bic for item in updated], [0.0, 3.0, 5.0, 0.0])


if __name__ == "__main__":
    unittest.main()
