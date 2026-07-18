from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.descriptive.plot_exploration_single_separate_comparison import stability_metrics
from scripts.descriptive.plot_exploration_multiseed_analysis import (
    FitScore,
    compensation_arrays,
    compare_uncertainty_shapes,
    compute_seed_mean_uncertainty,
    compute_seed_sigma_contrasts,
    detect_high_quality_count,
    decision_uncertainty_shape,
    display_parameters_for_update_mode,
    discover_result_paths,
    parameter_mean_std,
    parse_top_counts,
    prediction_accuracy_mean_std,
    ranked_log_likelihoods,
    select_top_scores,
    uncertainty_mean_std,
    validate_score_update_mode,
    log_log_relationship,
    load_fit_rank,
)


class ExplorationMultiseedAnalysisPlotTests(unittest.TestCase):
    def test_ranked_log_likelihoods_are_descending(self) -> None:
        scores = [
            FitScore("demo", 1, -8.0, Path("a.joblib")),
            FitScore("demo", 2, -3.0, Path("b.joblib")),
            FitScore("demo", 3, -5.0, Path("c.joblib")),
        ]

        ranked = ranked_log_likelihoods(scores)

        np.testing.assert_array_equal(ranked, np.array([-3.0, -5.0, -8.0]))

    def test_high_quality_count_uses_robust_likelihood_gap(self) -> None:
        scores = [
            FitScore("demo", seed, ll, Path(f"{seed}.joblib"))
            for seed, ll in enumerate((-1.0, -1.1, -1.2, -8.0, -8.1), start=1)
        ]

        count, max_gap, threshold, significant = detect_high_quality_count(scores)

        self.assertEqual(count, 3)
        self.assertAlmostEqual(max_gap, 6.8)
        self.assertLess(threshold, max_gap)
        self.assertTrue(significant)

    def test_high_quality_count_keeps_all_without_outlier_gap(self) -> None:
        scores = [
            FitScore("demo", seed, -float(seed), Path(f"{seed}.joblib"))
            for seed in range(1, 6)
        ]

        count, _, _, significant = detect_high_quality_count(scores)

        self.assertEqual(count, 5)
        self.assertFalse(significant)

    def test_discovery_requires_expected_result_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "demo"
            dataset_dir.mkdir()
            (dataset_dir / "first.joblib").touch()

            discovered = discover_result_paths(temp_dir, ("demo",), expected_count=1)
            self.assertEqual(discovered["demo"], [dataset_dir / "first.joblib"])

            with self.assertRaisesRegex(ValueError, "Expected 2"):
                discover_result_paths(temp_dir, ("demo",), expected_count=2)

    def test_top_selection_and_parameter_summary(self) -> None:
        scores = [
            FitScore("demo", 1, -8.0, Path("a.joblib"), {"a": 1.0, "b": 3.0}),
            FitScore("demo", 2, -3.0, Path("b.joblib"), {"a": 3.0, "b": 7.0}),
            FitScore("demo", 3, -5.0, Path("c.joblib"), {"a": 5.0, "b": 11.0}),
        ]

        selected = select_top_scores(scores, 2)
        means, stds = parameter_mean_std(selected, ("a", "b"))

        self.assertEqual([score.fit_seed for score in selected], [2, 3])
        np.testing.assert_allclose(means, np.array([4.0, 9.0]))
        np.testing.assert_allclose(stds, np.array([1.0, 2.0]))

    def test_parse_top_counts_matches_dataset_count(self) -> None:
        self.assertEqual(parse_top_counts("195,187,98", 3), (195, 187, 98))
        with self.assertRaisesRegex(ValueError, "Expected 2"):
            parse_top_counts("195", 2)

    def test_single_parameter_display_and_mode_validation(self) -> None:
        keys, labels = display_parameters_for_update_mode("single")
        self.assertEqual(keys[:3], ("sigma_min_obs", "sigma_max_obs", "gamma_obs"))
        self.assertEqual(len(keys), len(labels))

        scores = {
            "demo": [
                FitScore("demo", 1, -1.0, Path("a.joblib"), update_mode="single"),
                FitScore("demo", 2, -2.0, Path("b.joblib"), update_mode="single"),
            ]
        }
        self.assertEqual(validate_score_update_mode(scores, "single"), "single")
        with self.assertRaisesRegex(ValueError, "Expected update_mode"):
            validate_score_update_mode(scores, "separate")

    def test_rank_loader_only_requires_likelihood_fields(self) -> None:
        result = {
            "status": "exploration_complete",
            "run": {
                "seed": 17,
                "model_spec": {
                    "update_mode": "single",
                    "normalization": "raw",
                    "enabled_biases": ("side", "switch", "class"),
                    "sigma_prior_mode": "fixed",
                    "sigma_prior_value": 5.0,
                    "observation_mode": "expected",
                },
            },
            "exploration": {"ll": -12.5},
        }
        with patch(
            "scripts.descriptive.plot_exploration_multiseed_analysis.load_fit_result",
            return_value=result,
        ):
            score = load_fit_rank(("demo", Path("demo.joblib")))

        self.assertEqual(score.fit_seed, 17)
        self.assertEqual(score.log_likelihood, -12.5)
        self.assertEqual(score.update_mode, "single")
        self.assertIsNone(score.params)

    def test_seed_uncertainty_averages_trials_and_nodes_by_time(self) -> None:
        first = np.vstack(
            [
                np.full(14, 1.0, dtype=np.float64),
                np.full(14, 3.0, dtype=np.float64),
            ]
        )
        second = np.full((1, 14), 5.0, dtype=np.float64)

        curve = compute_seed_mean_uncertainty(
            [{"sigma_traj": first}, {"sigma_traj": second}],
            sigma_prior=7.0,
        )

        np.testing.assert_allclose(curve, np.array([7.0, 3.0, 3.0]))

    def test_conditioned_uncertainty_starts_after_first_fixation_update(self) -> None:
        states = np.vstack(
            [
                np.full(14, 5.0, dtype=np.float64),
                np.full(14, 4.0, dtype=np.float64),
                np.full(14, 3.0, dtype=np.float64),
            ]
        )

        curve = compute_seed_mean_uncertainty(
            [
                {
                    "sigma_traj": states,
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                    "prediction_state_offset": 1,
                }
            ],
            sigma_prior=5.0,
        )

        np.testing.assert_allclose(curve, np.array([5.0, 4.0, 3.0]))

    def test_uncertainty_summary_is_computed_across_seeds(self) -> None:
        scores = [
            FitScore(
                "demo",
                1,
                -2.0,
                Path("a.joblib"),
                mean_uncertainty=np.array([5.0, 3.0, 2.0]),
            ),
            FitScore(
                "demo",
                2,
                -3.0,
                Path("b.joblib"),
                mean_uncertainty=np.array([5.0, 5.0, 4.0]),
            ),
        ]

        means, stds = uncertainty_mean_std(scores)

        np.testing.assert_allclose(means, np.array([5.0, 4.0, 3.0]))
        np.testing.assert_allclose(stds, np.array([0.0, 1.0, 1.0]))

    def test_prediction_accuracy_summary_is_computed_across_seeds(self) -> None:
        scores = [
            FitScore(
                "demo",
                1,
                -2.0,
                Path("a.joblib"),
                step_accuracy=np.array([0.5, 0.75]),
                overall_accuracy=0.6,
            ),
            FitScore(
                "demo",
                2,
                -3.0,
                Path("b.joblib"),
                step_accuracy=np.array([0.7, 0.25]),
                overall_accuracy=0.8,
            ),
        ]

        step_means, step_stds, overall_mean, overall_std = prediction_accuracy_mean_std(scores)

        np.testing.assert_allclose(step_means, np.array([0.6, 0.5]))
        np.testing.assert_allclose(step_stds, np.array([0.1, 0.25]))
        self.assertAlmostEqual(overall_mean, 0.7)
        self.assertAlmostEqual(overall_std, 0.1)

    def test_sigma_contrast_uses_only_prediction_states(self) -> None:
        first_state = np.arange(14, dtype=np.float64)
        later_state = 2.0 * first_state
        unused_final_state = 100.0 * first_state
        contrasts = compute_seed_sigma_contrasts(
            [
                {
                    "sigma_traj": np.full((1, 14), 999.0),
                    "fix_prob_seq": [],
                },
                {
                    "sigma_traj": np.vstack(
                        [first_state, later_state, unused_final_state]
                    ),
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                }
            ]
        )

        expected_init = float(np.std(first_state))
        expected_later = float(np.std(later_state))
        expected_all = float(np.sqrt((expected_init**2 + expected_later**2) / 2.0))
        np.testing.assert_allclose(
            contrasts,
            np.array([expected_all, expected_init, expected_later]),
        )

    def test_conditioned_sigma_contrast_skips_pre_first_fixation_state(self) -> None:
        prior = 100.0 * np.arange(14, dtype=np.float64)
        second_prediction = np.arange(14, dtype=np.float64)
        third_prediction = 2.0 * second_prediction

        contrasts = compute_seed_sigma_contrasts(
            [
                {
                    "sigma_traj": np.vstack([prior, second_prediction, third_prediction]),
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                    "prediction_state_offset": 1,
                }
            ]
        )

        expected_initial = float(np.std(second_prediction))
        expected_later = float(np.std(third_prediction))
        expected_all = float(
            np.sqrt((expected_initial**2 + expected_later**2) / 2.0)
        )
        np.testing.assert_allclose(
            contrasts,
            np.array([expected_all, expected_initial, expected_later]),
        )

    def test_compensation_arrays_and_log_log_relationship(self) -> None:
        scores = [
            FitScore(
                "demo",
                1,
                -10.0,
                Path("a.joblib"),
                params={"beta_u": 8.0},
                sigma_contrast=0.5,
            ),
            FitScore(
                "demo",
                2,
                -12.0,
                Path("b.joblib"),
                params={"beta_u": 4.0},
                sigma_contrast=1.0,
            ),
            FitScore(
                "demo",
                3,
                -11.0,
                Path("c.joblib"),
                params={"beta_u": 2.0},
                sigma_contrast=2.0,
            ),
        ]

        contrasts, betas, delta_nll, effective = compensation_arrays(scores)
        rho, slope, _ = log_log_relationship(contrasts, betas)

        np.testing.assert_allclose(delta_nll, np.array([0.0, 2.0, 1.0]))
        np.testing.assert_allclose(effective, np.full(3, 4.0))
        self.assertAlmostEqual(rho, -1.0)
        self.assertAlmostEqual(slope, -1.0)

    def test_model_comparison_stability_metrics(self) -> None:
        scores = [
            FitScore(
                "demo",
                seed,
                -float(seed),
                Path(f"{seed}.joblib"),
                params={"beta_u": beta_u},
                sigma_contrast=contrast,
            )
            for seed, beta_u, contrast in (
                (1, 8.0, 0.5),
                (2, 4.0, 1.0),
                (3, 2.0, 2.0),
            )
        ]

        cvs, rho, slope = stability_metrics(scores, 3)

        self.assertGreater(cvs[0], 0.0)
        self.assertGreater(cvs[1], 0.0)
        self.assertAlmostEqual(cvs[2], 0.0)
        self.assertAlmostEqual(rho, -1.0)
        self.assertAlmostEqual(slope, -1.0)

    def test_uncertainty_shape_comparison_removes_global_scale(self) -> None:
        reference = np.array([1.0, -1.0, 2.0, -2.0])
        vector = 2.0 * reference
        reference_curve = np.array([1.0, 0.8, 0.6])

        cosine, aligned_nrmse, temporal_nrmse, effective_error = (
            compare_uncertainty_shapes(
                vector,
                reference_curve,
                beta_u=3.0,
                reference_vector=reference,
                reference_curve=reference_curve,
                reference_beta_u=6.0,
            )
        )

        self.assertAlmostEqual(cosine, 1.0)
        self.assertAlmostEqual(aligned_nrmse, 0.0)
        self.assertAlmostEqual(temporal_nrmse, 0.0)
        self.assertAlmostEqual(effective_error, 0.0)

    def test_decision_uncertainty_shape_aligns_states_and_normalizes_time(self) -> None:
        first = np.vstack(
            [
                np.arange(14, dtype=np.float64) + 10.0,
                0.5 * np.arange(14, dtype=np.float64) + 5.0,
            ]
        )
        unused = np.full((1, 14), 999.0)

        vector, curve = decision_uncertainty_shape(
            [
                {
                    "sigma_traj": np.vstack([first, unused]),
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                }
            ]
        )

        expected_vector = np.concatenate(
            [row - np.mean(row) for row in first]
        )
        np.testing.assert_allclose(vector, expected_vector)
        np.testing.assert_allclose(curve, np.array([1.0, np.mean(first[1]) / np.mean(first[0])]))


if __name__ == "__main__":
    unittest.main()
