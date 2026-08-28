from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import joblib

from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis_module
from scripts.descriptive.core.plot_exploration_multiseed_analysis import (
    FitScore,
    compensation_arrays,
    compare_uncertainty_shapes,
    compute_seed_mean_uncertainty,
    compute_seed_sigma_contrasts,
    detect_high_quality_count,
    decision_uncertainty_shape,
    decision_lookahead_signal_shape,
    display_parameters_for_update_mode,
    discover_result_paths,
    first_predicted_fixation,
    parameter_boundary_hit_rates,
    parameter_mean_std,
    parse_expected_counts,
    parse_top_counts,
    prediction_accuracy_mean_std,
    prediction_segment_mean_std,
    prediction_segment_metrics,
    ranked_log_likelihoods,
    resolve_top_count_mapping,
    select_top_scores,
    set_actual_fixation_ticks,
    uncertainty_mean_std,
    validate_score_update_mode,
    log_log_relationship,
    load_catalog_rank_scores,
    load_fit_rank,
)


def stability_metrics(scores: list[FitScore], count: int) -> tuple[np.ndarray, float, float]:
    selected = select_top_scores(scores, count)
    contrasts, beta_magnitudes, _, effective_scale = compensation_arrays(selected)
    arrays = (beta_magnitudes, contrasts, effective_scale)
    cvs = np.asarray(
        [
            0.0 if float(np.mean(values)) == 0.0 else float(np.std(values) / np.mean(values))
            for values in arrays
        ],
        dtype=np.float64,
    )
    if len(selected) < 2:
        return cvs, np.nan, np.nan
    rho, slope, _ = log_log_relationship(contrasts, beta_magnitudes)
    return cvs, rho, slope
from uncertainty.model.descriptive.fitting import get_default_explore_params
from uncertainty.model.descriptive.generative import focal_lookahead_q_values
from uncertainty.model.descriptive.params import EXPLORE_FIXED_PARAMS, normalize_model_spec
from uncertainty.task import build_geometry


class ExplorationMultiseedAnalysisPlotTests(unittest.TestCase):
    def test_catalog_rank_loader_preserves_deleted_fit_ranks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            exploration_root = Path(tmpdir)
            result_dir = exploration_root / "experiment" / "data" / "model"
            result_dir.mkdir(parents=True)
            catalog = {
                "schema_version": 1,
                "experiment": "experiment",
                "models": {
                    "model": {
                        "datasets": {
                            "demo": {
                                "records": [
                                    {
                                        "fit_seed": 7,
                                        "log_likelihood": -12.5,
                                        "relative_path": "data/model/demo/deleted.joblib",
                                        "params": {"beta_u": 1.0},
                                        "optimizer_param_keys": ("beta_u",),
                                        "optimizer_bounds": {"beta_u": (-200.0, 200.0)},
                                        "model_spec": {},
                                    }
                                ]
                            }
                        }
                    }
                },
            }
            joblib.dump(catalog, result_dir.parent / "fit_catalog.joblib")
            with patch.object(
                analysis_module,
                "EXPLORATION_DIR",
                exploration_root,
            ):
                loaded = load_catalog_rank_scores(result_dir, ("demo",))

        self.assertIsNotNone(loaded)
        score = loaded["demo"][0]
        self.assertEqual(score.fit_seed, 7)
        self.assertEqual(score.log_likelihood, -12.5)
        self.assertEqual(
            score.path,
            exploration_root / "experiment/data/model/demo/deleted.joblib",
        )

    def test_parse_expected_counts_supports_unequal_dataset_sizes(self) -> None:
        datasets = ("Yaya_mask", "Xixi")
        self.assertEqual(
            parse_expected_counts("Xixi=400,Yaya_mask=80", datasets, 200),
            {"Yaya_mask": 80, "Xixi": 400},
        )

    def test_boundary_hits_use_bounds_saved_with_each_fit(self) -> None:
        bounds = {"gamma_obs": (0.01, 5.0)}
        scores = [
            FitScore(
                "demo",
                1,
                -1.0,
                Path("a.joblib"),
                params={"gamma_obs": 0.01},
                optimizer_param_keys=("gamma_obs",),
                optimizer_bounds=bounds,
            ),
            FitScore(
                "demo",
                2,
                -1.1,
                Path("b.joblib"),
                params={"gamma_obs": 2.5},
                optimizer_param_keys=("gamma_obs",),
                optimizer_bounds=bounds,
            ),
        ]

        keys, rates = parameter_boundary_hit_rates(scores, relative_tolerance=0.01)

        self.assertEqual(keys, ("gamma_obs",))
        np.testing.assert_allclose(rates, np.array([0.5]))

    def test_vectorized_lookahead_signal_matches_generative_values(self) -> None:
        geom = build_geometry()
        spec = normalize_model_spec(
            {
                "update_mode": "single",
                "normalization": "raw",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "forgetting": True,
                "exploration_policy": "lookahead_focal",
            }
        )
        params = {
            **EXPLORE_FIXED_PARAMS,
            **get_default_explore_params(spec),
            "retention": 0.65,
        }
        mu = np.vstack(
            [
                np.linspace(2.0, 5.0, 14),
                np.linspace(5.5, 1.5, 14),
            ]
        )
        sigma = np.vstack(
            [
                np.linspace(0.8, 2.2, 14),
                np.linspace(2.4, 0.7, 14),
            ]
        )
        belief_trajs = [
            {
                "mu_traj": mu,
                "sigma_traj": sigma,
                "fix_prob_seq": [np.full(14, 1.0 / 14.0)] * 2,
                "prediction_state_offset": 0,
            }
        ]
        vectorized = decision_lookahead_signal_shape(
            belief_trajs, params, spec, geom
        ).reshape(2, 14)
        expected = np.vstack(
            [
                (q := focal_lookahead_q_values(mu[idx], sigma[idx], geom, params, spec))
                - np.mean(q)
                for idx in range(2)
            ]
        )
        np.testing.assert_allclose(vectorized, expected, atol=1e-12, rtol=1e-12)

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

    def test_high_quality_count_uses_first_significant_gap(self) -> None:
        scores = [
            FitScore("demo", seed, ll, Path(f"{seed}.joblib"))
            for seed, ll in enumerate(
                (-1.0, -1.1, -1.2, -5.0, -5.1, -20.0), start=1
            )
        ]

        count, selected_gap, threshold, significant = detect_high_quality_count(scores)

        self.assertEqual(count, 3)
        self.assertAlmostEqual(selected_gap, 3.8)
        self.assertLess(threshold, selected_gap)
        self.assertTrue(significant)

    def test_high_quality_count_ignores_numerical_scale_gaps(self) -> None:
        scores = [
            FitScore("demo", seed, ll, Path(f"{seed}.joblib"))
            for seed, ll in enumerate((-1.0, -1.00001, -1.00003, -1.001), start=1)
        ]

        count, _, threshold, significant = detect_high_quality_count(scores)

        self.assertEqual(count, 4)
        self.assertEqual(threshold, 2.0)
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

    def test_auto_top_count_mapping_supports_four_datasets(self) -> None:
        datasets = ("a", "b", "c", "d")
        scores = {
            dataset: [
                FitScore(dataset, 1, -1.0, Path(f"{dataset}_1.joblib")),
                FitScore(dataset, 2, -1.1, Path(f"{dataset}_2.joblib")),
                FitScore(dataset, 3, -8.0, Path(f"{dataset}_3.joblib")),
                FitScore(dataset, 4, -8.1, Path(f"{dataset}_4.joblib")),
                FitScore(dataset, 5, -8.2, Path(f"{dataset}_5.joblib")),
            ]
            for dataset in datasets
        }

        self.assertEqual(
            resolve_top_count_mapping("auto", scores, datasets),
            {dataset: 2 for dataset in datasets},
        )
        self.assertEqual(
            resolve_top_count_mapping("1,2,3,2", scores, datasets),
            {"a": 1, "b": 2, "c": 3, "d": 2},
        )

    def test_single_parameter_display_and_mode_validation(self) -> None:
        keys, labels = display_parameters_for_update_mode("single")
        self.assertEqual(keys[:3], ("sigma_min_obs", "sigma_max_obs", "gamma_obs"))
        self.assertEqual(len(keys), len(labels))

        lookahead_keys, lookahead_labels = display_parameters_for_update_mode(
            "single", exploration_policy="lookahead_focal"
        )
        self.assertIn("beta_q", lookahead_keys)
        self.assertNotIn("beta_v", lookahead_keys)
        self.assertNotIn("beta_u", lookahead_keys)
        self.assertEqual(len(lookahead_keys), len(lookahead_labels))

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
            "scripts.descriptive.core.plot_exploration_multiseed_analysis.load_fit_result",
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

        np.testing.assert_allclose(curve, np.array([7.0, 3.0]))

        curve_with_center = compute_seed_mean_uncertainty(
            [{"sigma_traj": first}, {"sigma_traj": second}],
            sigma_prior=7.0,
            include_initialization_state=True,
        )
        np.testing.assert_allclose(curve_with_center, np.array([7.0, 3.0, 3.0]))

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

    def test_uncertainty_includes_every_completed_fixation_update(self) -> None:
        states = np.vstack(
            [
                np.full(14, 5.0, dtype=np.float64),
                np.full(14, 4.0, dtype=np.float64),
                np.full(14, 1.0, dtype=np.float64),
            ]
        )

        curve = compute_seed_mean_uncertainty(
            [
                {
                    "sigma_traj": states,
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                    "prediction_state_offset": 0,
                }
            ],
            sigma_prior=5.0,
        )

        np.testing.assert_allclose(curve, np.array([5.0, 4.0, 1.0]))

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

    def test_first_predicted_fixation_requires_consistent_alignment(self) -> None:
        conditioned = [
            FitScore(
                "demo",
                seed,
                -float(seed),
                Path(f"{seed}.joblib"),
                first_predicted_fixation=2,
            )
            for seed in (1, 2)
        ]

        self.assertEqual(first_predicted_fixation(conditioned), 2)
        with self.assertRaisesRegex(ValueError, "must share"):
            first_predicted_fixation(
                [conditioned[0], FitScore("demo", 3, -3.0, Path("3.joblib"))]
            )

    def test_prediction_segments_use_actual_fixation_numbers(self) -> None:
        predicted_first = FitScore(
            "demo",
            1,
            -2.0,
            Path("predict.joblib"),
            step_correct_counts=np.array([1, 3]),
            step_total_counts=np.array([2, 4]),
            step_nll_sum=np.array([1.0, 2.0]),
            first_predicted_fixation=1,
        )
        conditioned_first = FitScore(
            "demo",
            1,
            -2.0,
            Path("condition.joblib"),
            step_correct_counts=np.array([1, 3]),
            step_total_counts=np.array([2, 4]),
            step_nll_sum=np.array([1.0, 2.0]),
            first_predicted_fixation=2,
        )

        self.assertEqual(
            prediction_segment_metrics(
                predicted_first, min_actual_fixation=1, max_actual_fixation=1
            ),
            (0.5, 0.5, 2),
        )
        self.assertEqual(
            prediction_segment_metrics(predicted_first, min_actual_fixation=2),
            (0.75, 0.5, 4),
        )
        self.assertEqual(
            prediction_segment_metrics(conditioned_first, min_actual_fixation=2),
            (4.0 / 6.0, 0.5, 6),
        )

    def test_prediction_segment_summary_checks_counts(self) -> None:
        scores = [
            FitScore(
                "demo",
                seed,
                -2.0,
                Path(f"{seed}.joblib"),
                step_correct_counts=np.array([correct]),
                step_total_counts=np.array([4]),
                step_nll_sum=np.array([nll]),
                first_predicted_fixation=2,
            )
            for seed, correct, nll in ((1, 2, 2.0), (2, 4, 1.0))
        ]

        summary = prediction_segment_mean_std(scores, min_actual_fixation=2)

        np.testing.assert_allclose(summary[:4], (0.75, 0.25, 0.375, 0.125))
        self.assertEqual(summary[4], 4)

    def test_actual_fixation_ticks_keep_conditioned_start_visible(self) -> None:
        fig, ax = plt.subplots()
        try:
            positions = np.arange(2, 27, dtype=np.int64)
            set_actual_fixation_ticks(ax, positions, required=(2,))

            self.assertIn(2.0, ax.get_xticks())
            self.assertLess(ax.get_xlim()[0], 2.0)
        finally:
            plt.close(fig)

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

    def test_model_comparison_stability_supports_single_fit_basin(self) -> None:
        score = FitScore(
            "demo",
            1,
            -1.0,
            Path("one.joblib"),
            params={"beta_u": 2.0},
            sigma_contrast=3.0,
        )

        cvs, rho, slope = stability_metrics([score], 1)

        np.testing.assert_array_equal(cvs, np.zeros(3, dtype=np.float64))
        self.assertTrue(np.isnan(rho))
        self.assertTrue(np.isnan(slope))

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

    def test_decision_uncertainty_shape_keeps_prior_and_all_updates_in_time_curve(self) -> None:
        initial_decision = np.arange(14, dtype=np.float64) + 10.0
        first_update = 0.5 * np.arange(14, dtype=np.float64) + 5.0
        second_update = 0.25 * np.arange(14, dtype=np.float64) + 2.0

        vector, curve = decision_uncertainty_shape(
            [
                {
                    "sigma_traj": np.vstack(
                        [initial_decision, first_update, second_update]
                    ),
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                }
            ],
            sigma_prior=20.0,
        )

        expected_vector = np.concatenate(
            [
                initial_decision - np.mean(initial_decision),
                first_update - np.mean(first_update),
            ]
        )
        expected_curve = np.array(
            [
                1.0,
                np.mean(first_update) / 20.0,
                np.mean(second_update) / 20.0,
            ]
        )
        np.testing.assert_allclose(vector, expected_vector)
        np.testing.assert_allclose(curve, expected_curve)

        _, curve_with_center = decision_uncertainty_shape(
            [
                {
                    "sigma_traj": np.vstack(
                        [initial_decision, first_update, second_update]
                    ),
                    "fix_prob_seq": [np.zeros(14), np.zeros(14)],
                }
            ],
            sigma_prior=20.0,
            include_initialization_state=True,
        )
        np.testing.assert_allclose(
            curve_with_center,
            np.array(
                [
                    1.0,
                    np.mean(initial_decision) / 20.0,
                    np.mean(first_update) / 20.0,
                    np.mean(second_update) / 20.0,
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
