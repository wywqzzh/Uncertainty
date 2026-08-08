from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.descriptive import fit_bias_selection as script
from scripts.descriptive import plot_bias_selection as plot_script
from uncertainty.analysis.bias_selection import (
    aggregate_scores,
    bic_from_nll,
    bic_shapley_contributions,
    choose_parsimonious_structure,
    leading_basin_count,
    likelihood_cpd,
    mean_pairwise_bic_interactions,
)
from uncertainty.model.descriptive.fitting import (
    get_default_explore_params,
    get_explore_keys,
    negll_exploration,
)
from uncertainty.model.descriptive.generative import (
    build_exploration_bias_vector,
    center_choice_feature,
    fixation_prob,
    run_trials_forward,
    softmax,
)
from uncertainty.model.descriptive.params import (
    EXPLORE_BOUNDS_BASE,
    model_spec_suffix,
    normalize_model_spec,
)
from uncertainty.model.primitives import sigma_min_max_to_log_fraction
from uncertainty.task import build_geometry, build_signed_tree_distance_matrix


class CenteredBiasFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geom = build_geometry(1.0)

    def test_signed_tree_distance_examples(self) -> None:
        tree = build_signed_tree_distance_matrix()
        self.assertEqual(tree.shape, (15, 14))
        np.testing.assert_array_equal(tree[0], np.zeros(14))
        self.assertEqual(tree[1, 3 - 1], 1.0)
        self.assertEqual(tree[1, 7 - 1], 2.0)
        self.assertEqual(tree[3, 1 - 1], -1.0)
        self.assertEqual(tree[3, 4 - 1], -2.0)
        self.assertEqual(tree[3, 5 - 1], -4.0)
        self.assertEqual(tree[3, 3 - 1], 0.0)

    def test_all_choice_set_features_are_centered(self) -> None:
        side = self.geom["side_left_mask"] - 0.5
        switch = (
            self.geom["side_left_mask"]
            != self.geom["side_left_mask"][3 - 1]
        ).astype(np.float64) - 0.5
        class_index = self.geom["position_class_index"]
        class_features = np.column_stack(
            [
                (class_index == class_id).astype(np.float64)
                for class_id in range(3)
            ]
        )
        class_features -= np.mean(class_features, axis=0, keepdims=True)
        tree = center_choice_feature(self.geom["signed_tree_distance"][3])
        distance = center_choice_feature(self.geom["dist_matrix"][3, 1:15])

        self.assertAlmostEqual(float(np.mean(side)), 0.0)
        self.assertAlmostEqual(float(np.mean(switch)), 0.0)
        np.testing.assert_allclose(
            np.mean(class_features, axis=0),
            np.zeros(3),
            atol=1e-15,
        )
        self.assertAlmostEqual(float(np.mean(tree)), 0.0)
        self.assertAlmostEqual(float(np.mean(distance)), 0.0)

    def test_centered_biases_preserve_legacy_softmax_probabilities(self) -> None:
        current = 3
        beta_side = 0.7
        beta_switch = -0.4
        beta_class = np.array([1.2, -0.3, 0.8], dtype=np.float64)
        side = self.geom["side_left_mask"]
        classes = self.geom["position_class_index"]
        legacy = (
            beta_side * side
            + beta_switch * (side != side[current - 1]).astype(np.float64)
            + np.where(classes < 3, beta_class[np.minimum(classes, 2)], 0.0)
        )
        centered = build_exploration_bias_vector(
            current,
            side,
            classes,
            beta_side,
            beta_switch,
            *beta_class,
            {"enabled_biases": ("side", "switch", "class")},
        )
        np.testing.assert_allclose(softmax(centered), softmax(legacy), atol=1e-15)
        np.testing.assert_allclose(
            centered - legacy,
            np.full(14, centered[0] - legacy[0]),
            atol=1e-15,
        )

    def test_centered_distance_preserves_direct_model_probabilities(self) -> None:
        mu = np.linspace(1.0, 6.0, 14, dtype=np.float64)
        sigma = np.linspace(0.4, 2.0, 14, dtype=np.float64)
        current = 4
        params = {
            "beta_v": 0.8,
            "beta_u": 1.7,
            "beta_d": 0.6,
            "beta_side": -0.2,
            "beta_switch": 0.3,
            "beta_class1": 0.1,
            "beta_class2": -0.5,
            "beta_class3": 0.9,
        }
        actual = fixation_prob(
            mu,
            sigma,
            current,
            self.geom["dist_matrix"],
            self.geom["side_left_mask"],
            self.geom["position_class_index"],
            **params,
            model_spec={"normalization": "raw", "enabled_biases": ("side", "switch", "class")},
        )
        side = self.geom["side_left_mask"]
        classes = self.geom["position_class_index"]
        distance = self.geom["dist_matrix"][current, 1:15]
        legacy_logits = (
            params["beta_v"] * mu
            + params["beta_u"] * sigma
            - params["beta_d"] * distance
            + params["beta_side"] * side
            + params["beta_switch"] * (side != side[current - 1]).astype(np.float64)
            + params["beta_class1"] * (classes == 0)
            + params["beta_class2"] * (classes == 1)
            + params["beta_class3"] * (classes == 2)
        )
        np.testing.assert_allclose(actual, softmax(legacy_logits), atol=1e-14)


class BiasSelectionRegistryTests(unittest.TestCase):
    def test_profile_only_requires_a_profile_grid(self) -> None:
        with self.assertRaisesRegex(ValueError, "profile-grid-size >= 3"):
            plot_script.main(["--profile-only"])

    def test_core_evidence_registry_contains_required_nested_models(self) -> None:
        model_ids = {
            structure.model_id for structure in plot_script._core_evidence_structures()
        }
        self.assertEqual(len(model_ids), 6)
        self.assertIn("s1-w1-c1-t1-d1", model_ids)
        self.assertIn("s1-w1-c1-t1-d0", model_ids)

    def test_plot_only_modes_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            plot_script.main(
                [
                    "--profile-only",
                    "--profile-grid-size",
                    "3",
                    "--core-summary-only",
                ]
            )

    def test_registry_contains_32_unique_structures(self) -> None:
        self.assertEqual(len(script.STRUCTURES), 32)
        self.assertEqual(len(script.STRUCTURE_BY_ID), 32)
        self.assertIn("s1-w1-c1-t0-d1", script.STRUCTURE_BY_ID)
        self.assertIn("s0-w0-c0-t1-d0", script.STRUCTURE_BY_ID)
        self.assertEqual(
            script._paired_model_ids({"s1-w0-c1-t1-d1"}),
            {
                "s1-w0-c1-t0-d0",
                "s1-w0-c1-t0-d1",
                "s1-w0-c1-t1-d0",
                "s1-w0-c1-t1-d1",
            },
        )

    def test_tree_and_distance_switches_change_keys_bounds_and_suffix(self) -> None:
        self.assertNotIn("use_distance", normalize_model_spec({}))
        spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 5.0,
                "fixed_beta_u": 70.0,
                "forgetting": True,
                "enabled_biases": ("tree",),
                "use_distance": False,
            }
        )
        keys = get_explore_keys(spec)
        defaults = get_default_explore_params(spec)
        self.assertIn("beta_tree", keys)
        self.assertNotIn("beta_d", keys)
        self.assertIn("beta_tree", defaults)
        self.assertNotIn("beta_d", defaults)
        self.assertEqual(EXPLORE_BOUNDS_BASE["beta_tree"], (-3.0, 3.0))
        self.assertTrue(model_spec_suffix(spec).endswith("_nodist"))
        with self.assertRaisesRegex(ValueError, "use_distance must be boolean"):
            normalize_model_spec({"use_distance": "false"})

    def test_fixed_candidate_parameter_counts_match_formula(self) -> None:
        expected_minimum = 7
        expected_current = 13
        expected_full = 14
        empty = script.STRUCTURE_BY_ID["s0-w0-c0-t0-d0"].model_spec()
        current = script.STRUCTURE_BY_ID["s1-w1-c1-t0-d1"].model_spec()
        full = script.STRUCTURE_BY_ID["s1-w1-c1-t1-d1"].model_spec()
        self.assertEqual(len(get_explore_keys(empty)), expected_minimum)
        self.assertEqual(len(get_explore_keys(current)), expected_current)
        self.assertEqual(len(get_explore_keys(full)), expected_full)

    def test_task_paths_are_unique_and_baseline_is_read_only_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            (data_dir / "Xixi_new_clean.joblib").touch()
            tasks = script.build_tasks(
                script.STRUCTURES,
                ("Xixi_new",),
                data_dir,
                (123, 456),
            )
        self.assertEqual(len(tasks), 64)
        self.assertEqual(len({task.result_path for task in tasks}), 64)
        baseline = [
            task
            for task in tasks
            if task.model_spec == script.STRUCTURE_BY_ID[script.BASELINE_MODEL_ID].model_spec()
        ]
        self.assertEqual(len(baseline), 2)
        self.assertTrue(all("bias_selection" not in str(task.result_path) for task in baseline))
        self.assertTrue(all("__" not in task.result_path.name for task in tasks))

    def test_memory_capacity_uses_registered_safety_formula(self) -> None:
        with patch.object(script, "mem_available_gib", return_value=500.0):
            required, available = script.validate_memory_capacity(1.0, 150)
        self.assertEqual(required, 207.5)
        self.assertEqual(available, 500.0)
        with patch.object(script, "mem_available_gib", return_value=100.0):
            with self.assertRaisesRegex(RuntimeError, "Memory safety check failed"):
                script.validate_memory_capacity(1.0, 150)

    def test_pending_tasks_do_not_reload_prevalidated_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            existing_path = root / "existing.joblib"
            unchecked_path = root / "unchecked.joblib"
            missing_path = root / "missing.joblib"
            existing_path.touch()
            unchecked_path.touch()
            spec = script.STRUCTURES[0].model_spec()
            tasks = [
                script.multiseed.FitTask(
                    dataset="Xixi_new",
                    joblib_path=root / "Xixi_new_clean.joblib",
                    fit_seed=seed,
                    result_path=path,
                    model_spec=spec,
                )
                for path, seed in (
                    (existing_path, 1),
                    (unchecked_path, 2),
                    (missing_path, 3),
                )
            ]
            with patch.object(
                script.multiseed,
                "invalid_result_tasks",
                return_value=[tasks[1]],
            ) as validate:
                pending = script.pending_result_tasks(
                    tasks,
                    skip_existing=True,
                    workers=8,
                    prevalidated_paths={existing_path},
                )

        validate.assert_called_once_with([tasks[1]], 8)
        self.assertEqual(pending, [tasks[1], tasks[2]])

    def test_python_numba_nll_matches_for_all_32_structures(self) -> None:
        log_min = float(np.log(0.2))
        sigma_max_frac = sigma_min_max_to_log_fraction(0.2, 2.5, 30.0)[1]
        trial = {
            "trial_id": 1,
            "node_rewards": np.linspace(1.0, 6.0, 14),
            "fixation_seq": [1, 3, 4, 9],
            "chosen_path": (1, 4, 9),
        }
        geom = build_geometry(1.0)
        for structure in script.STRUCTURES:
            with self.subTest(model_id=structure.model_id):
                spec = structure.model_spec()
                params = get_default_explore_params(spec)
                params.update(
                    {
                        "mu_prior": 3.5,
                        "log_sigma_min_obs_init": log_min,
                        "sigma_max_frac_obs_init": sigma_max_frac,
                        "log_sigma_min_obs_explore": log_min,
                        "sigma_max_frac_obs_explore": sigma_max_frac,
                        "gamma_obs": 1.5,
                        "beta_v": 0.4,
                        "beta_tree": 0.7,
                    }
                )
                trajectory = run_trials_forward(params, [trial], geom, spec)[0]
                replay_nll = -sum(
                    np.log(prob[fixation - 1])
                    for prob, fixation in zip(
                        trajectory["fix_prob_seq"],
                        trial["fixation_seq"],
                        strict=True,
                    )
                )
                nll = negll_exploration(params, [trial], geom, spec)
                self.assertTrue(np.isfinite(nll))
                self.assertGreater(nll, 0.0)
                self.assertAlmostEqual(nll, replay_nll, places=11)


class BiasSelectionStatisticsTests(unittest.TestCase):
    def test_likelihood_cpd_is_relative_reduced_nll_improvement(self) -> None:
        self.assertAlmostEqual(likelihood_cpd(80.0, 100.0), 0.2)
        self.assertAlmostEqual(likelihood_cpd(110.0, 100.0), -0.1)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            likelihood_cpd(10.0, 0.0)

    def test_bic_and_aggregate_scores(self) -> None:
        score = bic_from_nll(12.5, 3, 100)
        self.assertAlmostEqual(score, 25.0 + 3.0 * np.log(100.0))
        aggregated = aggregate_scores(
            {
                (False,): {"a": 10.0, "b": 3.0},
                (True,): {"a": 8.0, "b": 2.0},
            },
            ("a", "b"),
        )
        self.assertEqual(aggregated, {(False,): 13.0, (True,): 10.0})

    def test_first_significant_basin_jump_is_used(self) -> None:
        count, gap, threshold, significant = leading_basin_count(
            [10.0, 10.1, 10.2, 13.0, 13.1, 30.0]
        )
        self.assertTrue(significant)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(gap, 2.8)
        self.assertGreaterEqual(threshold, 2.0)

    def test_shapley_and_interaction_recover_additive_cost_reductions(self) -> None:
        reductions = np.array([2.0, 5.0, -1.0], dtype=np.float64)
        costs = {}
        for mask in range(8):
            structure = tuple(bool(mask & (1 << idx)) for idx in range(3))
            costs[structure] = 100.0 - sum(
                reductions[idx] for idx, enabled in enumerate(structure) if enabled
            )
        np.testing.assert_allclose(
            bic_shapley_contributions(costs),
            reductions,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            mean_pairwise_bic_interactions(costs),
            np.zeros((3, 3)),
            atol=1e-14,
        )

        synergistic = dict(costs)
        for structure in synergistic:
            if structure[0] and structure[1]:
                synergistic[structure] -= 4.0
        interactions = mean_pairwise_bic_interactions(synergistic)
        self.assertAlmostEqual(interactions[0, 1], 4.0)

    def test_final_selection_uses_bic_window_then_parameter_count(self) -> None:
        selected = choose_parsimonious_structure(
            {"large": 100.0, "small": 107.0, "bad": 120.0},
            {"large": 101.0, "small": 106.0, "bad": 119.0},
            {"large": 14, "small": 12, "bad": 7},
        )
        self.assertEqual(selected, "small")

    def test_tree_only_preference_requires_both_bic_metrics_to_favor_distance(self) -> None:
        tree_only = "s0-w0-c0-t1-d0"
        tree_distance = "s0-w0-c0-t1-d1"
        selected, retained = plot_script.choose_final_model(
            {tree_only: 100.0, tree_distance: 95.0},
            {tree_only: 100.0, tree_distance: 95.0},
            {tree_only: 8, tree_distance: 9},
        )
        self.assertEqual(selected, tree_only)
        self.assertEqual(retained, {tree_only})

        selected, retained = plot_script.choose_final_model(
            {tree_only: 101.0, tree_distance: 90.0},
            {tree_only: 101.0, tree_distance: 90.0},
            {tree_only: 8, tree_distance: 9},
        )
        self.assertEqual(selected, tree_distance)
        self.assertEqual(retained, {tree_distance})

    def test_shared_seed_comparison_uses_identical_search_budget(self) -> None:
        def record(seed: int, nll: float) -> plot_script.FitRecord:
            return plot_script.FitRecord(
                path=Path(f"fit_{seed}.joblib"),
                fit_seed=seed,
                nll=nll,
                params={},
                optimizer_param_keys=(),
            )

        def metric(
            model_id: str,
            records: tuple[plot_script.FitRecord, ...],
        ) -> plot_script.ModelDatasetMetric:
            return plot_script.ModelDatasetMetric(
                model_id=model_id,
                dataset="test",
                records=records,
                selected_records=records,
                parameter_count=1,
                n_predictions=10,
                n_informative_trials=5,
                prediction_bic=0.0,
                trial_bic=0.0,
                basin_gap=0.0,
                basin_threshold=2.0,
                basin_significant=False,
            )

        candidate = metric("candidate", (record(1, 12.0), record(2, 10.0)))
        reference = metric(
            "reference",
            (record(1, 11.0), record(2, 9.0), record(3, 1.0)),
        )
        candidate_best, reference_best, count = plot_script._shared_seed_best_records(
            candidate,
            reference,
        )
        self.assertEqual(count, 2)
        self.assertEqual(candidate_best.fit_seed, 2)
        self.assertEqual(reference_best.fit_seed, 2)

    def test_diagnostic_parser_accepts_candidate_and_reference_models(self) -> None:
        args = plot_script.build_parser().parse_args(
            [
                "--diagnostic-model",
                "s0-w1-c1-t1-d1",
                "--reference-model",
                "s1-w1-c1-t1-d1",
                "--diagnostic-workers",
                "8",
            ]
        )
        self.assertEqual(args.diagnostic_model, "s0-w1-c1-t1-d1")
        self.assertEqual(args.reference_model, "s1-w1-c1-t1-d1")
        self.assertEqual(args.diagnostic_workers, 8)


if __name__ == "__main__":
    unittest.main()
