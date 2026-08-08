from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive import fit_exploration_family as family_script
from scripts.descriptive import fit_exploration_multiseed as script
from uncertainty.paths import (
    EXPLORATION_DIR,
    exploration_comparison_dir,
    exploration_data_dir,
    exploration_family_dir,
    exploration_staging_figures_dir,
)


class FitExplorationMultiseedTests(unittest.TestCase):
    def test_profile_pool_memory_gate_uses_preregistered_formula(self) -> None:
        with patch.object(script, "mem_available_gib", return_value=100.0):
            required, available = script.validate_memory_capacity(0.5, 100)
            self.assertEqual(required, 82.5)
            self.assertEqual(available, 100.0)
        with patch.object(script, "mem_available_gib", return_value=80.0):
            with self.assertRaisesRegex(RuntimeError, "Memory safety check failed"):
                script.validate_memory_capacity(0.5, 100)

    def test_default_datasets_include_xixi_new(self) -> None:
        self.assertEqual(
            script.DEFAULT_DATASETS,
            (
                "Yaya_mask",
                "eyeMovement_Yaya_20sessions",
                "Xixi",
                "Xixi_new",
            ),
        )

    def test_generate_fit_seeds_is_unique_and_reproducible(self) -> None:
        first = script.generate_fit_seeds(1234, 200)
        second = script.generate_fit_seeds(1234, 200)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 200)
        self.assertEqual(len(set(first)), 200)

    def test_parse_dataset_seed_counts_supports_unequal_budgets(self) -> None:
        datasets = ("Yaya_mask", "Xixi")
        self.assertEqual(
            script.parse_dataset_seed_counts(None, datasets, 30),
            {"Yaya_mask": 30, "Xixi": 30},
        )
        self.assertEqual(
            script.parse_dataset_seed_counts("Xixi=400,Yaya_mask=80", datasets, 30),
            {"Yaya_mask": 80, "Xixi": 400},
        )
        with self.assertRaisesRegex(ValueError, "every requested dataset"):
            script.parse_dataset_seed_counts("Yaya_mask=80", datasets, 30)

    def test_result_path_has_dataset_directory_and_single_underscores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = script.result_path_for_task(
                tmpdir,
                "data/processed/Yaya_mask_clean.joblib",
                1234,
            )
            self.assertEqual(path.parent.name, "Yaya_mask")
            self.assertNotIn("__", path.name)
            self.assertIn("fit-seed-1234", path.name)

    def test_default_model_spec_is_expected_and_fixed(self) -> None:
        spec = script.DEFAULT_MODEL_SPEC
        self.assertEqual(spec.get("observation_mode", "expected"), "expected")
        self.assertEqual(spec["update_mode"], "separate")
        self.assertEqual(spec["normalization"], "raw")
        self.assertEqual(spec["sigma_prior_mode"], "fixed")
        self.assertEqual(spec["sigma_prior_value"], 5.0)
        self.assertEqual(spec["initialization_mode"], "center_observation")
        self.assertEqual(spec["first_fixation_mode"], "predict")

    def test_single_experiment_changes_only_update_mode(self) -> None:
        separate = script.experiment_model_spec("separate")
        single = script.experiment_model_spec("single")

        self.assertEqual(single["update_mode"], "single")
        self.assertEqual(
            {key: value for key, value in single.items() if key != "update_mode"},
            {key: value for key, value in separate.items() if key != "update_mode"},
        )

    def test_single_result_path_records_update_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = script.result_path_for_task(
                tmpdir,
                "data/processed/Yaya_mask_clean.joblib",
                1234,
                script.experiment_model_spec("single"),
            )

            self.assertIn("upd-single", path.name)
            self.assertNotIn("upd-separate", path.name)

    def test_gamma_cap_result_path_records_nondefault_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = script.experiment_model_spec(
                "single",
                enabled_biases=("switch", "class", "tree"),
                fixed_gamma_obs=1.0,
                sigma_max_cap=60.0,
            )
            path = script.result_path_for_task(
                tmpdir,
                "data/processed/Yaya_mask_clean.joblib",
                1234,
                spec,
            )
            self.assertIn("gamma-1.0", path.name)
            self.assertIn("sigcap-60.0", path.name)
            self.assertNotIn("__", path.name)

    def test_conditioned_prior_result_path_records_both_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = script.experiment_model_spec("single", "prior_only", "condition")
            path = script.result_path_for_task(
                tmpdir,
                "data/processed/Yaya_mask_clean.joblib",
                1234,
                spec,
            )

            self.assertIn("init-prior-only", path.name)
            self.assertIn("first-condition", path.name)
            self.assertNotIn("__", path.name)

    def test_prior_only_rejects_stage_specific_noise(self) -> None:
        for update_mode in ("init_sigma", "separate"):
            with self.subTest(update_mode=update_mode):
                with self.assertRaisesRegex(ValueError, "requires update_mode='single'"):
                    script.experiment_model_spec(update_mode, "prior_only", "condition")

    def test_parser_accepts_validate_only(self) -> None:
        args = script.build_parser().parse_args(
            [
                "--validate-only",
                "--update-mode",
                "single",
                "--initialization-mode",
                "prior_only",
                "--first-fixation-mode",
                "condition",
            ]
        )
        self.assertTrue(args.validate_only)
        self.assertEqual(args.update_mode, "single")
        self.assertEqual(args.initialization_mode, "prior_only")
        self.assertEqual(args.first_fixation_mode, "condition")

    def test_controlled_experiment_paths_live_under_exploration_root(self) -> None:
        args = script.build_parser().parse_args([])
        self.assertEqual(
            args.output_dir,
            EXPLORATION_DIR / "01_predict_sep" / "free" / "data",
        )
        self.assertEqual(
            exploration_data_dir("04_skip_first_sep", "forget"),
            EXPLORATION_DIR / "04_skip_first_sep" / "forget" / "data",
        )
        self.assertEqual(
            exploration_staging_figures_dir("04_skip_first_sep", "forget"),
            EXPLORATION_DIR / "04_skip_first_sep" / "forget" / "figs",
        )
        self.assertEqual(
            exploration_family_dir("04_skip_first_sep"),
            EXPLORATION_DIR / "04_skip_first_sep",
        )
        self.assertEqual(
            exploration_comparison_dir("factorial"),
            EXPLORATION_DIR / "compare" / "factorial",
        )

    def test_forgetting_fixed_beta_spec_and_worker_command(self) -> None:
        spec = script.experiment_model_spec(
            "separate",
            "center_observation",
            "condition",
            forgetting=True,
            fixed_beta_u=70.0,
        )
        self.assertTrue(spec["forgetting"])
        self.assertEqual(spec["fixed_beta_u"], 70.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            task = script.FitTask(
                dataset="demo",
                joblib_path=Path(tmpdir) / "demo_clean.joblib",
                fit_seed=123,
                result_path=script.result_path_for_task(
                    tmpdir,
                    Path(tmpdir) / "demo_clean.joblib",
                    123,
                    spec,
                ),
                model_spec=spec,
            )
            command = script.worker_command(Path("runner.py"), task)
        self.assertIn("--forgetting", command)
        self.assertIn("--fixed-beta-u", command)
        self.assertIn("70.0", command)
        self.assertIn("betau-70.0_forget", task.result_path.name)
        self.assertNotIn("__", task.result_path.name)

    def test_expanded_bound_preset_is_forwarded_to_worker(self) -> None:
        spec = script.experiment_model_spec(
            "separate",
            forgetting=True,
            fixed_beta_u=70.0,
            enabled_biases="switch,class,tree",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            task = script.FitTask(
                dataset="demo",
                joblib_path=Path(tmpdir) / "demo_clean.joblib",
                fit_seed=123,
                result_path=Path(tmpdir) / "result.joblib",
                model_spec=spec,
                bound_preset="expanded_main",
            )
            command = script.worker_command(Path("runner.py"), task)

        self.assertIn("--bound-preset", command)
        self.assertIn("expanded_main", command)
        self.assertIn("--biases", command)
        self.assertIn("switch,class,tree", command)
        self.assertIn("--distance", command)

    def test_fixed_gamma_is_forwarded_and_removed_from_optimizer(self) -> None:
        spec = script.experiment_model_spec(
            "separate",
            forgetting=True,
            fixed_beta_u=70.0,
            enabled_biases="switch,class,tree",
            fixed_gamma_obs=1.0,
        )
        self.assertEqual(spec["fixed_gamma_obs"], 1.0)
        with tempfile.TemporaryDirectory() as tmpdir:
            task = script.FitTask(
                dataset="demo",
                joblib_path=Path(tmpdir) / "demo_clean.joblib",
                fit_seed=123,
                result_path=script.result_path_for_task(
                    tmpdir,
                    Path(tmpdir) / "demo_clean.joblib",
                    123,
                    spec,
                ),
                model_spec=spec,
                bound_preset="expanded_main",
            )
            command = script.worker_command(Path("runner.py"), task)

        self.assertIn("--fixed-gamma-obs", command)
        self.assertIn("1.0", command)
        self.assertIn("_gamma-1.0_", task.result_path.name)

    def test_expanded_bound_task_rejects_result_without_saved_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_path = Path(tmpdir) / "demo_clean.joblib"
            result_path = Path(tmpdir) / "result.joblib"
            source_path.touch()
            spec = script.experiment_model_spec(
                "separate",
                forgetting=True,
                fixed_beta_u=70.0,
                enabled_biases="switch,class,tree",
            )
            task = script.FitTask(
                dataset="demo",
                joblib_path=source_path,
                fit_seed=123,
                result_path=result_path,
                model_spec=spec,
                bound_preset="expanded_main",
            )
            payload = {
                "status": "exploration_complete",
                "dataset": {
                    "source_path": str(source_path),
                    "n_trials": 1,
                    "n_exploration_predictions": 1,
                },
                "run": {
                    "seed": 123,
                    "n_restarts": 1,
                    "n_global_restarts": 1,
                    "global_restart_workers": 1,
                    "n_jobs": 1,
                    "model_spec": spec,
                },
                "exploration": {
                    "ll": -1.0,
                    "optimizer_runs": [{}],
                    "belief": {
                        "belief_trajs": [{"fix_prob_seq": [[1.0]]}],
                        "trial_ids": [1],
                    },
                },
                "stopping": None,
                "choice": None,
            }
            with patch.object(script, "load_fit_result", return_value=payload):
                self.assertFalse(script.result_matches_task(task))

    def test_lookahead_spec_uses_policy_suffix_without_fixed_beta(self) -> None:
        spec = script.experiment_model_spec(
            "separate",
            "center_observation",
            "predict",
            forgetting=True,
            exploration_policy="lookahead_focal",
        )
        self.assertEqual(spec["exploration_policy"], "lookahead_focal")
        self.assertNotIn("fixed_beta_u", spec)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = script.result_path_for_task(
                tmpdir,
                Path(tmpdir) / "demo_clean.joblib",
                123,
                spec,
            )
            self.assertIn("policy-lookahead-focal", path.name)
            self.assertNotIn("__", path.name)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            script.experiment_model_spec(
                "separate",
                forgetting=True,
                fixed_beta_u=70.0,
                exploration_policy="lookahead_focal",
            )

    def test_confidence_lookahead_spec_and_worker_command(self) -> None:
        spec = script.experiment_model_spec(
            "single",
            exploration_policy="lookahead_focal",
            lookahead_objective="path_confidence",
            lookahead_confidence_samples=32,
            lookahead_confidence_seed=19,
            lookahead_quadrature_order=3,
        )
        self.assertEqual(spec["lookahead_objective"], "path_confidence")
        with tempfile.TemporaryDirectory() as tmpdir:
            result_path = script.result_path_for_task(
                tmpdir,
                Path(tmpdir) / "demo_clean.joblib",
                7,
                spec,
                "profile_de_lbfgsb",
            )
            self.assertIn("q-confidence-k32-gh3-seed19", result_path.name)
            self.assertIn("profile_de_lbfgsb", result_path.name)
        task = script.FitTask(
            dataset="demo",
            joblib_path=Path("demo.joblib"),
            fit_seed=7,
            result_path=Path("result.joblib"),
            model_spec=spec,
            optimizer="profile_de_lbfgsb",
        )
        command = script.worker_command(Path("fit.py"), task)
        self.assertIn("--lookahead-objective", command)
        self.assertIn("path_confidence", command)
        self.assertIn("--lookahead-confidence-samples", command)
        self.assertIn("profile_de_lbfgsb", command)

    def test_invalid_result_tasks_supports_process_parallelism(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = script.experiment_model_spec("single")
            tasks = [
                script.FitTask(
                    dataset="demo",
                    joblib_path=Path(tmpdir) / "demo_clean.joblib",
                    fit_seed=seed,
                    result_path=Path(tmpdir) / f"missing_{seed}.joblib",
                    model_spec=spec,
                )
                for seed in (1, 2)
            ]

            self.assertEqual(script.invalid_result_tasks(tasks, workers=2), tasks)

    def test_pending_result_tasks_only_validates_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = script.experiment_model_spec("single")
            existing_path = Path(tmpdir) / "existing.joblib"
            existing_path.touch()
            tasks = [
                script.FitTask(
                    dataset="demo",
                    joblib_path=Path(tmpdir) / "demo_clean.joblib",
                    fit_seed=seed,
                    result_path=path,
                    model_spec=spec,
                )
                for seed, path in (
                    (1, existing_path),
                    (2, Path(tmpdir) / "missing.joblib"),
                )
            ]

            with patch.object(
                script,
                "invalid_result_tasks",
                return_value=[],
            ) as validate:
                pending = script.pending_result_tasks(
                    tasks,
                    skip_existing=True,
                    workers=7,
                )

            validate.assert_called_once_with([tasks[0]], 7)
            self.assertEqual(pending, [tasks[1]])

    def test_result_validation_derives_legacy_prediction_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source_path = Path(tmpdir) / "demo_clean.joblib"
            result_path = Path(tmpdir) / "result.joblib"
            source_path.touch()
            spec = script.experiment_model_spec("single")
            task = script.FitTask(
                dataset="demo",
                joblib_path=source_path,
                fit_seed=123,
                result_path=result_path,
                model_spec=spec,
            )
            payload = {
                "status": "exploration_complete",
                "dataset": {
                    "source_path": str(source_path),
                    "n_trials": 1,
                },
                "run": {
                    "seed": 123,
                    "n_restarts": 1,
                    "n_global_restarts": 1,
                    "global_restart_workers": 1,
                    "n_jobs": 1,
                    "model_spec": spec,
                },
                "exploration": {
                    "ll": -1.0,
                    "optimizer_runs": [{}],
                    "belief": {
                        "belief_trajs": [{"fix_prob_seq": [[1.0]]}],
                        "trial_ids": [1],
                    },
                },
                "stopping": None,
                "choice": None,
            }
            with patch.object(script, "load_fit_result", return_value=payload):
                self.assertTrue(script.result_matches_task(task))

    def test_family_registry_contains_the_ten_exploration_models(self) -> None:
        self.assertEqual(len(family_script.EXPERIMENTS), 10)
        self.assertEqual(
            tuple(experiment.name for experiment in family_script.EXPERIMENTS),
            (
                "01_predict_sep/free",
                "01_predict_sep/fixed",
                "01_predict_sep/forget",
                "01_predict_sep/lookahead",
                "02_predict_single/free",
                "03_skip_first_single/free",
                "04_skip_first_sep/free",
                "04_skip_first_sep/fixed",
                "04_skip_first_sep/forget",
                "05_skip_first_prior/free",
            ),
        )
        specs = {
            experiment.name: experiment.model_spec()
            for experiment in family_script.EXPERIMENTS
        }
        self.assertEqual(specs["01_predict_sep/fixed"]["fixed_beta_u"], 70.0)
        self.assertTrue(specs["01_predict_sep/forget"]["forgetting"])
        self.assertEqual(
            specs["01_predict_sep/lookahead"]["exploration_policy"],
            "lookahead_focal",
        )
        self.assertNotIn("fixed_beta_u", specs["01_predict_sep/lookahead"])
        self.assertEqual(
            specs["05_skip_first_prior/free"]["initialization_mode"],
            "prior_only",
        )

    def test_family_builds_two_thousand_seed_paired_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            for dataset in script.DEFAULT_DATASETS:
                (data_dir / f"{dataset}_clean.joblib").touch()
            seeds = script.generate_fit_seeds(20260717, 200)
            tasks = family_script.build_family_tasks(
                family_script.EXPERIMENTS,
                ("Xixi_new",),
                data_dir,
                seeds,
            )

        self.assertEqual(len(tasks), 2000)
        task_seeds_by_model: dict[tuple[str, str], set[int]] = {}
        for task in tasks:
            model_key = (
                task.result_path.parents[3].name,
                task.result_path.parents[2].name,
            )
            task_seeds_by_model.setdefault(model_key, set()).add(task.fit_seed)
        self.assertEqual(len(task_seeds_by_model), 10)
        self.assertTrue(all(value == set(seeds) for value in task_seeds_by_model.values()))

    def test_family_parser_defaults_to_150_workers(self) -> None:
        args = family_script.build_parser().parse_args([])
        self.assertEqual(args.datasets, ",".join(script.DEFAULT_DATASETS))
        self.assertEqual(args.max_workers, 150)


if __name__ == "__main__":
    unittest.main()
