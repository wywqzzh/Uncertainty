from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive.core import fit_exploration_multiseed as script
from uncertainty.paths import EXPLORATION_DIR, exploration_data_dir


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

    def test_default_model_spec_is_current_predict_single(self) -> None:
        spec = script.DEFAULT_MODEL_SPEC
        self.assertEqual(
            spec["enabled_biases"],
            ("distance", "side", "switch", "class", "tree"),
        )
        self.assertNotIn("update_mode", spec)
        self.assertNotIn("normalization", spec)
        self.assertNotIn("observation_mode", spec)
        self.assertNotIn("sigma_prior_mode", spec)

    def test_result_path_has_dataset_directory_and_single_underscores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = script.result_path_for_task(
                tmpdir,
                "data/processed/Yaya_mask_clean.joblib",
                1234,
            )
        self.assertEqual(path.parent.name, "Yaya_mask")
        self.assertNotIn("__", path.name)
        self.assertNotIn("upd-single", path.name)
        self.assertNotIn("norm-raw", path.name)
        self.assertNotIn("spf-", path.name)
        self.assertIn("bias-distance-side-switch-class-tree", path.name)
        self.assertIn("fit-seed-1234", path.name)

    def test_gamma_cap_result_path_records_nondefault_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = script.experiment_model_spec(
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

    def test_parser_rejects_removed_mode_options(self) -> None:
        parser = script.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--update-mode", "separate"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["--initialization-mode", "prior_only"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["--first-fixation-mode", "condition"])

    def test_controlled_experiment_default_path_lives_under_predict_single(self) -> None:
        args = script.build_parser().parse_args([])
        self.assertEqual(
            args.output_dir,
            EXPLORATION_DIR / "02_predict_single" / "multiseed" / "data",
        )
        self.assertEqual(
            exploration_data_dir("02_predict_single", "direct_forget"),
            EXPLORATION_DIR / "02_predict_single" / "direct_forget" / "data",
        )

    def test_forgetting_fixed_beta_spec_and_worker_command(self) -> None:
        spec = script.experiment_model_spec(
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
        self.assertNotIn("--update-mode", command)
        self.assertIn("betau-70.0_forget", task.result_path.name)
        self.assertNotIn("__", task.result_path.name)

    def test_expanded_bound_preset_is_forwarded_to_worker(self) -> None:
        spec = script.experiment_model_spec(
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
        self.assertNotIn("--distance", command)
        self.assertNotIn("--no-distance", command)

    def test_fixed_gamma_is_forwarded_and_removed_from_optimizer(self) -> None:
        spec = script.experiment_model_spec(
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
                    "parallel_mode": "outer_seed_numba_serial_trials",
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
                forgetting=True,
                fixed_beta_u=70.0,
                exploration_policy="lookahead_focal",
            )

    def test_lookahead_fixed_sigma_qmc_spec_and_worker_command(self) -> None:
        spec = script.experiment_model_spec(
            exploration_policy="lookahead_focal",
        )
        self.assertEqual(spec["lookahead_objective"], "sigma_confidence")
        self.assertEqual(spec["lookahead_confidence_method"], "margin")
        self.assertNotIn("lookahead_confidence_samples", spec)
        self.assertNotIn("lookahead_quadrature_order", spec)
        with tempfile.TemporaryDirectory() as tmpdir:
            result_path = script.result_path_for_task(
                tmpdir,
                Path(tmpdir) / "demo_clean.joblib",
                7,
                spec,
            )
            self.assertIn("q-sigma-confidence-path-score", result_path.name)
        task = script.FitTask(
            dataset="demo",
            joblib_path=Path("demo.joblib"),
            fit_seed=7,
            result_path=Path("result.joblib"),
            model_spec=spec,
        )
        command = script.worker_command(Path("fit.py"), task)
        self.assertIn("--exploration-policy", command)
        self.assertIn("lookahead_focal", command)
        self.assertIn("--lookahead-objective", command)
        self.assertIn("sigma_confidence", command)
        self.assertNotIn("--lookahead-confidence-method", command)
        self.assertNotIn("--lookahead-confidence-samples", command)

    def test_old_lookahead_options_are_not_accepted(self) -> None:
        with self.assertRaisesRegex(ValueError, "lookahead_objective"):
            script.experiment_model_spec(
                exploration_policy="lookahead_focal",
                lookahead_objective="path_confidence",
            )

    def test_invalid_result_tasks_supports_process_parallelism(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = script.experiment_model_spec()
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
            spec = script.experiment_model_spec()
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
            spec = script.experiment_model_spec()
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
                    "parallel_mode": "outer_seed_numba_serial_trials",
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


if __name__ == "__main__":
    unittest.main()
