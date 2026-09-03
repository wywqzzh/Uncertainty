from __future__ import annotations

import unittest

raise unittest.SkipTest("Archived descriptive model-grid script is no longer part of the active fixed exploration flow.")

import sys
import tempfile
import unittest
from pathlib import Path

import joblib

from uncertainty.model.descriptive.params import normalize_model_spec
from uncertainty.outputs import DESCRIPTIVE_FIT_SCHEMA_VERSION, spec_token


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.archive import fit_model_grid as grid_script  # noqa: E402


class FitModelGridTests(unittest.TestCase):
    @staticmethod
    def _write_result(path: Path, *, with_stopping: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "schema_version": DESCRIPTIVE_FIT_SCHEMA_VERSION,
                "status": "complete",
                "dataset": {},
                "run": {},
                "exploration": {},
                "stopping": {} if with_stopping else None,
                "choice": {},
            },
            path,
        )

    def test_parser_defaults_to_single_observation_and_global_restarts(self) -> None:
        args = grid_script._build_parser().parse_args([])

        self.assertEqual(args.observation_mode, "sampled_mean")
        self.assertEqual(args.observation_samples, 1)
        self.assertEqual(args.n_global_restarts, 10)
        self.assertEqual(args.global_restart_workers, 10)

    def test_resolve_joblib_path_from_dataset_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir)
            target = data_dir / "Yaya_mask_clean.joblib"
            target.touch()

            resolved = grid_script.resolve_joblib_path("Yaya_mask", data_dir)

            self.assertEqual(resolved, target)

    def test_parse_datasets_accepts_comma_separated_string(self) -> None:
        self.assertEqual(
            grid_script.parse_datasets("Yaya_mask, eyeMovement_Yaya_20sessions, Xixi"),
            ["Yaya_mask", "eyeMovement_Yaya_20sessions", "Xixi"],
        )

    def test_parse_choice_list_validates_values(self) -> None:
        self.assertEqual(
            grid_script.parse_choice_list(
                "single",
                ("single",),
                "update_mode",
            ),
            ["single"],
        )
        self.assertEqual(
            grid_script.parse_choice_list("learn,both", ("learn", "fixed", "both"), "sigma_prior_mode"),
            ["learn", "both"],
        )
        with self.assertRaises(ValueError):
            grid_script.parse_choice_list(
                "single,separate",
                ("single",),
                "update_mode",
            )

    def test_parser_accepts_singular_model_grid_aliases(self) -> None:
        parser = grid_script._build_parser()
        args = parser.parse_args(
            [
                "--update-mode",
                "single",
                "--normalization",
                "raw",
                "--observation-mode",
                "sampled_mean",
                "--observation-samples",
                "9",
                "--observation-seed",
                "4",
                "--fit-stopping",
            ]
        )

        self.assertEqual(args.update_modes, "single")
        self.assertEqual(args.normalizations, "raw")
        self.assertEqual(args.observation_mode, "sampled_mean")
        self.assertEqual(args.observation_samples, 9)
        self.assertEqual(args.observation_seed, 4)
        self.assertTrue(args.fit_stopping)

    def test_expand_tasks_builds_full_dataset_model_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir()
            for dataset in ("Yaya_mask", "eyeMovement_Yaya_20sessions", "Xixi"):
                (data_dir / f"{dataset}_clean.joblib").touch()

            tasks = grid_script.expand_tasks(
                datasets=["Yaya_mask", "eyeMovement_Yaya_20sessions", "Xixi"],
                data_dir=data_dir,
                fit_script=root / "scripts" / "descriptive" / "core" / "fit_subject_stages.py",
                output_dir=root / "outputs",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                biases="side,switch,class",
                sigma_prior_modes=["learn", "fixed"],
                sigma_prior_value=3.5,
            )

            self.assertEqual(len(tasks), 12)
            self.assertEqual(
                sorted({task.update_mode for task in tasks}),
                ["single"],
            )
            self.assertEqual(
                sorted({task.normalization for task in tasks}),
                ["raw", "stepwise_zscore"],
            )
            self.assertEqual(sorted({task.sigma_prior_mode for task in tasks}), ["fixed", "learn"])

    def test_expand_tasks_accepts_single_update_mode_and_rejects_removed_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "Yaya_mask_clean.joblib").touch()

            tasks = grid_script.expand_tasks(
                datasets=["Yaya_mask"],
                data_dir=data_dir,
                fit_script=root / "scripts" / "descriptive" / "core" / "fit_subject_stages.py",
                output_dir=root / "outputs",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                biases="side,switch,class",
                sigma_prior_modes=["fixed"],
                sigma_prior_value=2.0,
                fit_stopping=True,
                update_modes=["single"],
                normalizations=["raw"],
            )

            self.assertEqual(len(tasks), 1)
            self.assertEqual([task.update_mode for task in tasks], ["single"])
            self.assertEqual([task.normalization for task in tasks], ["raw"])
            self.assertEqual([task.sigma_prior_mode for task in tasks], ["fixed"])
            self.assertTrue(all(task.fit_stopping for task in tasks))
            self.assertTrue(all(task.expected_result_path.suffix == ".joblib" for task in tasks))
            self.assertTrue(all("--fit-stopping" in task.command for task in tasks))
            with self.assertRaisesRegex(ValueError, "update_mode"):
                grid_script.expand_tasks(
                    datasets=["Yaya_mask"],
                    data_dir=data_dir,
                    fit_script=root / "scripts" / "descriptive" / "core" / "fit_subject_stages.py",
                    output_dir=root / "outputs",
                    trial_filter="all",
                    optimizer="de_lbfgsb",
                    backend="numba",
                    n_restarts=3,
                    seed=0,
                    l=1.0,
                    biases="side,switch,class",
                    sigma_prior_modes=["fixed"],
                    sigma_prior_value=2.0,
                    update_modes=["separate"],
                    normalizations=["raw"],
                )

    def test_sampled_mean_grid_paths_include_observation_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_dir = root / "outputs"
            path = Path("data") / "Yaya_mask_clean.joblib"

            result_path = grid_script.expected_output_path(
                joblib_path=path,
                output_dir=output_dir,
                optimizer="de_lbfgsb",
                update_mode="single",
                normalization="raw",
                biases="side",
                sigma_prior_mode="learn",
                sigma_prior_value=10.0,
                observation_mode="sampled_mean",
                observation_samples=5,
                observation_seed=12,
            )

            self.assertEqual(result_path.parent, output_dir)
            self.assertIn("obs-sampled_mean-n5-seed12", result_path.name)

    def test_expected_output_paths_accepts_none_bias_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output_dir = root / "outputs"
            path = Path("data") / "Yaya_mask_clean.joblib"

            result_path = grid_script.expected_output_path(
                joblib_path=path,
                output_dir=output_dir,
                optimizer="de_lbfgsb",
                update_mode="single",
                normalization="raw",
                biases="none",
                sigma_prior_mode="learn",
                sigma_prior_value=10.0,
            )

            spec = normalize_model_spec(
                {"update_mode": "single", "normalization": "raw", "enabled_biases": ()}
            )
            self.assertEqual(result_path.parent, output_dir)
            self.assertIn(spec_token(spec), result_path.name)

    def test_build_fit_command_forces_inner_n_jobs_to_one(self) -> None:
        command = grid_script.build_fit_command(
            fit_script=Path("scripts") / "descriptive" / "core" / "fit_subject_stages.py",
            joblib_path=Path("data") / "Yaya_mask_clean.joblib",
            output_dir=Path("outputs") / "descriptive",
            trial_filter="all",
            optimizer="de_lbfgsb",
            backend="numba",
            n_restarts=3,
            seed=0,
            l=1.0,
            biases="side,switch,class",
            update_mode="single",
            normalization="raw",
            sigma_prior_mode="learn",
            sigma_prior_value=10.0,
            observation_mode="sampled_mean",
            observation_samples=5,
            observation_seed=12,
            fit_stopping=True,
            n_global_restarts=7,
            global_restart_workers=5,
        )

        self.assertIn("--joblib-path", command)
        self.assertIn("data/Yaya_mask_clean.joblib", command)
        self.assertIn("--update-mode", command)
        self.assertIn("single", command)
        self.assertIn("--normalization", command)
        self.assertIn("raw", command)
        self.assertIn("--observation-mode", command)
        self.assertIn("sampled_mean", command)
        self.assertIn("--observation-samples", command)
        self.assertIn("5", command)
        self.assertIn("--fit-stopping", command)
        n_jobs_idx = command.index("--n-jobs")
        self.assertEqual(command[n_jobs_idx + 1], "1")
        global_idx = command.index("--n-global-restarts")
        self.assertEqual(command[global_idx + 1], "7")
        worker_idx = command.index("--global-restart-workers")
        self.assertEqual(command[worker_idx + 1], "5")

    def test_run_grid_dry_run_does_not_execute_subprocesses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            data_dir.mkdir()
            (data_dir / "Yaya_mask_clean.joblib").touch()
            tasks = grid_script.expand_tasks(
                datasets=["Yaya_mask"],
                data_dir=data_dir,
                fit_script=root / "scripts" / "descriptive" / "core" / "fit_subject_stages.py",
                output_dir=root / "outputs",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                biases="side,switch,class",
                sigma_prior_modes=["learn"],
                sigma_prior_value=10.0,
            )
            exit_code = grid_script.run_grid(
                tasks=tasks,
                max_workers=2,
                dry_run=True,
                skip_existing=False,
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual(list(root.glob("*.csv")), [])

    def test_skip_existing_marks_task_without_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            output_dir = root / "outputs"
            data_dir.mkdir()
            output_dir.mkdir()
            joblib_path = data_dir / "Yaya_mask_clean.joblib"
            joblib_path.touch()
            task = grid_script.expand_tasks(
                datasets=["Yaya_mask"],
                data_dir=data_dir,
                fit_script=root / "scripts" / "descriptive" / "core" / "fit_subject_stages.py",
                output_dir=output_dir,
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                biases="side,switch,class",
                sigma_prior_modes=["learn"],
                sigma_prior_value=10.0,
            )[0]
            self._write_result(task.expected_result_path)

            exit_code = grid_script.run_grid(
                tasks=[task],
                max_workers=1,
                dry_run=False,
                skip_existing=True,
            )

            self.assertEqual(exit_code, 0)
            self.assertTrue(task.expected_result_path.exists())

    def test_skip_existing_with_stopping_requires_stopping_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            output_dir = root / "outputs"
            data_dir.mkdir()
            output_dir.mkdir()
            joblib_path = data_dir / "Yaya_mask_clean.joblib"
            joblib_path.touch()
            task = grid_script.expand_tasks(
                datasets=["Yaya_mask"],
                data_dir=data_dir,
                fit_script=root / "scripts" / "descriptive" / "core" / "fit_subject_stages.py",
                output_dir=output_dir,
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                biases="side,switch,class",
                sigma_prior_modes=["learn"],
                sigma_prior_value=10.0,
                fit_stopping=True,
            )[0]
            self._write_result(task.expected_result_path)

            self.assertFalse(grid_script.task_outputs_exist(task))
            self._write_result(task.expected_result_path, with_stopping=True)
            self.assertTrue(grid_script.task_outputs_exist(task))


if __name__ == "__main__":
    unittest.main()
