from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.descriptive import fit_exploration_multiseed as script


class FitExplorationMultiseedTests(unittest.TestCase):
    def test_generate_fit_seeds_is_unique_and_reproducible(self) -> None:
        first = script.generate_fit_seeds(1234, 200)
        second = script.generate_fit_seeds(1234, 200)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 200)
        self.assertEqual(len(set(first)), 200)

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


if __name__ == "__main__":
    unittest.main()
