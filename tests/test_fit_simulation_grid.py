from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib

from uncertainty.model.descriptive.params import normalize_model_spec
from uncertainty.outputs import simulation_data_path, simulation_metadata_path, spec_token


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.simulation import fit_simulation_grid as fit_script  # noqa: E402


class FitSimulationGridTests(unittest.TestCase):
    def _touch_simulation_file(
        self,
        root: Path,
        dataset: str,
        update_mode: str = "single",
        normalization: str = "raw",
        biases: str = "side",
    ) -> Path:
        spec = normalize_model_spec(
            {
                "update_mode": update_mode,
                "normalization": normalization,
                "enabled_biases": fit_script.parse_biases(biases),
            }
        )
        path = simulation_data_path(root, dataset, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        joblib.dump({"model_spec": spec}, simulation_metadata_path(root, dataset, spec), compress=3)
        return path

    def test_expand_tasks_uses_simulation_metadata_as_fit_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(
                simulation_dir,
                "Yaya_mask",
                update_mode="separate",
                normalization="stepwise_zscore",
            )

            tasks = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "descriptive" / "fit_subject_stages.py",
                output_dir=output_dir,
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                simulation_update_modes=["separate"],
                simulation_normalizations=["stepwise_zscore"],
                sigma_prior_modes=["learn"],
                sigma_prior_value=None,
            )

            self.assertEqual(len(tasks), 1)
            command = tasks[0].command
            self.assertIn("--joblib-path", command)
            self.assertIn("--update-mode", command)
            self.assertIn("--normalization", command)
            self.assertIn("separate", command)
            self.assertIn("stepwise_zscore", command)
            self.assertEqual(command[command.index("--n-jobs") + 1], "1")
            sim_suffix = spec_token(
                normalize_model_spec(
                    {
                        "update_mode": "separate",
                        "normalization": "stepwise_zscore",
                        "enabled_biases": ("side",),
                    }
                )
            )
            self.assertEqual(tasks[0].command[command.index("--output-dir") + 1], str(output_dir))
            self.assertIn(f"__sim-{sim_suffix}__", tasks[0].expected_exploration_path.name)

    def test_dry_run_writes_summary_without_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(simulation_dir, "Yaya_mask")
            task = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "descriptive" / "fit_subject_stages.py",
                output_dir=output_dir,
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                sigma_prior_modes=["learn"],
                sigma_prior_value=None,
            )[0]
            summary_path = root / "summary.csv"

            exit_code = fit_script.run_grid(
                tasks=[task],
                max_workers=1,
                dry_run=True,
                skip_existing=False,
                summary_path=summary_path,
            )

            self.assertEqual(exit_code, 0)
            self.assertIn("dry_run", summary_path.read_text(encoding="utf-8"))

    def test_skip_existing_uses_flat_simulation_fit_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(simulation_dir, "Yaya_mask")
            task = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "descriptive" / "fit_subject_stages.py",
                output_dir=output_dir,
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                sigma_prior_modes=["learn"],
                sigma_prior_value=None,
            )[0]
            task.expected_exploration_path.parent.mkdir(parents=True, exist_ok=True)
            task.expected_exploration_path.touch()
            task.expected_choice_path.touch()
            summary_path = root / "summary.csv"

            exit_code = fit_script.run_grid(
                tasks=[task],
                max_workers=1,
                dry_run=False,
                skip_existing=True,
                summary_path=summary_path,
            )

            self.assertEqual(exit_code, 0)
            self.assertIn("skipped", summary_path.read_text(encoding="utf-8"))

    def test_expand_tasks_expands_fit_sigma_prior_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(simulation_dir, "Yaya_mask")

            tasks = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "descriptive" / "fit_subject_stages.py",
                output_dir=output_dir,
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                sigma_prior_modes=["both"],
                sigma_prior_value=4.0,
            )

            self.assertEqual(sorted(task.sigma_prior_mode for task in tasks), ["fixed", "learn"])
            fixed_task = next(task for task in tasks if task.sigma_prior_mode == "fixed")
            self.assertIn("spf-4.0", str(fixed_task.expected_exploration_path))
            self.assertEqual(fixed_task.command[fixed_task.command.index("--sigma-prior-mode") + 1], "fixed")
            self.assertEqual(fixed_task.command[fixed_task.command.index("--sigma-prior") + 1], "4.0")


if __name__ == "__main__":
    unittest.main()
