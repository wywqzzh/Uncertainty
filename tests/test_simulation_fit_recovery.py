from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.simulation import fit_recovery as fit_script  # noqa: E402
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402
from uncertainty.outputs import (  # noqa: E402
    DESCRIPTIVE_FIT_SCHEMA_VERSION,
    simulation_data_path,
    simulation_metadata_path,
)


class FitSimulationRecoveryTests(unittest.TestCase):
    def _touch_simulation_file(self, root: Path, dataset: str, spec: dict) -> Path:
        path = simulation_data_path(root, dataset, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        joblib.dump(
            {
                "dataset": dataset,
                "model_spec": spec,
                "explore_params": {"beta_v": 1.0},
            },
            simulation_metadata_path(root, dataset, spec),
            compress=3,
        )
        return path

    @staticmethod
    def _write_exploration_fit(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "schema_version": DESCRIPTIVE_FIT_SCHEMA_VERSION,
                "status": "exploration_complete",
                "dataset": {},
                "run": {},
                "exploration": {},
                "stopping": None,
                "choice": None,
            },
            path,
            compress=3,
        )

    def test_expand_tasks_uses_simulation_metadata_as_default_fit_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "fit"
            spec = normalize_model_spec({"enabled_biases": ("distance", "class", "tree")})
            self._touch_simulation_file(simulation_dir, "Yaya_mask", spec)

            tasks = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                output_dir=output_dir,
                fit_script=root / "scripts/descriptive/core/fit_one.py",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=1,
                n_global_restarts=1,
                global_restart_workers=1,
                fit_seed=7,
                bound_preset="default",
                fit_biases=None,
                fit_forgetting=None,
                fit_policy=None,
                fit_lookahead_objective=None,
                fixed_beta_u=None,
                fixed_gamma_obs=None,
                sigma_max_cap=None,
            )

            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0].fit_model_spec, spec)
            command = tasks[0].command
            self.assertIn("--joblib-path", command)
            self.assertIn("--biases", command)
            self.assertEqual(command[command.index("--biases") + 1], "distance,class,tree")
            self.assertNotIn("--update-mode", command)
            self.assertNotIn("--normalization", command)
            self.assertNotIn("--sigma-prior-mode", command)
            self.assertNotIn("--sigma-prior", command)

    def test_expand_tasks_can_override_current_fit_switches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            spec = normalize_model_spec({"enabled_biases": ("distance",), "forgetting": False})
            self._touch_simulation_file(simulation_dir, "Xixi", spec)

            task = fit_script.expand_tasks(
                datasets=["Xixi"],
                simulation_data_dir=simulation_dir,
                output_dir=root / "fit",
                fit_script=root / "fit_one.py",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=1,
                n_global_restarts=1,
                global_restart_workers=1,
                fit_seed=0,
                bound_preset="wide_noise_single_bias4",
                fit_biases="distance,side",
                fit_forgetting=True,
                fit_policy="direct",
                fit_lookahead_objective=None,
                fixed_beta_u=70,
                fixed_gamma_obs=1,
                sigma_max_cap=200,
            )[0]

            self.assertEqual(task.fit_model_spec["enabled_biases"], ("distance", "side"))
            self.assertTrue(task.fit_model_spec["forgetting"])
            self.assertIn("--fixed-beta-u", task.command)
            self.assertIn("--fixed-gamma-obs", task.command)
            self.assertIn("--sigma-max-cap", task.command)
            self.assertIn("--bound-preset", task.command)

    def test_skip_existing_accepts_exploration_only_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            spec = normalize_model_spec({"enabled_biases": ("distance",)})
            self._touch_simulation_file(simulation_dir, "Yaya_mask", spec)
            task = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                output_dir=root / "fit",
                fit_script=root / "fit_one.py",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=1,
                n_global_restarts=1,
                global_restart_workers=1,
                fit_seed=0,
                bound_preset="default",
                fit_biases=None,
                fit_forgetting=None,
                fit_policy=None,
                fit_lookahead_objective=None,
                fixed_beta_u=None,
                fixed_gamma_obs=None,
                sigma_max_cap=None,
            )[0]
            self._write_exploration_fit(task.expected_result_path)

            result = fit_script.run_grid([task], max_workers=1, dry_run=False, skip_existing=True)

            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].status, "skipped")

    def test_dry_run_does_not_write_summary_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            spec = normalize_model_spec({"enabled_biases": ("distance",)})
            self._touch_simulation_file(simulation_dir, "Yaya_mask", spec)
            task = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                output_dir=root / "fit",
                fit_script=root / "fit_one.py",
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=1,
                n_global_restarts=1,
                global_restart_workers=1,
                fit_seed=0,
                bound_preset="default",
                fit_biases=None,
                fit_forgetting=None,
                fit_policy=None,
                fit_lookahead_objective=None,
                fixed_beta_u=None,
                fixed_gamma_obs=None,
                sigma_max_cap=None,
            )[0]

            result = fit_script.run_grid([task], max_workers=1, dry_run=True, skip_existing=False)

            self.assertEqual(result[0].status, "dry_run")
            self.assertEqual(list(root.glob("*.csv")), [])
            self.assertEqual(list(root.glob("*.json")), [])


if __name__ == "__main__":
    unittest.main()
