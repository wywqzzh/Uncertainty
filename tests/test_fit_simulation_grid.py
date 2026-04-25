from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

from model.utils import model_spec_suffix, normalize_model_spec


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.5fit_simulation_grid.py"
SPEC = importlib.util.spec_from_file_location("fit_simulation_grid", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
fit_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fit_script
SPEC.loader.exec_module(fit_script)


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
        path = root / model_spec_suffix(spec) / f"{dataset}_sim_clean.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_expand_tasks_builds_simulation_and_fit_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(simulation_dir, "Yaya_mask")
            self._touch_simulation_file(simulation_dir, "Xixi")

            tasks = fit_script.expand_tasks(
                datasets=["Yaya_mask", "Xixi"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "2.0fit_subject_stages.py",
                output_dir=output_dir,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                simulation_biases=["side"],
                fit_update_modes=["single", "separate"],
                fit_normalizations=["raw"],
                fit_biases=["side"],
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
            )

            self.assertEqual(len(tasks), 4)
            command = tasks[0].command
            self.assertIn("--joblib-path", command)
            self.assertIn("--update-mode", command)
            self.assertIn("--normalization", command)
            self.assertEqual(command[command.index("--n-jobs") + 1], "1")
            sim_suffix = model_spec_suffix(
                normalize_model_spec(
                    {"update_mode": "single", "normalization": "raw", "enabled_biases": ("side",)}
                )
            )
            self.assertEqual(tasks[0].command[command.index("--output-dir") + 1], str(output_dir / sim_suffix))
            self.assertIn(sim_suffix, str(tasks[0].expected_exploration_path))

    def test_dry_run_writes_summary_without_running(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(simulation_dir, "Yaya_mask")
            task = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "2.0fit_subject_stages.py",
                output_dir=output_dir,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                simulation_biases=["side"],
                fit_update_modes=["single"],
                fit_normalizations=["raw"],
                fit_biases=["side"],
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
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

    def test_skip_existing_uses_nested_simulation_fit_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            simulation_dir = root / "simulation"
            output_dir = root / "simulation_fit"
            self._touch_simulation_file(simulation_dir, "Yaya_mask")
            task = fit_script.expand_tasks(
                datasets=["Yaya_mask"],
                simulation_data_dir=simulation_dir,
                fit_script=root / "scripts" / "2.0fit_subject_stages.py",
                output_dir=output_dir,
                simulation_update_modes=["single"],
                simulation_normalizations=["raw"],
                simulation_biases=["side"],
                fit_update_modes=["single"],
                fit_normalizations=["raw"],
                fit_biases=["side"],
                trial_filter="all",
                optimizer="de_lbfgsb",
                backend="numba",
                n_restarts=3,
                seed=0,
                l=1.0,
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


if __name__ == "__main__":
    unittest.main()
