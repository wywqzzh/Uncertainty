from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "descriptive"
    / "predict_single"
    / "plot_model_diagnostics.py"
)
SPEC = importlib.util.spec_from_file_location(
    "plot_model_diagnostics",
    SCRIPT_PATH,
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PlotModelDiagnosticsTests(unittest.TestCase):
    def test_registry_produces_twenty_seven_unique_model_folders(self) -> None:
        entries = MODULE.registry.model_entries()
        folders = [Path(entry.name) for entry in entries]
        self.assertEqual(len(entries), 27)
        self.assertEqual(len(set(folders)), 27)
        self.assertEqual(
            {entry.group_id for entry in entries},
            {
                "dir_no-forget_free-u",
                "dir_forget_free-u",
                "dir_forget_fixed-u",
                "lav_no-forget_no-u",
                "lav_forget_no-u",
                "lac_no-forget_no-u",
                "lac_forget_no-u",
            },
        )
        self.assertIn(
            Path("dir_forget_fixed-u_d-sd-sw-cl-tr"),
            folders,
        )
        self.assertIn(
            Path("dir_forget_free-u_d-sw-cl-tr"),
            folders,
        )

    def test_parse_model_keys_preserves_requested_order(self) -> None:
        entries = MODULE.registry.model_entries()
        parsed = MODULE.parse_model_keys(
            "dir_forget_free-u_d-sd-cl-tr,dir_no-forget_free-u_d-sd-sw-cl-tr",
            entries,
        )
        self.assertEqual(
            [entry.key for entry in parsed],
            [
                "dir_forget_free-u_d-sd-cl-tr",
                "dir_no-forget_free-u_d-sd-sw-cl-tr",
            ],
        )

    def test_best_existing_score_ignores_pruned_catalog_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            existing = Path(tmpdir) / "fit.joblib"
            existing.touch()
            missing = Path(tmpdir) / "missing.joblib"
            scores = [
                MODULE.analysis.FitScore("demo", 1, -5.0, existing),
                MODULE.analysis.FitScore("demo", 2, -4.0, missing),
            ]
            best = MODULE.best_existing_score(scores)
            self.assertEqual(best.path, existing)

    def test_exploration_behavioral_params_only_returns_active_terms(self) -> None:
        params = {
            "beta_u": 1.0,
            "beta_v": 2.0,
            "beta_side": 3.0,
            "beta_switch": 4.0,
            "beta_class1": 5.0,
            "beta_class2": 6.0,
            "beta_class3": 7.0,
            "beta_tree": 8.0,
            "beta_d": 9.0,
            "retention": 0.8,
        }
        model_spec = {
            "exploration_policy": "direct",
            "enabled_biases": ("distance", "switch", "class", "tree"),
            "forgetting": True,
        }
        result = MODULE.exploration_behavioral_params(params, model_spec)
        self.assertEqual(
            [name for name, _ in result["exploration"]],
            [
                "beta_u",
                "beta_v",
                "beta_class1",
                "beta_class2",
                "beta_class3",
                "beta_switch",
                "beta_tree",
                "beta_d",
                "retention",
            ],
        )
        self.assertEqual(result["choice"], [])

    def test_plot_single_fit_diagnostics_creates_combined_figure(self) -> None:
        time_index = np.asarray([-1, 0, 1], dtype=np.int64)
        diagnostics = {
            "exploration_metrics": {
                "step_index": np.asarray([1, 2], dtype=np.int64),
                "accuracy": np.asarray([0.3, 0.4], dtype=np.float64),
                "total_counts": np.asarray([10, 8], dtype=np.int64),
                "overall_accuracy": 0.35,
                "random_accuracy": 1.0 / 14.0,
            },
            "behavioral_params": {
                "exploration": [
                    ("beta_u", 1.0),
                    ("beta_v", 0.5),
                    ("retention", 0.8),
                ],
                "choice": [],
            },
            "fit_summary": {
                "fit_seed": 7,
                "nll": 100.0,
                "mean_nll": 1.0,
                "bic": 250.0,
                "n_free_params": 3,
                "n_predictions": 100,
                "selected_count": 10,
            },
            "obs_profiles": [
                {
                    "fixation_node": 3,
                    "stage": "explore",
                    "curve_form": "additive_power",
                    "gamma_obs": 1.0,
                    "sigma_min_obs": 0.2,
                    "sigma_max_obs": 2.0,
                    "sigma_prior": 5.0,
                    "dmax": 2.0,
                    "distances": np.linspace(0.0, 2.0, 14),
                }
            ],
            "belief_metrics": {
                "time_index": time_index,
                "mean_mu_diff": np.zeros((3, 14), dtype=np.float64),
                "sem_mu_diff": np.full((3, 14), 0.1, dtype=np.float64),
                "mean_sigma": np.full((3, 14), 2.0, dtype=np.float64),
                "sem_sigma": np.full((3, 14), 0.1, dtype=np.float64),
                "counts_by_time": np.asarray([10, 10, 8], dtype=np.int64),
                "n_trials": 10,
            },
            "path_metrics": {
                "time_index": time_index,
                "mean_sigma": np.full((3, 3), 2.0, dtype=np.float64),
                "sem_sigma": np.full((3, 3), 0.1, dtype=np.float64),
                "counts_by_time": np.asarray([10, 10, 8], dtype=np.int64),
                "n_trials": 10,
                "path_positions": np.asarray([1, 2, 3], dtype=np.int64),
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "diagnostics.png"
            saved = MODULE.plot_single_fit_diagnostics(
                diagnostics,
                output,
                "Synthetic diagnostics",
                trim_largest=0,
            )
            self.assertEqual(saved, output)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
