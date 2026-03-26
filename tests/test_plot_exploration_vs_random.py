from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parent.parent / "scripts" / "2.2.plot_exploration_vs_random.py"
)
SPEC = importlib.util.spec_from_file_location("plot_exploration_vs_random", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotExplorationVsRandomTests(unittest.TestCase):
    def test_compute_metrics_uses_fixation_average_and_theoretical_random_baseline(self) -> None:
        payload = {
            "ll": -180.0,
            "metadata": {
                "n_fixations": 100,
            },
        }

        metrics = plot_script.compute_exploration_comparison_metrics(payload)

        self.assertAlmostEqual(metrics["model_mean_ll_per_fixation"], -1.8)
        self.assertAlmostEqual(metrics["model_mean_nll_per_fixation"], 1.8)
        self.assertAlmostEqual(metrics["model_geom_mean_prob"], math.exp(-1.8))
        self.assertAlmostEqual(metrics["random_prob"], 1.0 / 14.0)
        self.assertAlmostEqual(metrics["random_mean_nll_per_fixation"], math.log(14.0))

    def test_infer_prefix_from_params_path_removes_exploration_suffix(self) -> None:
        params_path = Path("outputs") / "subject_fit" / "demo_prefix_exploration_params.joblib"
        prefix = plot_script._infer_prefix_from_params_path(params_path)
        self.assertEqual(prefix, "demo_prefix")

    def test_normalize_pipeline_prefix_removes_clean_suffix(self) -> None:
        prefix = plot_script._normalize_pipeline_prefix("eyeMovement_Yaya_20sessions_clean")
        self.assertEqual(prefix, "eyeMovement_Yaya_20sessions")


if __name__ == "__main__":
    unittest.main()
