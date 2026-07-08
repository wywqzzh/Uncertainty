from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uncertainty.model.descriptive.params import DEFAULT_MODEL_SPEC, model_spec_suffix


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.plotting import belief_over_time as plot_script  # noqa: E402


class PlotUncertaintyOverTimeTests(unittest.TestCase):
    def test_result_path_resolution_uses_model_spec_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            result_dir = output_dir / model_spec_suffix(DEFAULT_MODEL_SPEC)
            result_dir.mkdir(parents=True, exist_ok=True)
            target = result_dir / "demo_lbfgsb_exploration_belief.joblib"
            target.touch()
            params_target = result_dir / "demo_lbfgsb_exploration_params.joblib"
            params_target.touch()

            resolved_belief = plot_script._belief_path_from_prefix(
                "demo",
                "lbfgsb",
                output_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
            )
            resolved_params = plot_script._params_path_from_prefix(
                "demo",
                "lbfgsb",
                output_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
            )
            self.assertEqual(resolved_belief, target)
            self.assertEqual(resolved_params, params_target)

    def test_figure_dir_uses_model_spec_subdirectory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            figs_dir = Path(tmpdir)
            resolved = plot_script._figure_dir(
                figs_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
            )

            self.assertEqual(resolved, figs_dir / model_spec_suffix(DEFAULT_MODEL_SPEC))

    def test_parser_accepts_comma_separated_grid_values(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(
            [
                "--file-prefix",
                "Yaya_mask,Xixi",
                "--update-mode",
                "single,separate",
                "--normalization",
                "raw,stepwise_zscore",
                "--biases",
                "side,switch,class;side;none",
            ]
        )

        self.assertEqual(args.file_prefixes, "Yaya_mask,Xixi")
        self.assertEqual(args.update_modes, "single,separate")
        self.assertEqual(args.normalizations, "raw,stepwise_zscore")
        self.assertEqual(plot_script._parse_bias_specs(args.biases), ["side,switch,class", "side", "none"])
        self.assertEqual(args.sigma_prior_mode, "learn")

    def test_compute_belief_over_time_returns_expected_shapes(self) -> None:
        belief_payload = {
            "belief_trajs": [
                {
                    "mu_traj": np.vstack([np.full(14, 1.0), np.full(14, 2.0), np.full(14, 3.0)]),
                    "sigma_traj": np.vstack([np.full(14, 3.0), np.full(14, 2.0), np.full(14, 1.0)]),
                },
                {
                    "mu_traj": np.vstack([np.full(14, 2.0), np.full(14, 2.0)]),
                    "sigma_traj": np.vstack([np.full(14, 4.0), np.full(14, 2.0)]),
                },
            ]
        }
        params_payload = {"params": {"mu_prior": 3.5, "sigma_prior": 10.0}}

        metrics = plot_script.compute_belief_over_time(belief_payload, params_payload=params_payload)

        self.assertEqual(metrics["time_index"].shape, (4,))
        self.assertEqual(metrics["mean_mu_diff"].shape, (4, 14))
        self.assertEqual(metrics["sem_mu_diff"].shape, (4, 14))
        self.assertEqual(metrics["mean_sigma"].shape, (4, 14))
        self.assertEqual(metrics["sem_sigma"].shape, (4, 14))
        self.assertTrue(np.array_equal(metrics["time_index"], np.array([-1, 0, 1, 2], dtype=np.int64)))
        self.assertTrue(np.array_equal(metrics["counts_by_time"], np.array([2, 2, 2, 1], dtype=np.int64)))
        self.assertEqual(metrics["n_trials"], 2)
        self.assertAlmostEqual(metrics["mean_mu_diff"][0, 0], 1.0)
        self.assertAlmostEqual(metrics["mean_sigma"][0, 0], 10.0)
        self.assertAlmostEqual(metrics["mean_mu_diff"][1, 0], -1.0)
        self.assertAlmostEqual(metrics["mean_sigma"][1, 0], 3.5)
        self.assertAlmostEqual(metrics["mean_mu_diff"][3, 0], 0.0)
        self.assertAlmostEqual(metrics["mean_sigma"][3, 0], 1.0)

    def test_compute_uncertainty_over_time_returns_expected_shapes(self) -> None:
        belief_payload = {
            "belief_trajs": [
                {"mu_traj": np.vstack([np.full(14, 1.0)]), "sigma_traj": np.vstack([np.full(14, 3.0)])},
                {"mu_traj": np.vstack([np.full(14, 2.0)]), "sigma_traj": np.vstack([np.full(14, 5.0)])},
            ]
        }

        metrics = plot_script.compute_uncertainty_over_time(belief_payload)
        self.assertEqual(metrics["time_index"].shape, (1,))
        self.assertEqual(metrics["mean_sigma"].shape, (1, 14))
        self.assertEqual(metrics["sem_sigma"].shape, (1, 14))
        self.assertAlmostEqual(metrics["mean_sigma"][0, 0], 4.0)

    def test_plot_belief_over_time_creates_output_file(self) -> None:
        metrics = {
            "time_index": np.arange(4, dtype=np.int64),
            "mean_mu_diff": np.tile(np.linspace(-2.0, 0.0, 4, dtype=np.float64)[:, None], (1, 14)),
            "sem_mu_diff": np.full((4, 14), 0.1, dtype=np.float64),
            "mean_sigma": np.tile(np.linspace(3.0, 1.0, 4, dtype=np.float64)[:, None], (1, 14)),
            "sem_sigma": np.full((4, 14), 0.1, dtype=np.float64),
            "counts_by_time": np.array([10, 10, 8, 6], dtype=np.int64),
            "n_trials": 10,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "belief_over_time.png"
            saved_path = plot_script.plot_belief_over_time(metrics, output_path, "Demo")
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
