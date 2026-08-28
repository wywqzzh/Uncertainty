from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uncertainty.model.descriptive.params import DEFAULT_MODEL_SPEC
from uncertainty.outputs import fit_result_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.plotting import belief_over_time as plot_script  # noqa: E402


class PlotUncertaintyOverTimeTests(unittest.TestCase):
    def test_result_path_resolution_uses_flat_model_spec_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            target = fit_result_path(output_dir, "demo", "lbfgsb", DEFAULT_MODEL_SPEC, 7)
            target.touch()

            resolved = plot_script._fit_result_path_from_prefix(
                "demo",
                "lbfgsb",
                output_dir,
                DEFAULT_MODEL_SPEC["update_mode"],
                DEFAULT_MODEL_SPEC["normalization"],
                "side,switch,class",
                DEFAULT_MODEL_SPEC["sigma_prior_mode"],
                DEFAULT_MODEL_SPEC["sigma_prior_value"],
                7,
            )
            self.assertEqual(resolved, target)

    def test_figure_dir_is_flat(self) -> None:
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

            self.assertEqual(resolved, figs_dir)

    def test_parser_accepts_comma_separated_grid_values(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args(
            [
                "--file-prefix",
                "Yaya_mask,Xixi",
                "--update-mode",
                "single",
                "--normalization",
                "raw,stepwise_zscore",
                "--biases",
                "side,switch,class;side;none",
            ]
        )

        self.assertEqual(args.file_prefixes, "Yaya_mask,Xixi")
        self.assertEqual(args.update_modes, "single")
        self.assertEqual(args.normalizations, "raw,stepwise_zscore")
        self.assertEqual(plot_script._parse_bias_specs(args.biases), ["side,switch,class", "side", "none"])
        self.assertEqual(args.sigma_prior_mode, "learn")

        with self.assertRaises(ValueError):
            plot_script._parse_choice_values("single,separate", ("single",), "update_mode")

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

    def test_compute_chosen_path_uncertainty_aligns_trials_and_positions(self) -> None:
        trial_one_sigma = np.vstack(
            [
                np.arange(1.0, 15.0, dtype=np.float64),
                np.arange(2.0, 16.0, dtype=np.float64),
            ]
        )
        trial_two_sigma = np.vstack(
            [
                np.arange(11.0, 25.0, dtype=np.float64),
            ]
        )
        belief_payload = {
            "trial_ids": [20, 10],
            "belief_trajs": [
                {"trial_id": 20, "sigma_traj": trial_two_sigma},
                {"trial_id": 10, "sigma_traj": trial_one_sigma},
            ],
        }
        chosen_paths = {
            10: (1, 3, 7),
            20: (2, 6, 14),
        }

        metrics = plot_script.compute_chosen_path_uncertainty_over_time(
            belief_payload,
            chosen_paths,
            sigma_prior=5.0,
        )

        np.testing.assert_array_equal(metrics["time_index"], [-1, 0, 1])
        np.testing.assert_array_equal(metrics["counts_by_time"], [2, 2, 1])
        np.testing.assert_allclose(metrics["mean_sigma"][0], [5.0, 5.0, 5.0])
        np.testing.assert_allclose(
            metrics["mean_sigma"][1],
            [(12.0 + 1.0) / 2.0, (16.0 + 3.0) / 2.0, (24.0 + 7.0) / 2.0],
        )
        np.testing.assert_allclose(metrics["mean_sigma"][2], [2.0, 4.0, 8.0])
        np.testing.assert_allclose(metrics["sem_sigma"][2], [0.0, 0.0, 0.0])

    def test_compute_chosen_path_uncertainty_rejects_missing_trial(self) -> None:
        belief_payload = {
            "trial_ids": [1],
            "belief_trajs": [
                {
                    "trial_id": 1,
                    "sigma_traj": np.ones((1, 14), dtype=np.float64),
                }
            ],
        }
        with self.assertRaisesRegex(KeyError, "trial_id=1"):
            plot_script.compute_chosen_path_uncertainty_over_time(
                belief_payload,
                {},
            )

    def test_sparse_time_ticks_preserves_endpoints(self) -> None:
        time_index = np.arange(-1, 30, dtype=np.int64)
        ticks = plot_script._sparse_time_ticks(time_index, max_ticks=10)
        self.assertLessEqual(ticks.size, 10)
        self.assertEqual(int(ticks[0]), -1)
        self.assertEqual(int(ticks[-1]), 29)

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
