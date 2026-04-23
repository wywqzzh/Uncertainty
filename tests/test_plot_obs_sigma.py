from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "3.2.plot_obs_sigma.py"
SPEC = importlib.util.spec_from_file_location("plot_obs_sigma", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
plot_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plot_script)


class PlotObsSigmaTests(unittest.TestCase):
    def test_compute_obs_sigma_profile_returns_expected_shape(self) -> None:
        payload = {
            "params": {
                "sigma_min_init": 0.2,
                "alpha_obs_init": 0.1,
                "sigma_min_explore": 0.3,
                "alpha_obs_explore": 0.2,
            }
        }

        profile = plot_script.compute_obs_sigma_profile(
            payload=payload,
            fixation_node=3,
            stage="explore",
            l=1.0,
        )

        self.assertEqual(profile["fixation_node"], 3)
        self.assertEqual(profile["stage"], "explore")
        self.assertEqual(profile["obs_sigma"].shape, (14,))
        self.assertEqual(profile["distances"].shape, (14,))
        self.assertEqual(profile["coords"].shape, (14, 2))
        self.assertTrue(np.all(profile["obs_sigma"] > 0.0))

    def test_compute_obs_sigma_profile_supports_init_stage(self) -> None:
        payload = {
            "params": {
                "sigma_min_init": 0.25,
                "alpha_obs_init": 0.15,
                "sigma_min_explore": 0.3,
                "alpha_obs_explore": 0.2,
            }
        }

        profile = plot_script.compute_obs_sigma_profile(
            payload=payload,
            fixation_node=0,
            stage="init",
            l=1.0,
        )

        self.assertEqual(profile["fixation_node"], 0)
        self.assertEqual(profile["stage"], "init")
        self.assertEqual(profile["obs_sigma"].shape, (14,))
        self.assertTrue(np.all(profile["obs_sigma"] > 0.0))

    def test_plot_obs_sigma_profile_creates_output_file(self) -> None:
        profile = {
            "fixation_node": 3,
            "stage": "explore",
            "sigma_min": 0.1,
            "alpha_obs": 1.0,
            "node_ids": np.arange(1, 15, dtype=np.int64),
            "coords": np.column_stack(
                [np.linspace(-1.0, 1.0, 14, dtype=np.float64), np.linspace(1.0, -1.0, 14, dtype=np.float64)]
            ),
            "distances": np.linspace(0.0, 2.0, 14, dtype=np.float64),
            "obs_sigma": np.linspace(0.1, 1.4, 14, dtype=np.float64),
            "all_coords": np.vstack(
                [
                    np.array([[0.0, 0.0]], dtype=np.float64),
                    np.column_stack(
                        [
                            np.linspace(-1.0, 1.0, 14, dtype=np.float64),
                            np.linspace(1.0, -1.0, 14, dtype=np.float64),
                        ]
                    ),
                ]
            ),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "obs_sigma.png"
            saved_path = plot_script.plot_obs_sigma_profile(
                profile,
                output_path,
                "Demo",
            )
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())

    def test_compute_obs_sigma_profile_keeps_sigma_prior_for_init_stage(self) -> None:
        payload = {
            "params": {
                "sigma_prior": 1.5,
                "sigma_min_init": 0.25,
                "alpha_obs_init": 0.15,
                "sigma_min_explore": 0.3,
                "alpha_obs_explore": 0.2,
            }
        }

        profile = plot_script.compute_obs_sigma_profile(
            payload=payload,
            fixation_node=0,
            stage="init",
            l=1.0,
        )

        self.assertEqual(profile["fixation_node"], 0)
        self.assertEqual(profile["stage"], "init")
        self.assertAlmostEqual(profile["sigma_prior"], 1.5)

    def test_plot_obs_sigma_profile_accepts_trim_largest(self) -> None:
        profile = {
            "fixation_node": 3,
            "stage": "explore",
            "sigma_min": 0.1,
            "alpha_obs": 1.0,
            "node_ids": np.arange(1, 15, dtype=np.int64),
            "coords": np.zeros((14, 2), dtype=np.float64),
            "distances": np.array([0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=np.float64),
            "obs_sigma": np.ones(14, dtype=np.float64),
            "all_coords": np.zeros((15, 2), dtype=np.float64),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "obs_sigma_trimmed.png"
            saved_path = plot_script.plot_obs_sigma_profile(
                profile,
                output_path,
                "Demo",
                trim_largest=3,
            )
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())

    def test_plot_obs_sigma_profile_formats_xticks(self) -> None:
        profile = {
            "fixation_node": 3,
            "stage": "explore",
            "sigma_min": 0.1,
            "alpha_obs": 1.0,
            "node_ids": np.arange(1, 15, dtype=np.int64),
            "coords": np.zeros((14, 2), dtype=np.float64),
            "distances": np.array(
                [0.0, 0.123456, 0.123456, 1.234567, 1.234567, 2.345678, 2.345678, 3.456789, 3.456789, 4.56789, 4.56789, 5.678901, 5.678901, 6.789012],
                dtype=np.float64,
            ),
            "obs_sigma": np.ones(14, dtype=np.float64),
            "all_coords": np.zeros((15, 2), dtype=np.float64),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "obs_sigma_ticks.png"
            saved_path = plot_script.plot_obs_sigma_profile(profile, output_path, "Demo", trim_largest=0)
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
