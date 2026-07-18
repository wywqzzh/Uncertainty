from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uncertainty.model.primitives import sigma_min_max_to_log_fraction
from uncertainty.model.descriptive.params import DEFAULT_MODEL_SPEC, DESCRIPTIVE_SIGMA_MAX_CAP
from uncertainty.outputs import fit_result_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.plotting import observation_noise as plot_script  # noqa: E402


def _noise_fields(
    sigma_min: float,
    sigma_max: float,
    prefix: str | None = None,
    gamma: float = 1.5,
) -> dict[str, float]:
    log_sigma_min, sigma_max_frac = sigma_min_max_to_log_fraction(
        sigma_min,
        sigma_max,
        DESCRIPTIVE_SIGMA_MAX_CAP,
    )
    if prefix is None:
        return {
            "log_sigma_min_obs": log_sigma_min,
            "sigma_max_frac_obs": sigma_max_frac,
            "gamma_obs": gamma,
        }
    return {
        f"log_sigma_min_obs_{prefix}": log_sigma_min,
        f"sigma_max_frac_obs_{prefix}": sigma_max_frac,
        "gamma_obs": gamma,
    }


def _init_sigma_fields(
    sigma_min_init: float,
    sigma_min_explore: float,
    sigma_max: float,
) -> dict[str, float]:
    log_min_init, sigma_max_frac = sigma_min_max_to_log_fraction(
        sigma_min_init,
        sigma_max,
        DESCRIPTIVE_SIGMA_MAX_CAP,
    )
    return {
        "log_sigma_min_obs_init": log_min_init,
        "log_sigma_min_obs_explore": float(np.log(sigma_min_explore)),
        "sigma_max_frac_obs": sigma_max_frac,
        "gamma_obs": 1.5,
    }


def _profile_fields(
    sigma_min: float = 0.1,
    sigma_max: float = 2.5,
    dmax: float = 5.0,
    gamma: float = 1.5,
) -> dict[str, float]:
    return {
        "log_sigma_min_obs": float(np.log(sigma_min)),
        "sigma_max_frac_obs": 0.5,
        "gamma_obs": gamma,
        "sigma_min_obs": sigma_min,
        "sigma_max_obs": sigma_max,
        "dmax": dmax,
    }


class PlotObsSigmaTests(unittest.TestCase):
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
                "--file-prefixes",
                "Yaya_mask,Xixi",
                "--update-modes",
                "single,separate",
                "--normalizations",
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

    def test_parser_matches_model_summary_style_inputs(self) -> None:
        parser = plot_script._build_parser()
        args = parser.parse_args([])

        self.assertFalse(hasattr(args, "params_path"))
        self.assertFalse(hasattr(args, "stage"))
        self.assertEqual(args.update_modes, "single,init_sigma,separate")

    def test_compute_obs_sigma_profile_returns_expected_shape(self) -> None:
        payload = {
            "params": {
                **_noise_fields(0.2, 2.5, "init"),
                **_noise_fields(0.3, 2.5, "explore"),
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
                **_noise_fields(0.25, 2.5, "init"),
                **_noise_fields(0.3, 2.5, "explore"),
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

    def test_compute_obs_sigma_profile_supports_single_update_mode_params(self) -> None:
        payload = {
            "params": _noise_fields(0.25, 2.5),
            "metadata": {"model_spec": {"update_mode": "single"}},
        }

        profile = plot_script.compute_obs_sigma_profile(
            payload=payload,
            fixation_node=3,
            stage="explore",
            l=1.0,
        )

        self.assertEqual(profile["stage"], "explore")
        self.assertAlmostEqual(profile["sigma_min_obs"], 0.25)
        self.assertAlmostEqual(profile["sigma_max_obs"], 2.5)

    def test_compute_obs_sigma_profile_supports_init_sigma_update_mode_params(self) -> None:
        payload = {
            "params": _init_sigma_fields(0.25, 0.30, 2.5),
            "metadata": {"model_spec": {"update_mode": "init_sigma"}},
        }

        init_profile = plot_script.compute_obs_sigma_profile(
            payload=payload,
            fixation_node=0,
            stage="init",
            l=1.0,
        )
        explore_profile = plot_script.compute_obs_sigma_profile(
            payload=payload,
            fixation_node=3,
            stage="explore",
            l=1.0,
        )

        self.assertAlmostEqual(init_profile["sigma_min_obs"], 0.25)
        self.assertAlmostEqual(explore_profile["sigma_min_obs"], 0.30)
        self.assertAlmostEqual(
            init_profile["sigma_max_frac_obs"],
            explore_profile["sigma_max_frac_obs"],
        )

    def test_output_path_supports_fixed_sigma_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            figs_dir = Path(tmpdir)
            resolved = plot_script._output_path_for_task(
                figs_dir,
                "demo",
                "lbfgsb",
                "separate",
                "raw",
                "side",
                "fixed",
                3.0,
                3,
                7,
            )
            self.assertIn("spf-3.0-", resolved.name)
            self.assertIn("fit-seed-7", resolved.name)

    def test_stages_for_update_mode(self) -> None:
        self.assertEqual(plot_script._stages_for_update_mode("single"), ("explore",))
        self.assertEqual(plot_script._stages_for_update_mode("init_sigma"), ("init", "explore"))
        self.assertEqual(plot_script._stages_for_update_mode("separate"), ("init", "explore"))

    def test_plot_obs_sigma_profile_creates_output_file(self) -> None:
        profile = {
            "fixation_node": 3,
            "stage": "explore",
            **_profile_fields(),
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
                **_noise_fields(0.25, 2.5, "init"),
                **_noise_fields(0.3, 2.5, "explore"),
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
            **_profile_fields(),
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

    def test_plot_obs_sigma_profile_displays_true_profile_params(self) -> None:
        base_profile = {
            "fixation_node": 3,
            "stage": "explore",
            **_profile_fields(),
            "node_ids": np.arange(1, 15, dtype=np.int64),
            "coords": np.zeros((14, 2), dtype=np.float64),
            "distances": np.linspace(0.0, 2.0, 14, dtype=np.float64),
            "obs_sigma": np.ones(14, dtype=np.float64),
            "all_coords": np.zeros((15, 2), dtype=np.float64),
        }
        profile = {
            **base_profile,
            "true_profile": {
                **base_profile,
                **_profile_fields(0.2, 2.0),
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "obs_sigma_true_params.png"
            saved_path = plot_script.plot_obs_sigma_profile(profile, output_path, "Demo", trim_largest=0)
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())

    def test_plot_obs_sigma_profile_formats_xticks(self) -> None:
        profile = {
            "fixation_node": 3,
            "stage": "explore",
            **_profile_fields(dmax=6.789012),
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

    def test_plot_obs_sigma_profiles_creates_two_panel_output(self) -> None:
        base_profile = {
            "fixation_node": 3,
            **_profile_fields(),
            "node_ids": np.arange(1, 15, dtype=np.int64),
            "coords": np.zeros((14, 2), dtype=np.float64),
            "distances": np.linspace(0.0, 2.0, 14, dtype=np.float64),
            "obs_sigma": np.ones(14, dtype=np.float64),
            "all_coords": np.zeros((15, 2), dtype=np.float64),
        }
        profiles = [
            {**base_profile, "stage": "init", "fixation_node": 0, "sigma_prior": 1.0},
            {**base_profile, "stage": "explore"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "obs_sigma_two_panel.png"
            saved_path = plot_script.plot_obs_sigma_profiles(profiles, output_path, "Demo", trim_largest=0)
            self.assertEqual(saved_path, output_path)
            self.assertTrue(output_path.exists())


if __name__ == "__main__":
    unittest.main()
