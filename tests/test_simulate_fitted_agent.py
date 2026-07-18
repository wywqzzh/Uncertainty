from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.simulation import simulate_fitted_agent as fitted_script  # noqa: E402
from uncertainty.task import LEGAL_PATHS, build_geometry  # noqa: E402
from uncertainty.model.descriptive.params import (  # noqa: E402
    DESCRIPTIVE_SIGMA_MAX_CAP,
    normalize_model_spec,
)
from uncertainty.model.primitives import sigma_min_max_to_log_fraction  # noqa: E402
from uncertainty.outputs import DESCRIPTIVE_FIT_SCHEMA_VERSION  # noqa: E402


def _demo_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "condition": ["demo-a", "demo-b", "demo-c"],
            "node_rewards": [
                np.linspace(0.0, 13.0, 14, dtype=np.float64),
                np.linspace(13.0, 0.0, 14, dtype=np.float64),
                np.asarray([2, 1, 9, 0, 8, 3, 4, 5, 7, 6, 10, 11, 12, 13], dtype=np.float64),
            ],
            "fixation_seq": [[1, 2], [3], [4, 5, 6]],
            "chosen_path": [LEGAL_PATHS[0], LEGAL_PATHS[1], LEGAL_PATHS[2]],
            "trial_error": [0, 0, 1],
        }
    )


def _demo_params() -> tuple[dict, dict, dict]:
    log_sigma_min, sigma_max_frac = sigma_min_max_to_log_fraction(
        1.0, 2.5, DESCRIPTIVE_SIGMA_MAX_CAP,
    )
    spec = normalize_model_spec(
        {
            "update_mode": "single",
            "normalization": "raw",
            "enabled_biases": ("side",),
        }
    )
    explore_params = {
        "mu_prior": 3.5,
        "sigma_prior": 10.0,
        "log_sigma_min_obs": log_sigma_min,
        "sigma_max_frac_obs": sigma_max_frac,
        "gamma_obs": 1.5,
        "beta_v": 0.2,
        "beta_u": 0.1,
        "beta_d": 0.05,
        "beta_side": 0.25,
    }
    choice_params = {
        "beta_choice_v": 1.0,
        "beta_choice_u": -0.2,
    }
    return spec, explore_params, choice_params


def _demo_sampled_mean_params() -> tuple[dict, dict, dict]:
    log_min_init, max_frac_init = sigma_min_max_to_log_fraction(
        0.8, 2.5, DESCRIPTIVE_SIGMA_MAX_CAP,
    )
    log_min_explore, max_frac_explore = sigma_min_max_to_log_fraction(
        1.2, 2.5, DESCRIPTIVE_SIGMA_MAX_CAP,
    )
    spec = normalize_model_spec(
        {
            "update_mode": "separate",
            "normalization": "raw",
            "enabled_biases": (),
            "observation_mode": "sampled_mean",
            "observation_samples": 4,
            "observation_seed": 5,
        }
    )
    explore_params = {
        "mu_prior": 3.5,
        "sigma_prior": 6.0,
        "log_sigma_min_obs_init": log_min_init,
        "sigma_max_frac_obs_init": max_frac_init,
        "log_sigma_min_obs_explore": log_min_explore,
        "sigma_max_frac_obs_explore": max_frac_explore,
        "gamma_obs": 1.5,
        "beta_v": 0.4,
        "beta_u": 0.2,
        "beta_d": 0.1,
    }
    choice_params = {
        "beta_choice_v": 1.0,
        "beta_choice_u": -0.1,
    }
    return spec, explore_params, choice_params


def _write_demo_inputs(root: Path) -> tuple[Path, Path]:
    spec, explore_params, choice_params = _demo_params()
    data_dir = root / "data"
    fit_dir = root / "fit"
    data_dir.mkdir(parents=True)
    fit_dir.mkdir(parents=True)

    joblib.dump(_demo_dataframe(), data_dir / "demo_clean.joblib")
    joblib.dump(
        {
            "schema_version": DESCRIPTIVE_FIT_SCHEMA_VERSION,
            "status": "complete",
            "dataset": {},
            "run": {"model_spec": spec},
            "exploration": {"params": explore_params},
            "stopping": None,
            "choice": {"params": choice_params},
        },
        fit_dir / "demo_de_lbfgsb_demo_spec_fit-seed-0.joblib",
    )
    return data_dir, root / "fit"


def _assert_sim_fields_equal(testcase: unittest.TestCase, left: pd.DataFrame, right: pd.DataFrame) -> None:
    simple_columns = ["trial_uid", "condition", "source_fixation_seq", "source_chosen_path", "fixation_seq", "chosen_path", "reward"]
    for column in simple_columns:
        testcase.assertEqual(list(left[column]), list(right[column]), column)
    array_columns = ["choice_probs", "mu_traj", "sigma_traj", "mu_path_traj", "sigma_path_traj"]
    for column in array_columns:
        for left_value, right_value in zip(left[column], right[column], strict=True):
            np.testing.assert_array_equal(left_value, right_value, err_msg=column)


class SimulateFittedAgentTests(unittest.TestCase):
    def test_parse_datasets_strips_clean_suffix(self) -> None:
        self.assertEqual(
            fitted_script.parse_datasets("Yaya_mask_clean, Xixi"),
            ["Yaya_mask", "Xixi"],
        )

    def test_simulate_dataframe_keeps_source_lengths_and_belief_shapes(self) -> None:
        spec, explore_params, choice_params = _demo_params()
        sim_df = fitted_script.simulate_dataframe(
            df=_demo_dataframe(),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=build_geometry(l=1.0),
            model_spec=spec,
            seed=0,
        )

        self.assertEqual(list(sim_df.columns), fitted_script.OUTPUT_COLUMNS)
        legal_paths = {tuple(path) for path in LEGAL_PATHS}
        for row in sim_df.itertuples(index=False):
            n_fixations = len(row.source_fixation_seq)
            self.assertEqual(len(row.fixation_seq), n_fixations)
            self.assertEqual(row.mu_traj.shape[0], n_fixations + 1)
            self.assertEqual(row.sigma_traj.shape, row.mu_traj.shape)
            self.assertEqual(row.mu_path_traj.shape[0], n_fixations + 1)
            self.assertEqual(row.sigma_path_traj.shape, row.mu_path_traj.shape)
            self.assertEqual(row.mu_traj.shape[1], 14)
            self.assertEqual(row.mu_path_traj.shape[1], 8)
            self.assertIn(tuple(row.chosen_path), legal_paths)

    def test_fixed_seed_reproduces_simulated_fields(self) -> None:
        spec, explore_params, choice_params = _demo_params()
        kwargs = dict(
            df=_demo_dataframe(),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=build_geometry(l=1.0),
            model_spec=spec,
            seed=123,
        )
        first = fitted_script.simulate_dataframe(**kwargs)
        second = fitted_script.simulate_dataframe(**kwargs)

        _assert_sim_fields_equal(self, first, second)

    def test_sampled_mean_observation_mode_is_reproducible(self) -> None:
        spec, explore_params, choice_params = _demo_sampled_mean_params()
        kwargs = dict(
            df=_demo_dataframe(),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=build_geometry(l=1.0),
            model_spec=spec,
            seed=321,
        )
        first = fitted_script.simulate_dataframe(**kwargs)
        second = fitted_script.simulate_dataframe(**kwargs)

        _assert_sim_fields_equal(self, first, second)
        for value in first["mu_traj"]:
            self.assertTrue(np.all(np.isfinite(value)))

    def test_small_integration_writes_only_one_joblib_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir, fit_dir = _write_demo_inputs(root)
            output_dir = root / "out"

            sim_df, out_path, summary = fitted_script.simulate_dataset(
                dataset="demo",
                data_dir=data_dir,
                fit_dir=fit_dir,
                output_dir=output_dir,
                model_spec_suffix="demo_spec",
                seed=7,
                trial_filter="correct_only",
            )

            self.assertEqual(out_path, output_dir / "demo_fitted_agent_sim.joblib")
            self.assertTrue(out_path.exists())
            self.assertEqual(sorted(path.name for path in output_dir.glob("*.joblib")), ["demo_fitted_agent_sim.joblib"])
            self.assertEqual(len(sim_df), 2)
            self.assertEqual(int(summary["n_trials"]), 2)

            saved = joblib.load(out_path)
            self.assertIsInstance(saved, pd.DataFrame)
            self.assertEqual(list(saved.columns), fitted_script.OUTPUT_COLUMNS)

    def test_parser_accepts_required_cli_options(self) -> None:
        parser = fitted_script._build_parser()
        args = parser.parse_args(
            [
                "--datasets",
                "demo",
                "--fit-dir",
                "fit",
                "--output-dir",
                "out",
                "--model-spec-suffix",
                "spec",
                "--choice-policy",
                "argmax",
                "--seed",
                "9",
            ]
        )

        self.assertEqual(args.datasets, "demo")
        self.assertEqual(args.model_spec_suffix, "spec")
        self.assertEqual(args.choice_policy, "argmax")
        self.assertEqual(args.seed, 9)


if __name__ == "__main__":
    unittest.main()
