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

from scripts.simulation import generate_data as generate_script  # noqa: E402
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402


class GenerateSimulationDataTests(unittest.TestCase):
    def test_parse_exploration_lengths(self) -> None:
        self.assertEqual(generate_script.parse_exploration_lengths("4"), [4])
        self.assertEqual(generate_script.parse_exploration_lengths("4,5"), [4, 5])
        with self.assertRaises(ValueError):
            generate_script.parse_exploration_lengths("-1")

    def test_build_model_spec_uses_current_fields_only(self) -> None:
        spec = generate_script.build_model_spec(
            biases="distance,class,tree",
            forgetting=True,
            fixed_beta_u=70,
            fixed_gamma_obs=1,
            sigma_max_cap=200,
        )

        self.assertEqual(spec["enabled_biases"], ("distance", "class", "tree"))
        self.assertTrue(spec["forgetting"])
        self.assertEqual(spec["fixed_beta_u"], 70.0)
        self.assertEqual(spec["fixed_gamma_obs"], 1.0)
        self.assertEqual(spec["sigma_max_cap"], 200.0)
        self.assertNotIn("update_mode", spec)
        self.assertNotIn("normalization", spec)

    def test_simulate_trial_fixed_length_returns_valid_sequences(self) -> None:
        spec = normalize_model_spec({"enabled_biases": ("distance", "side")})
        explore_params = generate_script.default_simulation_explore_params(spec)
        result = generate_script.simulate_trial_fixed_length(
            node_rewards=np.linspace(1.0, 6.0, 14, dtype=np.float64),
            explore_params=explore_params,
            choice_params=generate_script.DEFAULT_CHOICE_PARAMS,
            geom=build_geometry(l=1.0),
            model_spec=spec,
            exploration_length=3,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(len(result["fixation_seq"]), 3)
        self.assertTrue(all(1 <= int(node) <= 14 for node in result["fixation_seq"]))
        self.assertEqual(len(result["fix_prob_seq"]), 3)
        self.assertEqual(np.asarray(result["choice_probs"]).shape, (8,))
        self.assertEqual(len(result["chosen_path"]), 3)

    def test_simulate_dataframe_records_current_metadata(self) -> None:
        spec = normalize_model_spec({"enabled_biases": ("distance", "class", "tree")})
        df = pd.DataFrame(
            {
                "node_rewards": [
                    np.linspace(1.0, 6.0, 14, dtype=np.float64),
                    np.linspace(6.0, 1.0, 14, dtype=np.float64),
                ],
                "fixation_seq": [[1, 2], [3, 4]],
                "chosen_path": [(1, 2, 3), (4, 5, 6)],
                "trial_error": [0, 0],
                "condition": ["demo", "demo"],
            }
        )
        sim_df, metadata = generate_script.simulate_dataframe(
            df,
            dataset="demo",
            explore_params=generate_script.default_simulation_explore_params(spec),
            choice_params=generate_script.DEFAULT_CHOICE_PARAMS,
            model_spec=spec,
            exploration_length=2,
            seed=1,
        )

        self.assertEqual(len(sim_df), 2)
        self.assertIn("trial_uid", sim_df.columns)
        self.assertIn("source_trial_uid", sim_df.columns)
        self.assertIn("sim_fix_prob_seq", sim_df.columns)
        self.assertEqual(metadata["model_spec"], spec)
        self.assertNotIn("simulation_update_mode", sim_df.columns)
        self.assertNotIn("simulation_normalization", sim_df.columns)

    def test_output_paths_use_current_model_suffix(self) -> None:
        spec = normalize_model_spec({"enabled_biases": ()})
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path, metadata_path = generate_script.output_paths("Yaya_mask", tmpdir, spec)

        self.assertEqual(data_path.parent, Path(tmpdir))
        self.assertIn("__sim-bias-none_noise-additive-power__", data_path.name)
        self.assertNotIn("upd-single", data_path.name)
        self.assertNotIn("norm-raw", data_path.name)
        self.assertTrue(data_path.name.endswith("__sim_clean.joblib"))
        self.assertTrue(metadata_path.name.endswith("__sim_metadata.joblib"))

    def test_parser_does_not_expose_retired_model_options(self) -> None:
        parser = generate_script._build_parser()
        args = parser.parse_args([])

        for old_name in ("update_mode", "normalization", "observation_mode", "sigma_prior_mode", "sigma_prior"):
            self.assertFalse(hasattr(args, old_name), old_name)

    def test_run_single_simulation_writes_data_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir = root / "data"
            output_dir = root / "simulation"
            data_dir.mkdir()
            joblib.dump(
                pd.DataFrame(
                    {
                        "node_rewards": [np.linspace(1.0, 6.0, 14, dtype=np.float64)],
                        "fixation_seq": [[1, 2]],
                        "chosen_path": [(1, 2, 3)],
                        "trial_error": [0],
                        "condition": ["demo"],
                    }
                ),
                data_dir / "demo_clean.joblib",
            )

            data_path, metadata_path = generate_script.run_single_simulation(
                dataset="demo",
                data_dir=data_dir,
                output_dir=output_dir,
                biases="distance,class,tree",
                forgetting=False,
                exploration_policy="direct",
                lookahead_objective="sigma_confidence",
                exploration_length=2,
                seed=0,
            )

            self.assertTrue(data_path.exists())
            self.assertTrue(metadata_path.exists())
            self.assertEqual(len(joblib.load(data_path)), 1)
            self.assertEqual(joblib.load(metadata_path)["exploration_length"], 2)


if __name__ == "__main__":
    unittest.main()
