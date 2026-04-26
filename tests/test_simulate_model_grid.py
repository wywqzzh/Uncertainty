from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model.geometry import build_geometry
from model.utils import model_spec_suffix, normalize_model_spec


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "1.simulate_model_grid.py"
SPEC = importlib.util.spec_from_file_location("simulate_model_grid", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
simulate_script = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = simulate_script
SPEC.loader.exec_module(simulate_script)


class SimulateModelGridTests(unittest.TestCase):
    def test_parse_exploration_lengths_broadcasts_or_matches_datasets(self) -> None:
        datasets = ["Yaya_mask", "Xixi"]

        self.assertEqual(
            simulate_script.parse_exploration_lengths("4", datasets),
            {"Yaya_mask": 4, "Xixi": 4},
        )
        self.assertEqual(
            simulate_script.parse_exploration_lengths("4,5", datasets),
            {"Yaya_mask": 4, "Xixi": 5},
        )
        with self.assertRaises(ValueError):
            simulate_script.parse_exploration_lengths("4,5,6", datasets)

    def test_default_simulation_explore_params_are_local_to_script(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "init_sigma",
                "normalization": "raw",
                "enabled_biases": ("side", "switch", "class"),
            }
        )

        params = simulate_script.default_simulation_explore_params(spec)

        self.assertEqual(params["mu_prior"], 3.5)
        self.assertIn("sigma_min_init", params)
        self.assertIn("sigma_min_explore", params)
        self.assertIn("alpha_obs", params)
        self.assertIn("beta_side", params)
        self.assertIn("beta_switch", params)
        self.assertIn("beta_class1", params)

    def test_simulate_trial_fixed_length_returns_valid_sequences(self) -> None:
        spec = normalize_model_spec(
            {"update_mode": "single", "normalization": "raw", "enabled_biases": ("side",)}
        )
        explore_params, choice_params = simulate_script.get_simulation_params("demo", spec)
        result = simulate_script.simulate_trial_fixed_length(
            node_rewards=np.linspace(-1.0, 1.0, 14, dtype=np.float64),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=build_geometry(l=1.0),
            model_spec=spec,
            exploration_length=3,
            rng=np.random.default_rng(0),
        )

        self.assertEqual(len(result["fixation_seq"]), 3)
        self.assertTrue(all(1 <= int(node) <= 14 for node in result["fixation_seq"]))
        self.assertEqual(len(result["chosen_path"]), 3)
        self.assertEqual(len(result["fix_prob_seq"]), 3)
        self.assertEqual(np.asarray(result["choice_probs"]).shape, (8,))

    def test_simulate_dataframe_supports_global_scaling_metadata(self) -> None:
        spec = normalize_model_spec(
            {
                "update_mode": "separate",
                "normalization": "global_scaling",
                "enabled_biases": ("side", "switch", "class"),
            }
        )
        df = pd.DataFrame(
            {
                "node_rewards": [
                    np.linspace(0.0, 13.0, 14, dtype=np.float64),
                    np.linspace(13.0, 0.0, 14, dtype=np.float64),
                ],
                "fixation_seq": [[1, 2], [3, 4]],
                "chosen_path": [(1, 2, 3), (4, 5, 6)],
                "trial_error": [0, 0],
                "condition": ["demo", "demo"],
            }
        )
        explore_params, choice_params = simulate_script.get_simulation_params("demo", spec)

        sim_df, metadata = simulate_script.simulate_dataframe(
            df=df,
            dataset="demo",
            explore_params=explore_params,
            choice_params=choice_params,
            model_spec=spec,
            exploration_length=2,
            seed=1,
        )

        self.assertEqual(len(sim_df), 2)
        self.assertIn("trial_uid", sim_df.columns)
        self.assertIn("source_trial_uid", sim_df.columns)
        self.assertIn("sim_fix_prob_seq", sim_df.columns)
        self.assertIsNotNone(metadata["normalization_stats"])
        self.assertEqual(metadata["model_spec"]["normalization"], "global_scaling")

    def test_output_paths_use_model_spec_subdirectory(self) -> None:
        spec = normalize_model_spec({"update_mode": "single", "normalization": "raw", "enabled_biases": ()})
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path, metadata_path = simulate_script.output_paths("Yaya_mask", tmpdir, spec)

        self.assertIn(model_spec_suffix(spec), str(data_path))
        self.assertTrue(data_path.name.endswith("_sim_clean.joblib"))
        self.assertTrue(metadata_path.name.endswith("_sim_metadata.joblib"))


if __name__ == "__main__":
    unittest.main()
