from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from uncertainty.model.descriptive.params import DEFAULT_MODEL_SPEC
from uncertainty.outputs import fit_result_path, fit_result_stem


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_subject_stages as fit_script  # noqa: E402


class FitScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data_path = Path("data") / "explorationEyeTrackDemo_yy250402_clean.joblib"

    def test_parser_accepts_optimizer_argument(self) -> None:
        parser = fit_script._build_parser()
        args = parser.parse_args(["--optimizer", "de"])
        self.assertEqual(args.optimizer, "de")

    def test_parser_accepts_model_family_arguments(self) -> None:
        parser = fit_script._build_parser()
        args = parser.parse_args(
            [
                "--update-mode",
                "single",
                "--normalization",
                "raw",
                "--biases",
                "side",
                "--sigma-prior-mode",
                "fixed",
                "--sigma-prior",
                "3.0",
                "--observation-mode",
                "sampled_mean",
                "--observation-samples",
                "7",
                "--observation-seed",
                "11",
                "--fit-stopping",
            ]
        )
        self.assertEqual(args.update_mode, "single")
        self.assertEqual(args.normalization, "raw")
        self.assertEqual(args.biases, "side")
        self.assertEqual(args.sigma_prior_mode, "fixed")
        self.assertAlmostEqual(args.sigma_prior, 3.0)
        self.assertEqual(args.observation_mode, "sampled_mean")
        self.assertEqual(args.observation_samples, 7)
        self.assertEqual(args.observation_seed, 11)
        self.assertTrue(args.fit_stopping)

    def test_load_subject_trials_all_and_correct_only(self) -> None:
        trials_all, metadata_all = fit_script.load_subject_trials(self.data_path, trial_filter="all")
        trials_correct, metadata_correct = fit_script.load_subject_trials(
            self.data_path,
            trial_filter="correct_only",
        )

        self.assertEqual(len(trials_all), 739)
        self.assertEqual(len(trials_correct), 521)
        self.assertEqual(metadata_all["n_trials"], 739)
        self.assertEqual(metadata_correct["n_trials"], 521)
        self.assertEqual(metadata_all["trial_id_column"], "trial_uid")
        self.assertIsInstance(trials_all[0]["chosen_path"], tuple)
        self.assertEqual(trials_all[0]["node_rewards"].shape, (14,))
        self.assertEqual(trials_all[0]["trial_id"], 1)
        self.assertEqual(trials_all[1]["trial_id"], 2)

    def test_fit_stages_write_expected_joblib_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            full_df = joblib.load(self.data_path)
            subset = full_df.iloc[:8].copy()
            subset_path = output_dir / "subset.joblib"
            joblib.dump(subset, subset_path, compress=3)

            exploration = fit_script.fit_exploration_stage(
                joblib_path=subset_path,
                output_dir=output_dir,
                init_explore_params=fit_script.DEFAULT_EXPLORE_PARAMS,
                n_restarts=1,
                seed=0,
                trial_filter="all",
                l=1.0,
                optimizer="lbfgsb",
                backend="numba",
                n_jobs=2,
            )
            self.assertTrue(np.isfinite(exploration["ll"]))
            belief_path = fit_result_path(output_dir, subset_path, "lbfgsb", DEFAULT_MODEL_SPEC, "exploration_belief")
            params_path = fit_result_path(output_dir, subset_path, "lbfgsb", DEFAULT_MODEL_SPEC, "exploration_params")
            self.assertTrue(params_path.exists())
            self.assertTrue(belief_path.exists())

            belief_payload = joblib.load(belief_path)
            self.assertEqual(len(belief_payload["belief_trajs"]), len(subset))
            self.assertEqual(len(belief_payload["final_beliefs"]), len(subset))
            self.assertEqual(belief_payload["metadata"]["trial_id_column"], "trial_uid")
            self.assertEqual(belief_payload["metadata"]["model_spec"], DEFAULT_MODEL_SPEC)
            self.assertEqual(belief_payload["trial_ids"], [1, 2, 3, 4, 5, 6, 7, 8])
            self.assertIsNone(belief_payload["exploration_scaler"])
            np.testing.assert_allclose(
                belief_payload["final_beliefs"][0]["mu"],
                belief_payload["belief_trajs"][0]["mu_traj"][-1],
            )
            np.testing.assert_allclose(
                belief_payload["final_beliefs"][0]["sigma_path"],
                belief_payload["belief_trajs"][0]["sigma_path_traj"][-1],
            )

            stopping = fit_script.fit_stopping_stage(
                joblib_path=subset_path,
                output_dir=output_dir,
                init_stop_params=fit_script.DEFAULT_STOP_PARAMS,
                n_restarts=1,
                seed=0,
                trial_filter="all",
                optimizer="lbfgsb",
                backend="numba",
                n_jobs=2,
            )
            choice = fit_script.fit_choice_stage(
                joblib_path=subset_path,
                output_dir=output_dir,
                init_choice_params=fit_script.DEFAULT_CHOICE_PARAMS,
                n_restarts=1,
                seed=0,
                trial_filter="all",
                l=1.0,
                optimizer="lbfgsb",
                backend="numba",
                n_jobs=2,
            )

            self.assertTrue(np.isfinite(stopping["ll"]))
            self.assertTrue(np.isfinite(choice["ll"]))
            self.assertTrue(fit_result_path(output_dir, subset_path, "lbfgsb", DEFAULT_MODEL_SPEC, "stopping_params").exists())
            self.assertTrue(fit_result_path(output_dir, subset_path, "lbfgsb", DEFAULT_MODEL_SPEC, "choice_params").exists())

    def test_fit_stages_write_fixed_sigma_prefix_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            fixed_spec = {
                "update_mode": "separate",
                "normalization": "global_scaling",
                "enabled_biases": ("side", "switch", "class"),
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": 4.5,
            }
            full_df = joblib.load(self.data_path)
            subset = full_df.iloc[:8].copy()
            subset_path = output_dir / "subset.joblib"
            joblib.dump(subset, subset_path, compress=3)

            exploration = fit_script.fit_exploration_stage(
                joblib_path=subset_path,
                output_dir=output_dir,
                init_explore_params=fit_script.get_default_explore_params(fixed_spec),
                n_restarts=1,
                seed=0,
                trial_filter="all",
                l=1.0,
                optimizer="lbfgsb",
                backend="numba",
                n_jobs=1,
                model_spec=fixed_spec,
            )
            self.assertTrue(np.isfinite(exploration["ll"]))
            self.assertTrue(fit_result_path(output_dir, subset_path, "lbfgsb", fixed_spec, "exploration_params").exists())
            self.assertTrue(fit_result_path(output_dir, subset_path, "lbfgsb", fixed_spec, "exploration_belief").exists())
            self.assertIn("spf-4.5-", fit_result_stem(subset_path, "lbfgsb", fixed_spec))

    def test_fit_stage_writes_global_scaling_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            global_scaling_spec = {
                "update_mode": "separate",
                "normalization": "global_scaling",
                "enabled_biases": ("side", "switch", "class"),
            }
            full_df = joblib.load(self.data_path)
            subset = full_df.iloc[:8].copy()
            subset_path = output_dir / "subset.joblib"
            joblib.dump(subset, subset_path, compress=3)

            exploration = fit_script.fit_exploration_stage(
                joblib_path=subset_path,
                output_dir=output_dir,
                init_explore_params=fit_script.get_default_explore_params(
                    global_scaling_spec
                ),
                n_restarts=1,
                seed=0,
                trial_filter="all",
                l=1.0,
                optimizer="lbfgsb",
                backend="numba",
                n_jobs=1,
                model_spec=global_scaling_spec,
            )
            self.assertTrue(np.isfinite(exploration["ll"]))
            belief_payload = joblib.load(
                fit_result_path(output_dir, subset_path, "lbfgsb", global_scaling_spec, "exploration_belief")
            )
            params_payload = joblib.load(
                fit_result_path(output_dir, subset_path, "lbfgsb", global_scaling_spec, "exploration_params")
            )
            self.assertIsInstance(belief_payload["exploration_scaler"], dict)
            self.assertEqual(belief_payload["exploration_scaler"]["mean"].shape, (3,))
            self.assertEqual(params_payload["metadata"]["model_spec"]["normalization"], "global_scaling")


if __name__ == "__main__":
    unittest.main()
