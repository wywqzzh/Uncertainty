from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "2.fit_subject_stages.py"
SPEC = importlib.util.spec_from_file_location("fit_subject_stages", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
fit_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fit_script)


class FitScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data_path = Path("data") / "explorationEyeTrackDemo_yy250402_clean.joblib"

    def test_parser_accepts_optimizer_argument(self) -> None:
        parser = fit_script._build_parser()
        args = parser.parse_args(["--optimizer", "de"])
        self.assertEqual(args.optimizer, "de")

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
                backend="numpy",
                n_jobs=2,
            )
            self.assertTrue(np.isfinite(exploration["ll"]))
            self.assertTrue((output_dir / "subset_lbfgsb_exploration_params.joblib").exists())
            self.assertTrue((output_dir / "subset_lbfgsb_exploration_belief.joblib").exists())

            belief_payload = joblib.load(output_dir / "subset_lbfgsb_exploration_belief.joblib")
            self.assertEqual(len(belief_payload["belief_trajs"]), len(subset))
            self.assertEqual(len(belief_payload["final_beliefs"]), len(subset))
            self.assertEqual(belief_payload["metadata"]["trial_id_column"], "trial_uid")
            self.assertEqual(belief_payload["trial_ids"], [1, 2, 3, 4, 5, 6, 7, 8])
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
                backend="numpy",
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
                backend="numpy",
                n_jobs=2,
            )

            self.assertTrue(np.isfinite(stopping["ll"]))
            self.assertTrue(np.isfinite(choice["ll"]))
            self.assertTrue((output_dir / "subset_lbfgsb_stopping_params.joblib").exists())
            self.assertTrue((output_dir / "subset_lbfgsb_choice_params.joblib").exists())


if __name__ == "__main__":
    unittest.main()
