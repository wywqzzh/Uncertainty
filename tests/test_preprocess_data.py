from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data import preprocess_data as preprocess_script  # noqa: E402
from uncertainty.paths import PROCESSED_DATA_DIR  # noqa: E402


class PreprocessDataTests(unittest.TestCase):
    def test_parse_args_accepts_explicit_input_and_output(self) -> None:
        args = preprocess_script.parse_args(
            [
                "--input-csv",
                "data/interim/Xixi_new_merged.csv",
                "--output-joblib",
                "data/processed/custom.joblib",
            ]
        )

        self.assertEqual(args.input_csv, Path("data/interim/Xixi_new_merged.csv"))
        self.assertEqual(args.output_joblib, Path("data/processed/custom.joblib"))

    def test_derive_clean_joblib_path_from_merged_csv(self) -> None:
        path = preprocess_script.derive_clean_joblib_path(
            Path("data") / "eyeMovement_Yaya_20sessions_merged.csv"
        )

        self.assertEqual(
            path,
            PROCESSED_DATA_DIR / "eyeMovement_Yaya_20sessions_clean.joblib",
        )

    def test_derive_clean_joblib_path_from_clean_joblib_keeps_original_prefix(self) -> None:
        path = preprocess_script.derive_clean_joblib_path(
            Path("data") / "explorationEyeTrackDemo_yy250402_clean.joblib"
        )

        self.assertEqual(
            path,
            PROCESSED_DATA_DIR / "explorationEyeTrackDemo_yy250402_clean.joblib",
        )

    def test_preprocess_data_adds_unique_trial_uid(self) -> None:
        df = pd.DataFrame(
            {
                "sample": [json.dumps([1] * 14), json.dumps([2] * 14)],
                "lookLoca": [json.dumps([1, 2]), json.dumps([3, 4])],
                "lookValue": [json.dumps([10, 20]), json.dumps([30, 40])],
                "trial_num": [1, 1],
                "condition": [1, 2],
                "trial_error": [0, 6],
                "chosen_path": [json.dumps([1, 3, 7]), json.dumps([2, 5, 11])],
                "chosen_path_reward": [3, 4],
                "optimal_path": [json.dumps([1, 4, 8]), json.dumps([2, 6, 12])],
                "optimal_path_reward": [5, 6],
                "is_optimal": [0, 1],
            }
        )

        original_loader = preprocess_script.load_raw_csv
        try:
            preprocess_script.load_raw_csv = lambda _: df.copy()
            processed = preprocess_script.preprocess_data(Path("data") / "dummy.csv")
        finally:
            preprocess_script.load_raw_csv = original_loader

        self.assertIn("trial_uid", processed.columns)
        self.assertEqual(processed["trial_uid"].tolist(), [1, 2])
        self.assertFalse(processed["trial_uid"].duplicated().any())

    def test_preprocess_data_drops_invalid_chosen_path(self) -> None:
        df = pd.DataFrame(
            {
                "sample": [json.dumps([1] * 14), json.dumps([2] * 14)],
                "lookLoca": [json.dumps([1, 2]), json.dumps([3, 4])],
                "lookValue": [json.dumps([10, 20]), json.dumps([30, 40])],
                "trial_num": [1, 2],
                "condition": [1, 2],
                "trial_error": [0, 6],
                "chosen_path": [json.dumps([1, 3, 7]), json.dumps([])],
                "chosen_path_reward": [3, 4],
                "optimal_path": [json.dumps([1, 4, 8]), json.dumps([2, 6, 12])],
                "optimal_path_reward": [5, 6],
                "is_optimal": [0, 1],
            }
        )

        original_loader = preprocess_script.load_raw_csv
        try:
            preprocess_script.load_raw_csv = lambda _: df.copy()
            processed = preprocess_script.preprocess_data(Path("data") / "dummy.csv")
        finally:
            preprocess_script.load_raw_csv = original_loader

        self.assertEqual(len(processed), 1)
        self.assertEqual(processed["chosen_path"].tolist(), [[1, 3, 7]])
        self.assertEqual(processed["trial_uid"].tolist(), [1])


if __name__ == "__main__":
    unittest.main()
