from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.descriptive.predict_single import result_structure


class PredictSingleResultStructureTests(unittest.TestCase):
    def test_model_name_uses_four_single_underscore_fields(self) -> None:
        name = result_structure.model_name(
            policy="dir",
            forgetting=False,
            u_mode="free-u",
            enabled_biases=("tree", "distance", "class"),
        )
        self.assertEqual(name, "dir_no-forget_free-u_d-cl-tr")
        self.assertEqual(name.count("_"), 3)
        self.assertNotIn("__", name)

    def test_none_bias_name_is_explicit(self) -> None:
        self.assertEqual(
            result_structure.model_name(
                policy="dir",
                forgetting=False,
                u_mode="free-u",
                enabled_biases=(),
            ),
            "dir_no-forget_free-u_none",
        )

    def test_short_result_filename_contains_dataset_and_seed_only(self) -> None:
        self.assertEqual(
            result_structure.result_filename("Xixi_mask_8", 1353228953),
            "Xixi_mask_8_seed-1353228953.joblib",
        )

    def test_extract_fit_seed_accepts_old_and_new_names(self) -> None:
        self.assertEqual(
            result_structure.extract_fit_seed(
                "old_long_model_fit-seed-3092984778.joblib"
            ),
            3092984778,
        )
        self.assertEqual(
            result_structure.extract_fit_seed("Yaya_mask_3_seed-11.joblib"),
            11,
        )

    def test_model_dirs_use_models_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self.assertEqual(
                result_structure.model_data_dir("dir_no-forget_free-u_none", root),
                root / "models" / "dir_no-forget_free-u_none" / "data",
            )
            self.assertEqual(
                result_structure.model_figs_dir("dir_no-forget_free-u_none", root),
                root / "models" / "dir_no-forget_free-u_none" / "figs",
            )


if __name__ == "__main__":
    unittest.main()
