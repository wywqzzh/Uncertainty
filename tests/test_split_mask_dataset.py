from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from scripts.data.split_mask_dataset import main


class SplitMaskDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.source = self.directory / "Example.joblib"
        self.frame = pd.DataFrame({
            "trial_uid": [21, 3, 17, 42, 8, 91],
            "dataset": ["Example"] * 6,
            "mask_num": pd.array([20, 15, 25, 18, 22, 15], dtype="Int64"),
            "noise_line_width": pd.array([.05, .053, .05, .05, .05, .05], dtype="Float64"),
            "choice_valid": [True, False, True, True, False, True],
            "fixation_seq": [(1, 3), (), (2,), (7, 7), (), (14,)],
        }, index=[13, 2, 51, 5, 6, 11])
        joblib.dump(self.frame, self.source)

    def run_script(self, *extra: str) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["Example", "--data-dir", str(self.directory), *extra]), 0)

    def test_all_groups_preserve_every_field_and_source(self) -> None:
        before = self.source.read_bytes()
        self.run_script()
        paths = sorted(self.directory.glob("Example_mask-*.joblib"))
        self.assertEqual(len(paths), 5)
        groups = []
        for path in paths:
            mask = int(path.stem.split("mask-")[1])
            group = joblib.load(path)
            pd.testing.assert_frame_equal(group, self.frame.loc[self.frame.mask_num == mask],
                                          check_exact=True)
            groups.append(group)
        restored = pd.concat(groups).loc[self.frame.index]
        pd.testing.assert_frame_equal(restored, self.frame, check_exact=True)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(len(list(self.directory.iterdir())), 6)

    def test_custom_output_directory(self) -> None:
        output = self.directory / "split"
        self.run_script("--output-dir", str(output))
        self.assertEqual(len(list(output.glob("*.joblib"))), 5)
        self.assertEqual(list(self.directory.glob("Example_mask-*.joblib")), [])

    def test_missing_or_fractional_masks_fail_before_writing(self) -> None:
        for value in (None, 1.5):
            with self.subTest(value=value):
                frame = self.frame.copy()
                frame["mask_num"] = frame["mask_num"].astype("Float64")
                frame.loc[13, "mask_num"] = value
                joblib.dump(frame, self.source)
                with self.assertRaises(ValueError):
                    self.run_script()
                self.assertEqual(list(self.directory.glob("Example_mask-*.joblib")), [])


if __name__ == "__main__":
    unittest.main()
