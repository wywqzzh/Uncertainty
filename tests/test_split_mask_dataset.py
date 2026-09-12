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
        self.deduplicated_source = self.directory / "Example_dedup.joblib"
        self.deduplicated = self.frame.copy()
        self.deduplicated["fixation_seq"] = [(1, 3), (), (2,), (7,), (), (14,)]
        joblib.dump(self.deduplicated, self.deduplicated_source)

    def run_script(self, *extra: str) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["Example", "--data-dir", str(self.directory), *extra]), 0)

    def test_all_groups_preserve_every_field_and_source(self) -> None:
        before = self.source.read_bytes()
        self.run_script()
        paths = sorted(self.directory.glob("Example_mask-*_width-*.joblib"))
        self.assertEqual(len(paths), 12)
        groups = []
        for path in (path for path in paths if not path.stem.endswith("_dedup")):
            condition = path.stem.removeprefix("Example_mask-")
            mask_text, width_text = condition.split("_width-")
            mask, width = int(mask_text), float(width_text)
            group = joblib.load(path)
            expected = self.frame.loc[(self.frame.mask_num == mask)
                                      & (self.frame.noise_line_width == width)]
            pd.testing.assert_frame_equal(group, expected, check_exact=True)
            groups.append(group)
        restored = pd.concat(groups).loc[self.frame.index]
        pd.testing.assert_frame_equal(restored, self.frame, check_exact=True)
        self.assertEqual(self.source.read_bytes(), before)
        for path in (path for path in paths if path.stem.endswith("_dedup")):
            condition = path.stem.removeprefix("Example_mask-").removesuffix("_dedup")
            mask_text, width_text = condition.split("_width-")
            mask, width = int(mask_text), float(width_text)
            pd.testing.assert_frame_equal(
                joblib.load(path), self.deduplicated.loc[
                    (self.deduplicated.mask_num == mask)
                    & (self.deduplicated.noise_line_width == width)
                ],
                check_exact=True,
            )
        self.assertEqual(len(list(self.directory.iterdir())), 14)

    def test_custom_output_directory(self) -> None:
        output = self.directory / "split"
        self.run_script("--output-dir", str(output))
        self.assertEqual(len(list(output.glob("*.joblib"))), 12)
        self.assertEqual(list(self.directory.glob("Example_mask-*_width-*.joblib")), [])

    def test_xixi_files_stay_in_dataset_folder(self) -> None:
        folder = self.directory / "Xixi_mask_8"
        folder.mkdir()
        joblib.dump(self.frame, folder / "Xixi_mask_8.joblib")
        joblib.dump(self.deduplicated, folder / "Xixi_mask_8_dedup.joblib")
        with contextlib.redirect_stdout(io.StringIO()):
            main(["Xixi_mask_8", "--data-dir", str(self.directory)])
        self.assertEqual(len(list(folder.glob("*.joblib"))), 14)
        self.assertEqual(list(self.directory.glob("Xixi_mask_8*.joblib")), [])

    def test_missing_or_fractional_masks_fail_before_writing(self) -> None:
        for value in (None, 1.5):
            with self.subTest(value=value):
                frame = self.frame.copy()
                frame["mask_num"] = frame["mask_num"].astype("Float64")
                frame.loc[13, "mask_num"] = value
                joblib.dump(frame, self.source)
                joblib.dump(frame, self.deduplicated_source)
                with self.assertRaises(ValueError):
                    self.run_script()
                self.assertEqual(list(self.directory.glob("Example_mask-*_width-*.joblib")), [])


if __name__ == "__main__":
    unittest.main()
