"""Regression checks for the separate eye-extraction preprocessing entry point."""

import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import h5py
except ModuleNotFoundError:
    h5py = None
if h5py is None:
    raise unittest.SkipTest("h5py is not installed")
import joblib
import numpy as np
from pandas.testing import assert_frame_equal

spec = importlib.util.spec_from_file_location(
    "process_dataset_eye", Path(__file__).resolve().parents[1] / "scripts/data/process_dataset_eye.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ProcessEyeTests(unittest.TestCase):
    def test_extract_filters_only_center_blank_and_selects_sampling(self):
        for rate, method in ((100, "linear"), (1000, "none")):
            with patch.object(module, "extract_fixations", return_value=SimpleNamespace(
                    nodes=np.array([0, 1, 1, -1, 2, 0, 2]))) as extract:
                sequence = module.extract_sequence(np.zeros((10, 2)), np.zeros((2, 2)), 5, 2.5, rate)
            self.assertEqual(sequence, (1, 1, 2, 2))
            config = extract.call_args.kwargs["config"]
            self.assertEqual(config.resample_method, method)
            self.assertEqual(config.sample_start_ms, 1000 / rate)
            self.assertEqual(extract.call_args.args[2].shape, (15, 2))

    def test_bhv_existing_sequence_bypasses_extraction_and_saves_both(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw/Xixi_mask_8"
            raw.mkdir(parents=True)
            with h5py.File(raw / "260707_task.mat", "w") as handle:
                bhv = handle.create_group("BHV")
                chosen = np.zeros((1, 14)); chosen[0, [0, 2, 6]] = 1
                for key, value in dict(sample=np.ones((1, 14)), outcome=chosen, best_path=chosen,
                                       trial_num=[[1]], condition=[[2]], trial_error=[[0]],
                                       fixation_seq=[[0, 1, 1, -1, 2, 0, 2]]).items():
                    data = handle.create_dataset(key, data=value)
                    refs = bhv.create_dataset(key, (1, 1), dtype=h5py.ref_dtype)
                    refs[0, 0] = data.ref
                changes = handle.create_group("changes")
                changes.create_dataset("mask_line_num", data=[[20]])
                changes.create_dataset("noise_line_width", data=[[.05]])
                refs = bhv.create_dataset("VariableChanges", (1, 1), dtype=h5py.ref_dtype)
                refs[0, 0] = changes.ref
            with patch.object(module, "extract_sequence", side_effect=AssertionError):
                frame = module.process_dataset("Xixi_mask_8", root / "raw")
            self.assertEqual(frame.fixation_seq.iloc[0], (1, 1, 2, 2))
            old = root / "old/Xixi_mask_8"; old.mkdir(parents=True)
            module.existing._save(frame, old / "Xixi_mask_8.joblib")
            module.existing._save(module.existing.deduplicate_fixations(frame), old / "Xixi_mask_8_dedup.joblib")
            before = (old / "Xixi_mask_8.joblib").read_bytes()
            module.main(["Xixi_mask_8", "--raw-dir", str(root / "raw"),
                         "--output-dir", str(root / "new"), "--compare-dir", str(old.parent)])
            original = joblib.load(root / "new/Xixi_mask_8/Xixi_mask_8.joblib")
            dedup = joblib.load(root / "new/Xixi_mask_8/Xixi_mask_8_dedup.joblib")
            assert_frame_equal(frame, original)
            self.assertEqual(dedup.fixation_seq.iloc[0], (1, 2))
            self.assertEqual((old / "Xixi_mask_8.joblib").read_bytes(), before)
            changed = original.copy(); changed["fixation_seq"] = [(1, 3)]
            metrics = module.compare_sequences(dedup, changed)
            self.assertEqual(metrics["mean_edits"], 1)
            self.assertEqual(metrics["normalized_edits"], .5)
            changed["condition"] = 3
            with self.assertRaises(AssertionError):
                module.compare_sequences(dedup, changed)
            with h5py.File(raw / "260707_task.mat", "a") as handle:
                del handle["BHV/fixation_seq"]
                for key, value in (("Eye", np.zeros((2, 10))),
                                   ("event_marker_time", np.array([[20, 23], [1, 100]]))):
                    data = handle.create_dataset(key, data=value)
                    refs = handle["BHV"].create_dataset(key, (1, 1), dtype=h5py.ref_dtype)
                    refs[0, 0] = data.ref
                handle["changes"].create_dataset("target_dist", data=[[5.]])
                handle["changes"].create_dataset("hold_radius", data=[[2.5]])
            with patch.object(module, "extract_sequence", return_value=(1, 2, 2)) as extract:
                generated = module.process_dataset("Xixi_mask_8", root / "raw")
            self.assertEqual(generated.fixation_seq.iloc[0], (1, 2, 2))
            self.assertEqual(extract.call_args.args[0].shape, (10, 2))
            self.assertEqual(extract.call_args.args[1].shape, (2, 2))
            self.assertEqual(extract.call_args.args[-1], 100.)

    def test_table_uses_existing_reader_without_eye_extraction(self):
        with patch.object(module.existing, "_source_files", return_value=([Path("input.mat")], "table")), \
                patch.object(module.existing, "_read_table_trials", return_value=["record"]) as read, \
                patch.object(module.existing, "trial_frame", return_value="frame") as normalize, \
                patch.object(module, "extract_sequence", side_effect=AssertionError):
            self.assertEqual(module.process_dataset("Xixi15", Path("raw")), "frame")
        read.assert_called_once_with([Path("input.mat")])
        normalize.assert_called_once_with("Xixi15", ["record"])


if __name__ == "__main__":
    unittest.main()
