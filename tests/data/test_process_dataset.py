"""Regression checks for the single eye-extraction preprocessing entry point."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import h5py
except ModuleNotFoundError:
    h5py = None
if h5py is None:
    raise unittest.SkipTest("h5py is not installed")
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy.io import loadmat, savemat

from scripts.preprocessing import step1_extract_fixations_and_trials as preprocess
from uncertainty.data import preprocessing as process_dataset


class ProcessDatasetTest(unittest.TestCase):
    def test_extract_filters_center_blank_and_selects_sampling(self):
        for rate, method in ((100, "linear"), (1000, "none")):
            with patch.object(
                process_dataset,
                "extract_fixations",
                return_value=SimpleNamespace(nodes=np.array([0, 1, 1, -1, 2, 0, 2])),
            ) as extract:
                sequence = process_dataset.extract_sequence(
                    np.zeros((10, 2)), np.zeros((2, 2)), 5, 2.5, rate
                )
            self.assertEqual(sequence, (1, 1, 2, 2))
            config = extract.call_args.kwargs["config"]
            self.assertEqual(config.resample_method, method)
            self.assertEqual(config.sample_start_ms, 1000 / rate)
            self.assertEqual(extract.call_args.args[2].shape, (15, 2))

    def test_bhv_existing_sequence_bypasses_extraction_and_saves_both(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw/Xixi15"
            raw.mkdir(parents=True)
            with h5py.File(raw / "260707_task.mat", "w") as handle:
                bhv = handle.create_group("BHV")
                chosen = np.zeros((1, 14))
                chosen[0, [0, 2, 6]] = 1
                for key, value in dict(
                    sample=np.ones((1, 14)),
                    outcome=chosen,
                    best_path=chosen,
                    trial_num=[[1]],
                    condition=[[2]],
                    trial_error=[[0]],
                    fixation_seq=[[0, 1, 1, -1, 2, 0, 2]],
                ).items():
                    data = handle.create_dataset(key, data=value)
                    refs = bhv.create_dataset(key, (1, 1), dtype=h5py.ref_dtype)
                    refs[0, 0] = data.ref
                changes = handle.create_group("changes")
                changes.create_dataset("mask_line_num", data=[[20]])
                changes.create_dataset("noise_line_width", data=[[0.05]])
                refs = bhv.create_dataset("VariableChanges", (1, 1), dtype=h5py.ref_dtype)
                refs[0, 0] = changes.ref

            with patch.object(process_dataset, "extract_sequence", side_effect=AssertionError):
                frame = process_dataset.process_dataset("Xixi15", root / "raw")
            self.assertEqual(frame.fixation_seq.iloc[0], (1, 1, 2, 2))
            preprocess.main(
                ["Xixi15", "--raw-dir", str(root / "raw"), "--output-dir", str(root / "processed")]
            )
            original = joblib.load(root / "processed/Xixi15.joblib")
            dedup = joblib.load(root / "processed/Xixi15_dedup.joblib")
            assert_frame_equal(frame, original)
            self.assertEqual(dedup.fixation_seq.iloc[0], (1, 2))

            with h5py.File(raw / "260707_task.mat", "a") as handle:
                del handle["BHV/fixation_seq"]
                for key, value in (
                    ("Eye", np.zeros((2, 10))),
                    ("event_marker_time", np.array([[20, 23], [1, 100]])),
                ):
                    data = handle.create_dataset(key, data=value)
                    refs = handle["BHV"].create_dataset(key, (1, 1), dtype=h5py.ref_dtype)
                    refs[0, 0] = data.ref
                handle["changes"].create_dataset("target_dist", data=[[5.0]])
                handle["changes"].create_dataset("hold_radius", data=[[2.5]])
            with patch.object(process_dataset, "extract_sequence", return_value=(1, 2, 2)) as extract:
                generated = process_dataset.process_dataset("Xixi15", root / "raw")
            self.assertEqual(generated.fixation_seq.iloc[0], (1, 2, 2))
            self.assertEqual(extract.call_args.args[0].shape, (10, 2))
            self.assertEqual(extract.call_args.args[1].shape, (2, 2))
            self.assertEqual(extract.call_args.args[-1], 100.0)

    def test_contrast_datasets_read_metadata_and_save_all_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contrasts = [0.0625, 0.125, 0.25, 1.0]
            for dataset, raw_name in process_dataset.CONTRAST_DATASETS.items():
                folder = root / "raw" / raw_name
                folder.mkdir(parents=True)
                rate = 100.0 if dataset.startswith("Xixi") else 1000.0
                coordinates = process_dataset.make_geometry(5.0).coordinates
                with h5py.File(folder / "260818_task.mat", "w") as handle:
                    config = handle.create_group("MLConfig")
                    config.create_dataset("AISampleRate", data=[[rate]])
                    behavior = handle.create_group("BHV")
                    fields = (
                        "sample",
                        "outcome",
                        "best_path",
                        "Eye",
                        "event_marker_time",
                        "trial_num",
                        "condition",
                        "trial_error",
                        "VariableChanges",
                        "unfix_shape_contrast_level",
                    )
                    for field in fields:
                        behavior.create_dataset(field, shape=(1, 4), dtype=h5py.ref_dtype)
                    path = np.zeros((1, 14))
                    path[0, [0, 2, 6]] = 1.0
                    for index, contrast in enumerate(contrasts):
                        record = handle.create_group(f"trial_{index}")
                        values = dict(
                            sample=np.full((1, 14), 2.0),
                            outcome=path if index < 3 else np.zeros_like(path),
                            best_path=path,
                            Eye=np.repeat(coordinates[[1]], 10, axis=0).T,
                            event_marker_time=np.array([[20.0, 22.0, 18.0], [1.0, 100.0, 101.0]]),
                            trial_num=[[index + 1]],
                            condition=[[1]],
                            trial_error=[[0 if index < 3 else 8]],
                            unfix_shape_contrast_level=[[contrast]],
                        )
                        for field, value in values.items():
                            behavior[field][0, index] = record.create_dataset(field, data=value).ref
                        changes = record.create_group("VariableChanges")
                        for field, value in dict(
                            mask_line_num=20.0,
                            noise_line_width=0.05,
                            reveal_radius=1.4,
                            reveal_hold_time=10.0,
                            target_dist=5.0,
                            hold_radius=2.5,
                        ).items():
                            changes.create_dataset(field, data=[[value]])
                        behavior["VariableChanges"][0, index] = changes.ref
                with patch.object(process_dataset, "extract_sequence", return_value=(1,)):
                    frame = process_dataset.process_dataset(dataset, root / "raw")
                    preprocess.main(
                        [dataset, "--raw-dir", str(root / "raw"), "--output-dir", str(root / "processed")]
                    )
                self.assertEqual(frame.contrast.tolist(), contrasts)
                self.assertEqual(frame.fixation_seq.tolist(), [(1,)] * 4)
                self.assertEqual(frame.eye_sample_rate.tolist(), [rate] * 4)
                self.assertEqual(frame.reveal_radius.tolist(), [1.4] * 4)
                output = root / "processed" / dataset
                self.assertEqual(len(list(output.glob("*.joblib"))), 8)
                restored = []
                for contrast in contrasts:
                    stem = f"{dataset}-c{contrast:g}"
                    group = joblib.load(output / f"{stem}.joblib")
                    dedup = joblib.load(output / f"{stem}_dedup.joblib")
                    assert_frame_equal(group, dedup)
                    restored.append(group)
                assert_frame_equal(pd.concat(restored).sort_index(), frame)
                self.assertEqual(sum(g.choice_valid.sum() for g in restored), 3)

    def test_table_source_uses_lookloca_without_eye_extraction(self):
        outcome = np.zeros((1, 14), dtype=np.float64)
        outcome[0, [0, 2, 6]] = 1.0
        locations = np.empty(1, dtype=object)
        locations[0] = np.array([101.0, 9999.0, 102.0])
        source = {
            "trial_num": np.array([1]),
            "condition": np.array([1]),
            "trial_error": np.array([6]),
            "day": np.array([np.nan]),
            "sample": np.full((1, 14), 2.0),
            "outcome": outcome,
            "best_path": outcome.copy(),
            "lookLoca": locations,
        }
        with patch.object(
            process_dataset, "_source_files", return_value=([Path("Xixi15.mat")], "table")
        ), patch.object(process_dataset, "_read_matlab_tables", return_value=[source]), patch.object(
            process_dataset, "extract_sequence", side_effect=AssertionError
        ):
            frame = process_dataset.process_dataset("Xixi15", Path("unused"))
        self.assertEqual(frame.fixation_seq.iloc[0], (1, 2))

    def test_records_source_files_and_dedup_helpers(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cells.mat"
            for count in (1, 3):
                cells = np.empty((count, 1), dtype=object)
                for i in range(count):
                    cells[i, 0] = np.arange(i)
                savemat(path, {"cells": cells, "values": np.ones((count, 14))})
                source = loadmat(path)
                records = process_dataset._records(source["cells"], count)
                self.assertEqual([v.tolist() for v in records], [list(range(i)) for i in range(count)])
                self.assertEqual(len(process_dataset._records(source["values"], count)), count)

            raw_dir = Path(temporary)
            bhv = raw_dir / "Xixi15.mat"
            with h5py.File(bhv, "w") as handle:
                handle.create_group("BHV")
            self.assertEqual(process_dataset._source_files(raw_dir, "Xixi15"), ([bhv], "bhv"))

        frame = pd.DataFrame(
            {
                "trial_uid": pd.Series([1, 2, 3], dtype="int64"),
                "fixation_seq": [(2, 5, 12, 12, 2), (1, 1, 1), ()],
                "mask_num": pd.array([20, 20, 20], dtype="Int64"),
            }
        )
        result = process_dataset.deduplicate_fixations(frame)
        self.assertEqual(result.fixation_seq.tolist(), [(2, 5, 12, 2), (1,), ()])
        assert_frame_equal(result.drop(columns="fixation_seq"), frame.drop(columns="fixation_seq"))
        self.assertEqual(result.dtypes.tolist(), frame.dtypes.tolist())


if __name__ == "__main__":
    unittest.main()
