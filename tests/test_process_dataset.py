from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from scipy.io import loadmat, savemat


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "data" / "process_dataset.py"
SPEC = importlib.util.spec_from_file_location("process_dataset", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
process_dataset = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(process_dataset)


class ProcessDatasetTest(unittest.TestCase):
    def test_fixation_sequence_matches_contiguous_hold_rule(self) -> None:
        coordinates = process_dataset.make_geometry(1.0).coordinates
        eye = np.vstack(
            (
                np.repeat(coordinates[[1]], 5, axis=0),
                np.repeat(coordinates[[2]], 4, axis=0),
            )
        )
        markers = np.array([[20.0, 10.0], [22.0, 90.0]])

        result = process_dataset._fixation_sequence(eye, markers, coordinates[1:], 0.1, 30.0)

        self.assertEqual(result, (1, 2))

    def test_source_files_finds_behavior_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = Path(temporary)
            dataset_dir = raw_dir / "Xixi_mask_8"
            dataset_dir.mkdir()
            behavior = dataset_dir / "260707_task.mat"
            mask = dataset_dir / "260707_task_mask_params.mat"
            with h5py.File(behavior, "w") as handle:
                handle.create_group("BHV")
            with h5py.File(mask, "w") as handle:
                handle.create_group("mask_para")

            paths, source_format = process_dataset._source_files(raw_dir, "Xixi_mask_8")

            self.assertEqual(paths, [behavior])
            self.assertEqual(source_format, "bhv")

    def table_source(self) -> dict:
        outcome = np.zeros((1, 14), dtype=np.float64)
        outcome[0, [0, 2, 6]] = 1.0
        locations = np.empty(1, dtype=object)
        locations[0] = np.array([9999.0])
        return {
            "trial_num": np.array([1]),
            "condition": np.array([1]),
            "trial_error": np.array([6]),
            "day": np.array([np.nan]),
            "sample": np.full((1, 14), 2.0),
            "outcome": outcome,
            "best_path": outcome.copy(),
            "lookLoca": locations,
        }

    def process_table(self, source: dict):
        with (
            patch.object(process_dataset, "_source_files", return_value=([Path("Xixi5.mat")], "table")),
            patch.object(process_dataset, "_read_matlab_tables", return_value=[source]),
        ):
            return process_dataset.process_dataset("Xixi5", Path("unused"))

    def test_invalid_location_sentinel_produces_empty_sequence(self) -> None:
        frame = self.process_table(self.table_source())
        self.assertEqual(frame.iloc[0].fixation_seq, ())

    def test_noninteger_values_and_fixations_are_rejected(self) -> None:
        for field, invalid in (("sample", 2.9), ("lookLoca", 101.9), ("sample", np.nan)):
            with self.subTest(field=field, invalid=invalid):
                source = self.table_source()
                source[field] = np.full((1, 14 if field == "sample" else 1), invalid)
                with self.assertRaisesRegex(ValueError, "finite integers"):
                    self.process_table(source)

    def test_matlab_record_dimensions_for_single_and_multiple_trials(self) -> None:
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
            self.assertEqual(len(process_dataset._records(np.arange(14), 1)), 1)

    def test_single_bhv_and_directory_mat_table_are_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bhv = root / "Xixi_mask_8.mat"
            with h5py.File(bhv, "w") as handle:
                handle.create_group("BHV")
            self.assertEqual(process_dataset._source_files(root, "Xixi_mask_8"), ([bhv], "bhv"))

            directory = root / "Yaya_mask_3"
            directory.mkdir()
            table = directory / "session.mat"
            savemat(table, {"BHV_comp": np.ones((1, 1))})
            self.assertEqual(process_dataset._source_files(root, "Yaya_mask_3"), ([table], "table"))

    def test_zero_or_one_sample_does_not_satisfy_hold_time(self) -> None:
        coordinates = process_dataset.make_geometry(1.0).coordinates[1:]
        markers = np.array([[20, 10], [22, 20]], dtype=float)
        for eye in (np.empty((0, 2)), coordinates[:1]):
            self.assertEqual(process_dataset._fixation_sequence(eye, markers, coordinates, 0.1, 40.0), ())

    def test_deduplicate_fixations_collapses_only_adjacent_repeats(self) -> None:
        frame = pd.DataFrame({
            "trial_uid": pd.Series([1, 2, 3], dtype="int64"),
            "fixation_seq": [(2, 5, 12, 12, 2), (1, 1, 1), ()],
            "mask_num": pd.array([20, 20, 20], dtype="Int64"),
        })

        result = process_dataset.deduplicate_fixations(frame)

        self.assertEqual(result.fixation_seq.tolist(), [(2, 5, 12, 2), (1,), ()])
        assert_frame_equal(result.drop(columns="fixation_seq"), frame.drop(columns="fixation_seq"))
        self.assertEqual(result.dtypes.tolist(), frame.dtypes.tolist())


if __name__ == "__main__":
    unittest.main()
