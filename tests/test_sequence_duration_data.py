"""Synthetic BHV timing extraction, provenance and unchanged-data checks."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.descriptive.sequence.recurrent import prepare_durations as timed
from uncertainty.eye_tracking import FixationResult


def segments(nodes, starts, durations):
    mask = np.zeros(150, dtype=bool)
    for start, duration in zip(starts, durations):
        mask[int(start):int(start + duration)] = True
    return FixationResult(np.array(nodes, dtype=np.int64), np.zeros((len(nodes), 2)),
                          np.array(starts, dtype=np.float64), np.array(durations, dtype=np.float64),
                          SimpleNamespace(time_ms=np.arange(150), fixation_mask=mask))


class DurationDataTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        source_dir = self.raw / "Xixi_bhv_mat"
        source_dir.mkdir(parents=True)
        self.results = {
            1: segments([0, 1, -1, 1, 2], [0, 10, 30, 40, 70], [10, 15, 10, 20, 25]),
            2: segments([1, 1], [10, 60], [20, 10]),
            3: segments([0, -1], [0, 20], [10, 15]),
            4: segments([3, 0, 3, 1], [0, 20, 40, 70], [10, 10, 15, 20]),
        }
        values = tuple(np.arange(14) % 6 + 1)
        sequences = ((1, 2), (1,), (), (3, 1))
        records = []
        for session, uids in (("260717", (1, 2)), ("260802", (3, 4))):
            with h5py.File(source_dir / f"{session}_task.mat", "w") as handle:
                bhv = handle.create_group("BHV")
                handle.create_group("MLConfig").create_dataset("AISampleRate", data=[[100.]])
                fields = ("sample", "trial_num", "unfix_shape_contrast_level", "Eye", "event_marker_time", "VariableChanges")
                for field in fields:
                    bhv.create_dataset(field, (1, 2), dtype=h5py.ref_dtype)
                for index, uid in enumerate(uids):
                    changes = handle.create_group(f"changes_{uid}")
                    changes.create_dataset("target_dist", data=[[5.]])
                    changes.create_dataset("hold_radius", data=[[2.5]])
                    bhv["VariableChanges"][0, index] = changes.ref
                    arrays = {"sample": np.array(values)[:, None], "trial_num": [[100 + uid]],
                              "unfix_shape_contrast_level": [[.0625]], "Eye": np.full((2, 6), uid),
                              "event_marker_time": np.array([[20., 22.], [0., 100.]])}
                    for field, value in arrays.items():
                        bhv[field][0, index] = handle.create_dataset(f"{field}_{uid}", data=value).ref
                    records.append(dict(trial_uid=uid, dataset="Xixi_mask_bhv", session_id=session,
                                        session_trial_index=index + 1, trial_num=100 + uid,
                                        eye_sample_rate=100., contrast=.0625, node_values=values,
                                        fixation_seq=sequences[uid - 1], chosen_path=(1, 3, 7),
                                        optimal_path=(2, 5, 11), choice_valid=uid != 4,
                                        untouched=("original", uid)))
        self.frame = pd.DataFrame(records, index=pd.Index([10, 20, 30, 40], name="source_row"))
        self.frame["nullable"] = pd.array([1, None, 3, 4], dtype="Int64")
        self.frame = self.frame.iloc[[3, 0, 2, 1]]
        self.frame.attrs = {"fixation_extraction": {"sample_clock": "first sample at 1000 / rate ms"},
                            "nested": {"kept": [1, 2]}}
        self.source = self.root / "processed_eye" / timed.RELATIVE
        self.output = self.root / "processed_eye_timed" / timed.RELATIVE
        self.source.parent.mkdir(parents=True)
        joblib.dump(self.frame, self.source)
        split = {"dataset": self.source.stem, "sha256": timed.sha256(self.source),
                 "train_sessions": ["260717"], "validation_sessions": ["260802"],
                 "test_sessions": ["synthetic-test-never-evaluated"]}
        self.split = self.root / "split.yaml"
        self.split.write_text(yaml.safe_dump(split))

    def extract(self, eye, events, distance, radius, rate, **kwargs):
        self.assertEqual(eye.shape, (6, 2))
        np.testing.assert_array_equal(events, [[20., 0.], [22., 100.]])
        self.assertEqual((distance, radius, rate), (5., 2.5, 100.))
        return self.results[int(eye[0, 0])]

    def args(self, output=None):
        return ["--input", str(self.source), "--output", str(output or self.output),
                "--raw-dir", str(self.raw), "--split-config", str(self.split)]

    def test_merge_filters_before_dedup_and_sums_segments_not_span(self):
        self.assertEqual(timed.merge_segments(self.results[1]), ((1, 2), (10., 70.), (35., 25.)))
        self.assertEqual(timed.merge_segments(self.results[2]), ((1,), (10.,), (30.,)))
        self.assertEqual(timed.merge_segments(self.results[3]), ((), (), ()))
        self.assertEqual(timed.merge_segments(self.results[4]), ((3, 1), (0., 70.), (25., 20.)))
        self.assertEqual(timed.merge_segments(segments([], [], [])), ((), (), ()))

    def test_invalid_segments_raise(self):
        for result in (segments([15], [0], [1]), segments([1], [0], [0]),
                       segments([1, 2], [0, 5], [10, 10])):
            with self.assertRaises(ValueError):
                timed.merge_segments(result)
        result = self.results[1]
        with self.assertRaisesRegex(ValueError, "aligned"):
            timed.merge_segments(SimpleNamespace(nodes=result.nodes, start_ms=result.start_ms[:-1],
                                                  duration_ms=result.duration_ms))
        with self.assertRaisesRegex(ValueError, "finite"):
            timed.merge_segments(SimpleNamespace(nodes=np.array([1]), start_ms=np.array([np.nan]),
                                                  duration_ms=np.array([1.])))

    def test_real_extractor_matches_legacy_layout_config_and_sequence(self):
        rng = np.random.default_rng(7)
        eye = np.repeat([[-5., 0.], [5., 0.]], 200, axis=0) + rng.normal(0, .02, (400, 2))
        for rate in (100., 1000.):
            events = np.array([[20., 10 * 1000 / rate], [22., 390 * 1000 / rate]])
            with patch.object(timed.eye_source, "extract_fixations", wraps=timed.eye_source.extract_fixations) as extract:
                result = timed.extract_segments(eye, events, 5., 2.5, rate, return_debug=True)
                legacy = timed.eye_source.extract_sequence(eye, events, 5., 2.5, rate)
            first, second = extract.call_args_list
            for left, right in zip(first.args, second.args):
                np.testing.assert_array_equal(left, right)
            self.assertEqual(first.kwargs["config"], second.kwargs["config"])
            self.assertEqual(first.kwargs["config"], timed.eye_source.FixationConfig(
                resample_method="none" if rate == 1000 else "linear",
                sample_rate_hz=rate, sample_start_ms=1000 / rate, roi_radius=2.5))
            self.assertTrue(first.kwargs["return_debug"])
            self.assertFalse(second.kwargs["return_debug"])
            expected = timed.existing.deduplicate_fixations(pd.DataFrame({"fixation_seq": [legacy]}))
            self.assertEqual(timed.merge_segments(result)[0], expected.fixation_seq.iloc[0])
            self.assertGreater(len(result.nodes), 0)
            self.assertIsNotNone(result.debug)

    def test_hdf_append_preserves_every_field_attrs_index_and_order(self):
        before = deepcopy(self.frame)
        with patch.object(timed, "extract_segments", side_effect=self.extract) as extract, redirect_stdout(StringIO()):
            output = timed.add_timing(self.frame, self.raw, audit_uids=[2, 1])
        self.assertEqual(extract.call_count, 4)  # Audits are reused in the full pass.
        self.assertEqual([call.args[0][0, 0] for call in extract.call_args_list[:2]], [2, 1])
        self.assertEqual(list(output.columns), [*before.columns, *timed.TIME_FIELDS])
        assert_frame_equal(output[before.columns], before, check_exact=True)
        assert_frame_equal(self.frame, before, check_exact=True)
        self.assertEqual(output.attrs, before.attrs)
        self.assertEqual(list(output.trial_uid), [4, 1, 3, 2])
        self.assertEqual(output.fixation_start_ms.tolist(), [(0., 70.), (10., 70.), (), (10.,)])
        self.assertEqual(output.fixation_duration_ms.tolist(), [(25., 20.), (35., 25.), (), (30.,)])
        self.assertTrue(all(isinstance(value, tuple) for field in timed.TIME_FIELDS for value in output[field]))

    def test_sequence_mismatch_identifies_source_and_never_changes_it(self):
        changed = deepcopy(self.frame)
        changed.at[10, "fixation_seq"] = (14,)
        before = deepcopy(changed)
        with patch.object(timed, "extract_segments", side_effect=self.extract), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, r"260717_task.mat session=260717 trial=1 UID=1: Fixation sequence mismatch"):
                timed.add_timing(changed, self.raw)
        assert_frame_equal(changed, before, check_exact=True)
        self.assertFalse(self.output.exists())

    def test_raw_identity_mismatch_and_duplicate_keys_rejected(self):
        changed = deepcopy(self.frame)
        changed.at[40, "trial_num"] = 999
        with patch.object(timed, "extract_segments") as extract:
            with self.assertRaisesRegex(ValueError, "UID=4: Raw trial identity"):
                timed.add_timing(changed, self.raw)
            extract.assert_not_called()
        with self.assertRaisesRegex(ValueError, "unique"):
            timed.add_timing(pd.concat([self.frame, self.frame.iloc[:1]]), self.raw)

    def test_main_saves_separately_and_statistics_audits_are_train_only(self):
        before = self.source.read_bytes()
        self.results[4].duration_ms[-1] = 10000.  # Must not affect TRAIN mean.
        with patch.object(timed, "extract_segments", side_effect=self.extract), redirect_stdout(StringIO()) as terminal:
            self.assertEqual(timed.main(self.args()), 0)
        output = joblib.load(self.output)
        assert_frame_equal(output[self.frame.columns], self.frame, check_exact=True)
        self.assertEqual(output.attrs, self.frame.attrs)
        self.assertEqual(self.source.read_bytes(), before)
        text = terminal.getvalue()
        self.assertIn("rows=4; choice_valid=3; empty_choice_valid=1", text)
        self.assertIn("TRAIN only: trials=2; fixations=3; duration_ms mean=30;", text)
        self.assertIn(f"output_sha256={timed.sha256(self.output)}", text)
        self.assertIn("AUDIT TRAIN UID=1", text)
        self.assertIn("AUDIT TRAIN UID=2", text)
        self.assertNotIn("AUDIT TRAIN UID=3", text)
        self.assertNotIn("AUDIT TRAIN UID=4", text)
        self.assertEqual(len(list(self.output.parent.iterdir())), 1)

    def test_refuses_source_raw_existing_output_and_bad_fingerprint(self):
        for output in (self.source, self.raw / "new.joblib"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                timed.main(self.args(output))
            self.assertEqual(error.exception.code, 2)
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"protected existing output")
        with self.assertRaises(FileExistsError):
            timed.main(self.args())
        self.assertEqual(self.output.read_bytes(), b"protected existing output")
        self.output.unlink()
        self.source.write_bytes(b"changed input")
        with patch.object(timed.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                timed.main(self.args())
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
