"""The shared runner attaches durations without changing split or trial identity."""

from copy import deepcopy
import hashlib
import unittest

import joblib
import numpy as np

import test_sequence_split as split_tests

common = split_tests.common


class DurationLoaderTests(unittest.TestCase):
    def setUp(self):
        fixture = split_tests.SequenceSplitTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.config = deepcopy(fixture.config)
        self.config["model"]["duration_observation"] = True
        self.timed = fixture.frame.copy(deep=True)
        self.timed["fixation_duration_ms"] = [tuple(10. + 10.*i for i in range(len(seq)))
                                               for seq in self.timed.fixation_seq]
        self.path = fixture.root / "timed.joblib"
        self.write_timed()

    def write_timed(self):
        joblib.dump(self.timed, self.path)
        self.config["duration"] = {"path": "timed.joblib", "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                                   "mode": "actual", "seed": 20260912}

    def test_actual_time_matches_sequences_including_empty_and_padding(self):
        data, _, _, frame = common.load_subset(self.config, self.fixture.split, "train")
        np.testing.assert_array_equal(data.trial_ids, [90, 31, 19])
        np.testing.assert_array_equal(data.fixation_duration_ms, [[0., 0.], [10., 20.], [10., 0.]])
        self.assertEqual([len(x) for x in frame.fixation_duration_ms], [0, 2, 1])
        baseline = common.load_subset(self.fixture.config, self.fixture.split, "train")[0]
        np.testing.assert_array_equal(data.fixations, baseline.fixations)
        self.assertIsNone(baseline.fixation_duration_ms)

    def test_smoke_prefix_does_not_change_shuffle(self):
        self.config["duration"]["mode"] = "shuffled"
        full = common.load_subset(self.config, self.fixture.split, "train")[0]
        prefix = common.load_subset(self.config, self.fixture.split, "train", trial_limit=2)[0]
        np.testing.assert_array_equal(prefix.fixation_duration_ms, full.fixation_duration_ms[:2])

    def test_only_selected_subset_duration_labels_are_required(self):
        before = common.load_subset(self.config, self.fixture.split, "train")[0]
        for index in (1, 3, 5, 6):
            self.timed.at[index, "fixation_duration_ms"] = None
        self.write_timed()
        after = common.load_subset(self.config, self.fixture.split, "train")[0]
        np.testing.assert_array_equal(before.fixation_duration_ms, after.fixation_duration_ms)

    def test_duration_source_and_sequence_mismatch_are_rejected(self):
        self.config["duration"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            common.load_subset(self.config, self.fixture.split, "train")
        self.timed.at[2, "fixation_seq"] = [2, 1]
        self.write_timed()
        with self.assertRaisesRegex(ValueError, "sequences differ"):
            common.load_subset(self.config, self.fixture.split, "train")


if __name__ == "__main__":
    unittest.main()
