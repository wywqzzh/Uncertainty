"""Synthetic causal inputs and fixed-anchor loading; no torch or fitting."""

from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.descriptive.sequence.recurrent import data as recurrent
from uncertainty.categorical import CategoricalParams, parse_model_config, prepare_data, run_model
from uncertainty.task import make_geometry, prepare_trials


class RecurrentInputTests(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(fixations=np.array([[1, 3, 7], [14, -1, -1], [-1, -1, -1]]),
                                    lengths=np.array([3, 1, 0]))
        means = np.broadcast_to(2. + np.arange(5)[None, :, None] / 10
                                + np.arange(14)[None, None, :] / 100, (3, 5, 14)).copy()
        entropy = np.broadcast_to(.5 + np.arange(5)[None, :, None] / 100, (3, 5, 14)).copy()
        means[:, 0] = 999.  # Prior before center observation must not be included.
        for row, length in enumerate(self.data.lengths):
            means[row, length + 2:] = np.nan
            entropy[row, length + 2:] = np.nan
        self.run = SimpleNamespace(value_trajectory=means, uncertainty_trajectory=entropy)
        self.durations = np.array([[100., 300., 50.], [10., np.nan, np.nan], [np.nan] * 3])

    def test_raw_features_center_offset_terminal_and_zero_padding(self):
        inputs = recurrent.make_inputs(self.data, self.run)
        self.assertEqual(inputs.shape, (3, 4, 43))
        self.assertEqual(inputs.dtype, np.float64)
        for row, length in enumerate(self.data.lengths):
            np.testing.assert_array_equal(inputs[row, :length + 1, :14], self.run.value_trajectory[row, 1:length + 2])
            np.testing.assert_array_equal(inputs[row, :length + 1, 14:28], self.run.uncertainty_trajectory[row, 1:length + 2])
            previous = np.r_[0, self.data.fixations[row, :length]]
            np.testing.assert_array_equal(inputs[row, :length + 1, 28:43], np.eye(15)[previous])
            np.testing.assert_array_equal(inputs[row, length + 1:], 0.)
        self.assertTrue(np.isfinite(inputs).all())
        self.assertEqual(inputs[0, 0, 0], 2.1)

    def test_time_uses_only_last_and_cumulative_completed_duration(self):
        inputs = recurrent.make_inputs(self.data, self.run, self.durations)
        self.assertEqual(inputs.shape, (3, 4, 45))
        np.testing.assert_array_equal(inputs[:, :, :43], recurrent.make_inputs(self.data, self.run))
        np.testing.assert_allclose(inputs[0, :, 43], np.log1p([0., 1., 3., .5]))
        np.testing.assert_allclose(inputs[0, :, 44], np.log1p([0., 1., 4., 4.5]))
        np.testing.assert_array_equal(inputs[:, 0, 43:], 0.)
        np.testing.assert_array_equal(inputs[1, 2:], 0.)
        np.testing.assert_array_equal(inputs[2, 1:], 0.)
        changed = self.durations.copy()
        changed[0, 1:] = [900., 2000.]
        after = recurrent.make_inputs(self.data, self.run, changed)
        np.testing.assert_array_equal(inputs[0, :2], after[0, :2])
        self.assertNotEqual(inputs[0, 2, 43], after[0, 2, 43])

    def test_no_true_values_choices_or_final_length_as_features(self):
        inputs = recurrent.make_inputs(self.data, self.run)
        changed = deepcopy(self.data)
        changed.value_indices = np.full((3, 14), 5)
        changed.node_values = np.full((3, 14), 6.)
        changed.chosen_paths = np.full((3, 3), 14)
        changed.optimal_paths = None
        np.testing.assert_array_equal(inputs, recurrent.make_inputs(changed, self.run))
        changed.lengths[0] = 2
        changed.fixations[0, 2] = -1
        shorter = recurrent.make_inputs(changed, self.run)
        np.testing.assert_array_equal(inputs[0, :3], shorter[0, :3])
        np.testing.assert_array_equal(shorter[0, 3], 0.)

    def test_t_zero_has_center_terminal_and_empty_batch_supported(self):
        for n in (0, 2):
            data = SimpleNamespace(fixations=np.empty((n, 0), dtype=int), lengths=np.zeros(n, dtype=int))
            run = SimpleNamespace(value_trajectory=np.full((n, 2, 14), 3.5),
                                  uncertainty_trajectory=np.full((n, 2, 14), .7))
            for durations, width in ((None, 43), (np.empty((n, 0)), 45)):
                inputs = recurrent.make_inputs(data, run, durations)
                self.assertEqual(inputs.shape, (n, 1, width))
                np.testing.assert_array_equal(inputs[:, 0, 28], 1.)
                np.testing.assert_array_equal(inputs[:, 0, 29:], 0.)

    def test_shape_nonfinite_and_active_duration_errors(self):
        for durations in (np.zeros((3, 2)), np.zeros((3, 3)), np.full((3, 3), np.inf)):
            with self.assertRaisesRegex(ValueError, "duration"):
                recurrent.make_inputs(self.data, self.run, durations)
        bad = deepcopy(self.run)
        bad.value_trajectory[0, 1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            recurrent.make_inputs(self.data, bad)
        bad.value_trajectory = bad.value_trajectory[:, :-1]
        with self.assertRaisesRegex(ValueError, "shape"):
            recurrent.make_inputs(self.data, bad)


class RecurrentSubsetTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(recurrent.common, "PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.geometry = make_geometry(1.)
        snapshot = yaml.safe_load((ROOT / recurrent.DEFAULT_SNAPSHOT).read_text())
        self.config = {key: snapshot[key] for key in ("task", "model")}
        self.params = CategoricalParams(
            q_near=.8, a_far=.2, gamma=2., beta_value=.1, beta_uncertainty=-.2,
            beta_distance=.3, beta_side=.4, beta_switch=.5, beta_class=(.1, .2, .3),
            beta_tree=.6, beta_descendant=.7, beta_ancestor=.8, beta_same_level=.9,
            beta_vertical_left=1., beta_vertical_right=1.1)
        self.frame = pd.DataFrame([
            dict(trial_uid=uid, session_id=session, choice_valid=True,
                 fixation_seq=sequence, node_values=np.arange(14) % 6 + 1,
                 chosen_path=self.geometry.paths[index % 8], optimal_path=self.geometry.paths[0])
            for index, (uid, session, sequence) in enumerate(
                ((90, "01", ()), (20, "02", (1, 4)), (31, "01", (1, 3, 7)),
                 (40, "03", (8, 9, 10)), (19, "01", (14,))))])
        self.source = self.root / "synthetic.joblib"
        joblib.dump(self.frame, self.source)
        self.split = {"dataset": "synthetic", "path": "synthetic.joblib",
                      "sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
                      "train_sessions": ["01"], "validation_sessions": ["02"], "test_sessions": ["03"]}
        self.anchor = {"schema_version": "sequence-belief-v1",
                       "source": {"path": "discarded/result.joblib", "sha256": "a" * 64, "seed": 42},
                       **deepcopy(self.config), "split": deepcopy(self.split),
                       "params": {key: value for key, value in asdict(self.params).items() if value is not None}}
        self.timed_frame = self.frame[["trial_uid", "session_id", "fixation_seq"]].copy().iloc[::-1]
        self.timed_frame["fixation_duration_ms"] = [tuple(100. * (i + 1) for i in range(len(seq)))
                                                   for seq in self.timed_frame.fixation_seq]
        self.timed_path = self.root / "timed.joblib"
        self.write_timed()

    def write_timed(self):
        joblib.dump(self.timed_frame, self.timed_path)
        self.timed_config = {"path": "timed.joblib", "sha256": hashlib.sha256(self.timed_path.read_bytes()).hexdigest(),
                             "mode": "actual", "seed": 20260912}

    def test_prepare_api_targets_geometry_and_same_evaluation_params(self):
        files = set(self.root.iterdir())
        with patch.object(recurrent, "run_model", wraps=run_model) as replay, \
                patch.object(recurrent.common, "load_subset", wraps=recurrent.common.load_subset) as load:
            train = recurrent.prepare_subset(self.anchor, "train")
            validation = recurrent.prepare_subset(self.anchor, "validation")
        self.assertEqual(set(train), {"inputs", "targets", "lengths", "choice_targets", "trial_ids",
                                      "sessions", "data", "geometry"})
        np.testing.assert_array_equal(train["trial_ids"], [90, 31, 19])
        np.testing.assert_array_equal(train["targets"], [[-1, -1, -1], [0, 2, 6], [13, -1, -1]])
        np.testing.assert_array_equal(train["lengths"], [0, 3, 1])
        np.testing.assert_array_equal(train["choice_targets"], [0, 2, 4])
        np.testing.assert_array_equal(validation["targets"], [[0, 3]])
        np.testing.assert_array_equal(train["geometry"].paths, self.geometry.paths)
        self.assertEqual(train["inputs"].shape, (3, 4, 43))
        for call in load.call_args_list:
            self.assertIs(call.args[0], self.anchor)
            self.assertIs(call.args[1], self.anchor["split"])
        for call in replay.call_args_list:
            self.assertEqual(asdict(call.args[3]), asdict(self.params))
            self.assertFalse(call.args[2].choice_model)
        self.assertEqual(set(self.root.iterdir()), files)

    def test_time_matches_baseline_beliefs_and_reads_only_selected_durations(self):
        baseline = recurrent.prepare_subset(self.anchor, "train")
        for index in self.timed_frame.index[self.timed_frame.session_id != "01"]:
            self.timed_frame.at[index, "fixation_seq"] = None
            self.timed_frame.at[index, "fixation_duration_ms"] = None
        self.write_timed()
        before = deepcopy(self.anchor)
        with patch.object(recurrent, "run_model", wraps=run_model) as replay:
            timed = recurrent.prepare_subset(self.anchor, "train", self.timed_config)
        np.testing.assert_array_equal(timed["inputs"][:, :, :43], baseline["inputs"])
        np.testing.assert_allclose(timed["inputs"][1, :, 43], np.log1p([0., 1., 2., 3.]))
        self.assertFalse(replay.call_args.args[2].choice_model)
        self.assertEqual(self.anchor, before)

    def test_real_replay_future_fixations_and_final_choice_are_causal(self):
        model = parse_model_config(self.config["model"])
        trials = [dict(trial_id=1, node_values=np.arange(14) % 6 + 1, fixation_seq=[1, 3, 7],
                       chosen_path=self.geometry.paths[0], optimal_path=self.geometry.paths[1])]
        data = prepare_data(prepare_trials(trials, self.geometry), model)
        run = run_model(data, self.geometry, model, self.params)
        before = recurrent.make_inputs(data, run, np.array([[100., 200., 300.]]))
        changed = replace(data, chosen_paths=self.geometry.paths[[7]])
        after = recurrent.make_inputs(changed, run_model(changed, self.geometry, model, self.params),
                                      np.array([[100., 200., 300.]]))
        np.testing.assert_array_equal(before, after)
        changed = replace(changed, fixations=np.array([[1, 14, 2]]))
        after = recurrent.make_inputs(changed, run_model(changed, self.geometry, model, self.params),
                                      np.array([[100., 900., 1000.]]))
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
        self.assertFalse(np.array_equal(before[:, 2], after[:, 2]))

    def test_test_gate_before_io_and_explicit_synthetic_final_access(self):
        with patch.object(recurrent.common, "load_subset") as load:
            for allow in (False, "true", 1):
                with self.assertRaisesRegex(ValueError, "allow_test=True"):
                    recurrent.prepare_subset({}, "test", allow_test=allow)
            load.assert_not_called()
        result = recurrent.prepare_subset(self.anchor, "test", allow_test=True)
        np.testing.assert_array_equal(result["trial_ids"], [40])
        np.testing.assert_array_equal(result["targets"], [[7, 8, 9]])

    def test_rejects_nonbelief_snapshots_before_loading(self):
        bads = []
        for key, value in (("fit_seed", 1234), ("schema_version", "old-whole-data")):
            bad = deepcopy(self.anchor)
            bad[key] = value
            bads.append(bad)
        for name in ("model", "params"):
            for key, value in (("choice_model", False), ("path_attention", False),
                               ("duration_observation", False), ("choice_beta_value", 1.)):
                bad = deepcopy(self.anchor)
                bad[name][key] = value
                bads.append(bad)
        bad = deepcopy(self.anchor)
        bad["params"]["q_near"] = np.nan
        bads.append(bad)
        with patch.object(recurrent.common, "load_subset") as load:
            for bad in bads:
                with self.assertRaises(ValueError):
                    recurrent.prepare_subset(bad, "train")
            load.assert_not_called()

    def test_snapshot_loader_legacy_default_and_explicit_source_resolution(self):
        path = self.root / recurrent.DEFAULT_SNAPSHOT
        path.parent.mkdir(parents=True)
        path.write_text(yaml.safe_dump(self.anchor))
        checkpoint = {"config": {"anchor": "discarded/result.joblib"},
                      "anchor_sha256": self.anchor["source"]["sha256"], "split": self.split}
        before = path.read_bytes()
        with patch.object(recurrent.joblib, "load", side_effect=AssertionError("No joblib anchor loading")):
            loaded = recurrent.load_anchor(checkpoint)
            self.assertEqual(loaded["source"], self.anchor["source"])
            self.assertEqual(loaded["params"]["q_near"], self.params.q_near)
            self.assertEqual(recurrent.load_anchor(checkpoint, path), loaded)
            self.assertEqual(recurrent.load_anchor(snapshot_path=path), loaded)
        self.assertEqual(path.read_bytes(), before)
        checkpoint["anchor_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "source SHA-256"):
            recurrent.load_anchor(checkpoint)
        with self.assertRaisesRegex(ValueError, "source SHA-256"):
            recurrent.load_anchor(checkpoint, path)

    def test_snapshot_loader_checks_new_snapshot_hash_and_split(self):
        path = self.root / "belief.yaml"
        path.write_text(yaml.safe_dump(self.anchor))
        checkpoint = {"config": {"anchor": str(path)}, "anchor_sha256": self.anchor["source"]["sha256"],
                      "snapshot_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "split": self.split}
        recurrent.load_anchor(checkpoint)
        checkpoint["snapshot_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "snapshot SHA-256"):
            recurrent.load_anchor(checkpoint)
        checkpoint.pop("snapshot_sha256")
        checkpoint["split"] = {**self.split, "dataset": "other"}
        with self.assertRaisesRegex(ValueError, "split"):
            recurrent.load_anchor(checkpoint)

    def test_duration_hash_paths_alignment_and_shapes(self):
        selected = self.frame.loc[self.frame.session_id == "01"]
        with patch.object(recurrent.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                recurrent.load_durations(selected, (3, 3), {**self.timed_config, "sha256": "0" * 64})
            load.assert_not_called()
        for path in ("../timed.joblib", str(self.timed_path)):
            with self.assertRaisesRegex(ValueError, "project-relative"):
                recurrent.load_durations(selected, (3, 3), {**self.timed_config, "path": path})
        with self.assertRaisesRegex(ValueError, "actual"):
            recurrent.load_durations(selected, (3, 3), {**self.timed_config, "mode": "shuffled"})
        for key, value, message in (("fixation_seq", (2, 3, 7), "sequence"),
                                    ("fixation_duration_ms", (100.,), "length"),
                                    ("session_id", "other", "sessions")):
            before = deepcopy(self.timed_frame)
            self.timed_frame.at[2, key] = value
            self.write_timed()
            with self.assertRaisesRegex(ValueError, message):
                recurrent.load_durations(selected, (3, 3), self.timed_config)
            self.timed_frame = before


if __name__ == "__main__":
    unittest.main()
