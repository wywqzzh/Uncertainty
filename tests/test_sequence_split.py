"""Synthetic checks for fixed session splits and sequence experiment configs."""

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml

from uncertainty.categorical import parse_fit_config, parse_model_config
from uncertainty.task import make_geometry


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "scripts/descriptive/sequence/configs"
spec = importlib.util.spec_from_file_location(
    "sequence_common", ROOT / "scripts/descriptive/sequence/common.py"
)
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)


class SequenceSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        root_patch = patch.object(common, "PROJECT_ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.path = self.root / "synthetic.joblib"
        self.config = yaml.safe_load((CONFIGS / "baseline.yaml").read_text())
        self.split = {
            "dataset": "synthetic",
            "path": "synthetic.joblib",
            "sha256": "",
            "train_sessions": ["01", "02"],
            "validation_sessions": ["03"],
            "test_sessions": ["04"],
        }
        paths = make_geometry(1.0).paths
        self.frame = pd.DataFrame([
            {
                "trial_uid": uid,
                "session_id": session,
                "choice_valid": valid,
                "node_values": np.full(14, 1 + uid % 6, dtype=np.float64),
                "fixation_seq": sequence,
                "chosen_path": paths[uid % 8].copy(),
                "optimal_path": paths[0].copy(),
            }
            for uid, session, valid, sequence in [
                (90, "01", True, []),
                (2, "03", True, []),
                (31, "01", True, [1, 2]),
                (4, "04", True, [8, 9, 10]),
                (19, "02", True, [3]),
                (6, "03", True, [1, 4]),
                (100, "99", False, [0]),
            ]
        ])
        self.write_source()

    def write_source(self):
        joblib.dump(self.frame, self.path)
        self.split["sha256"] = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_disjoint_complete_subsets_and_denominators(self):
        ids = []
        for subset, expected_ids, prediction_count, empty_count in [
            ("train", [90, 31, 19], 3, 1),
            ("validation", [2, 6], 2, 1),
            ("test", [4], 3, 0),
        ]:
            with self.subTest(subset=subset):
                data, geometry, model, frame = common.load_subset(self.config, self.split, subset)
                self.assertEqual(data.trial_ids.tolist(), expected_ids)
                self.assertEqual(frame.trial_uid.tolist(), expected_ids)
                self.assertEqual(data.trial_count, len(expected_ids))
                self.assertEqual(int(data.lengths.sum()), prediction_count)
                self.assertEqual(int(np.count_nonzero(data.lengths == 0)), empty_count)
                np.testing.assert_array_equal(data.chosen_paths, np.stack(frame.chosen_path))
                self.assertEqual(geometry.paths.shape, (8, 3))
                self.assertFalse(model.path_choice_gain)
                ids.append(set(expected_ids))
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        self.assertEqual(set.union(*ids), set(self.frame.loc[self.frame.choice_valid, "trial_uid"]))

    def test_limit_keeps_empty_trials_and_source_order(self):
        data, _, _, frame = common.load_subset(self.config, self.split, "train", trial_limit=1)
        self.assertEqual(data.trial_ids.tolist(), [90])
        self.assertEqual(data.fixations.shape, (1, 0))
        self.assertEqual(data.lengths.tolist(), [0])
        np.testing.assert_array_equal(data.chosen_paths, np.stack(frame.chosen_path))

    def test_joint_loader_preserves_all_terminal_labels(self):
        config = yaml.safe_load((CONFIGS / "joint-c03.yaml").read_text())
        data, _, model, frame = common.load_subset(config, self.split, "train")
        self.assertTrue(model.choice_model)
        self.assertEqual(data.trial_count, 3)
        self.assertEqual(data.lengths.tolist(), [0, 2, 1])
        np.testing.assert_array_equal(data.chosen_paths, np.stack(frame.chosen_path))

    def test_invalid_subset_or_limit_rejected_before_io(self):
        with patch.object(common.joblib, "load") as load:
            for subset in ("all", "Train", "", None):
                with self.subTest(subset=subset), self.assertRaisesRegex(ValueError, "subset"):
                    common.load_subset(self.config, self.split, subset)
            for limit in (0, -1, 1.5, True):
                with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "trial_limit"):
                    common.load_subset(self.config, self.split, "train", limit)
            load.assert_not_called()

    def test_source_hash_checked_before_deserialization(self):
        self.split["sha256"] = "0" * 64
        with patch.object(common.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                common.load_subset(self.config, self.split, "train")
            load.assert_not_called()

    def test_session_schema_rejects_duplicates_overlap_and_nonlists(self):
        for entries in (["01", "01"], ["03"], [], "01", [1]):
            with self.subTest(entries=entries):
                split = {**self.split, "train_sessions": entries}
                with self.assertRaises(ValueError):
                    common.load_subset(self.config, split, "train")

    def test_sessions_must_cover_valid_source_exactly(self):
        for entries in (["01"], ["01", "02", "05"]):
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, "cover"):
                common.load_subset(self.config, {**self.split, "train_sessions": entries}, "train")

    def test_duplicate_uid_across_subsets_rejected(self):
        self.frame.loc[3, "trial_uid"] = 90
        self.write_source()
        with self.assertRaisesRegex(ValueError, "trial_uid"):
            common.load_subset(self.config, self.split, "train")

    def test_source_identity_requires_project_relative_matching_filename(self):
        for path in (str(self.path), "../synthetic.joblib", "different.joblib"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                common.load_subset(self.config, {**self.split, "path": path}, "train")

    def test_other_subset_labels_are_not_prepared_or_validated(self):
        before = common.load_subset(self.config, self.split, "train")[0]
        for index in (1, 3, 5, 6):
            for column in ("node_values", "fixation_seq", "chosen_path", "optimal_path"):
                self.frame.at[index, column] = None
        self.write_source()
        after = common.load_subset(self.config, self.split, "train")[0]
        for name in ("value_indices", "fixations", "lengths", "trial_ids", "chosen_paths"):
            np.testing.assert_array_equal(getattr(before, name), getattr(after, name))

    def test_test_labels_do_not_change_validation_and_batches_are_separate(self):
        before = common.load_subset(self.config, self.split, "validation")[0]
        self.frame.at[3, "chosen_path"] = None
        self.write_source()
        after = common.load_subset(self.config, self.split, "validation")[0]
        train = common.load_subset(self.config, self.split, "train")[0]
        for name in ("value_indices", "fixations", "lengths", "trial_ids", "chosen_paths"):
            np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
            self.assertFalse(np.shares_memory(getattr(train, name), getattr(after, name)))

    def test_invalid_selected_label_rejected(self):
        self.frame.at[0, "chosen_path"] = [1, 1, 1]
        self.write_source()
        with self.assertRaisesRegex(ValueError, "path"):
            common.load_subset(self.config, self.split, "train")

    def test_load_does_not_mutate_config_split_or_write_files(self):
        config, split = deepcopy(self.config), deepcopy(self.split)
        files = set(self.root.iterdir())
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        common.load_subset(self.config, self.split, "train")
        self.assertEqual(config, self.config)
        self.assertEqual(split, self.split)
        self.assertEqual(files, set(self.root.iterdir()))
        self.assertEqual(digest, hashlib.sha256(self.path.read_bytes()).hexdigest())


class SequenceConfigTests(unittest.TestCase):
    def test_baseline_exactly_matches_raw_source_and_has_17_free_parameters(self):
        baseline = yaml.safe_load((CONFIGS / "baseline.yaml").read_text())
        source = yaml.safe_load((ROOT / "scripts/descriptive/categorical_entropy_static_raw.yaml").read_text())
        self.assertEqual(baseline, source)
        self.assertEqual(set(baseline), {"task", "model", "fit"})
        self.assertNotIn("choice_model", baseline["model"])
        fit = parse_fit_config(baseline["fit"], parse_model_config(baseline["model"]))
        self.assertEqual(len(fit.free_parameters), 17)

    def test_joint_configs_only_add_prespecified_choice_settings(self):
        baseline = yaml.safe_load((CONFIGS / "baseline.yaml").read_text())
        for name, weight in (("joint-c01", 0.1), ("joint-c03", 0.3), ("joint-c1", 1.0)):
            with self.subTest(name=name):
                config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
                model = parse_model_config(config["model"])
                fit = parse_fit_config(config["fit"], model)
                self.assertTrue(model.choice_model)
                self.assertEqual(fit.choice_lambda, weight)
                self.assertEqual(len(fit.free_parameters), 19)
                self.assertEqual(
                    [(p.name, p.lower, p.upper) for p in fit.free_parameters[-2:]],
                    [("choice_beta_value", -100.0, 100.0),
                     ("choice_beta_uncertainty", -100.0, 100.0)],
                )
                self.assertIs(config["model"].pop("choice_model"), True)
                self.assertEqual(config["fit"].pop("choice_lambda"), weight)
                self.assertEqual(len(config["fit"]["parameters"]), 19)
                for parameter in ("choice_beta_value", "choice_beta_uncertainty"):
                    self.assertEqual(config["fit"]["parameters"].pop(parameter), {"bounds": [-100.0, 100.0]})
                self.assertEqual(config, baseline)

    def test_locked_split_metadata(self):
        split = yaml.safe_load((CONFIGS / "split.yaml").read_text())
        self.assertEqual(set(split), {
            "dataset", "path", "sha256", "train_sessions", "validation_sessions", "test_sessions"
        })
        self.assertEqual(split["dataset"], "Xixi_mask_bhv-c0.0625_dedup")
        self.assertEqual(split["path"], "data/processed_eye/Xixi_mask_bhv/Xixi_mask_bhv-c0.0625_dedup.joblib")
        self.assertEqual(split["sha256"], "b1eaafa54e593ccab73fc91d0cdaddbb98f97f8f89b9a745584bed144053dd57")
        expected = {
            "train_sessions": ["260717", "260719", "260721", "260722", "260723", "260724", "260725",
                               "260726", "260727", "260729", "260730", "260731", "260801"],
            "validation_sessions": ["260802", "260803", "260804"],
            "test_sessions": ["260805", "260806", "260807"],
        }
        for name, sessions in expected.items():
            self.assertEqual(split[name], sessions)


if __name__ == "__main__":
    unittest.main()
