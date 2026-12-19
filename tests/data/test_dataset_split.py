"""Whole-trial random splits and condition filtering share one task population."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.behavior.observable import paired_frames
from uncertainty.config import default_config
from uncertainty.data.datasets import DATASET_PATHS, load_dataset
from uncertainty.data.splits import select_trials, session_split, trial_split
from uncertainty.models.baseline import SCHEMA
from uncertainty.models.baseline import build_model_from_config as build_model
from uncertainty.paths import fit_path
from uncertainty.simulation import baseline as simulate
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import save_result


class DatasetSplitTests(unittest.TestCase):
    def setUp(self):
        self.config = default_config()
        self.geometry = make_geometry(**self.config["task"])
        path = tuple(self.geometry.paths[0])
        self.frame = pd.DataFrame(
            [
                dict(
                    trial_uid=100 + index,
                    session_id=f"session-{index // 10}",
                    node_values=tuple(np.resize(np.arange(1, 7), 14)),
                    fixation_seq=(1, 3) if index % 2 else (),
                    chosen_path=path,
                    optimal_path=path,
                    choice_valid=index != 0,
                    is_optimal=True,
                    reveal_radius=1.4 if index % 3 == 0 else 2.4,
                )
                for index in range(40)
            ]
        )

    def test_trial_partition_is_seeded_disjoint_and_complete(self):
        frame = select_trials(self.frame, "Xixi_mask_bhv-fixture")
        split = trial_split(frame, 1234)
        self.assertEqual([len(ids) for ids in split.values()], [27, 6, 6])
        self.assertEqual(split, trial_split(frame, 1234))
        self.assertNotEqual(split, trial_split(frame, 4321))
        groups = [set(ids) for ids in split.values()]
        self.assertEqual(set.union(*groups), set(frame.trial_uid))
        for first, second in ((0, 1), (0, 2), (1, 2)):
            self.assertFalse(groups[first] & groups[second])

    def test_radius_filter_applies_only_to_yaya_mask_before_splitting(self):
        for dataset in ("Yaya_mask_bhv-fixture", "Yaya_mask_mvb-fixture"):
            selected = select_trials(self.frame, dataset, 2.4)
            self.assertTrue(selected.choice_valid.all())
            self.assertTrue(np.allclose(selected.reveal_radius, 2.4))
            self.assertEqual(selected.attrs["reveal_radius_filter"], 2.4)
        for dataset in ("Xixi_mask_bhv-fixture", "Yaya20_dedup"):
            other = select_trials(self.frame.drop(columns="reveal_radius"), dataset, 2.4)
            self.assertEqual(len(other), int(self.frame.choice_valid.sum()))

    def test_saved_trial_ids_rebuild_exact_subsets_without_resplitting(self):
        dataset = "Yaya_mask_bhv-fixture"
        self.config["data"] = dict(split_method="trial", yaya_reveal_radius=2.4)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.joblib"
            joblib.dump(self.frame, source)
            with patch.dict(DATASET_PATHS, {dataset: source}):
                prepared = load_dataset(dataset, self.config)
                self.config["seed"] = 4321
                restored = load_dataset(dataset, self.config, split=prepared["split"])
        for subset, part in prepared["subsets"].items():
            trials = part["trials"]
            self.assertEqual(set(trials.trial_ids), set(prepared["split"][subset]))
            np.testing.assert_array_equal(trials.trial_ids, restored["subsets"][subset]["trials"].trial_ids)
            for uid, length in zip(trials.trial_ids, trials.lengths):
                self.assertEqual(
                    length, len(self.frame.loc[self.frame.trial_uid == uid, "fixation_seq"].iloc[0])
                )

    def test_explicit_session_split_remains_available(self):
        self.config["data"]["split_method"] = "session"
        dataset = "Xixi_mask_bhv-fixture"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.joblib"
            joblib.dump(self.frame, source)
            with patch.dict(DATASET_PATHS, {dataset: source}):
                prepared = load_dataset(dataset, self.config)
        self.assertEqual(prepared["split"], session_split(self.frame))

    def test_simulation_and_mechanism_pair_only_selected_trials(self):
        torch.set_num_threads(1)
        dataset = "Yaya_mask_bhv-fixture"
        self.config["data"] = dict(split_method="trial", yaya_reveal_radius=2.4)
        model = build_model(self.config, self.geometry)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.joblib"
            joblib.dump(self.frame, source)
            save_result(
                fit_path(root, dataset),
                dict(
                    schema_version=SCHEMA,
                    config=self.config,
                    state_dict={key: value.detach().numpy() for key, value in model.state_dict().items()},
                ),
            )
            with patch.dict(DATASET_PATHS, {dataset: source}):
                simulate.simulate_dataset(
                    dataset,
                    root,
                    root,
                    fit_seed=1234,
                    seed=1234,
                    device="cpu",
                    policy="stochastic",
                    max_fixations=0,
                    overwrite=False,
                )
                real, generated = paired_frames(dataset, root, max_fixations=0)
        expected = select_trials(self.frame, dataset, 2.4)
        self.assertEqual(real.trial_uid.tolist(), expected.trial_uid.tolist())
        self.assertEqual(generated.trial_uid.tolist(), expected.trial_uid.tolist())
        self.assertEqual(generated.attrs["reveal_radius_filter"], 2.4)


if __name__ == "__main__":
    unittest.main()
