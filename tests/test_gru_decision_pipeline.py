"""Small synthetic end-to-end tests; no formal result or TEST data is used."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch

from uncertainty.gru_decision import TrialTensors
from uncertainty.task import make_geometry, prepare_trials
from scripts.descriptive.gru_decision import analyze as analysis
from scripts.descriptive.gru_decision import common
from scripts.descriptive.gru_decision import fit as training


def fixture():
    geometry = make_geometry(scale=1., layout="bhv")
    prepared, tensors = {}, {}
    datasets = [f"condition-{i}" for i in range(5)]
    for condition, dataset in enumerate(datasets):
        rows = []
        for index, sequence in enumerate(([], [1], [2, 5], [1, 3, 7])):
            rows.append(dict(trial_id=condition * 10 + index, node_values=np.arange(14) % 6 + 1,
                             fixation_seq=sequence, chosen_path=geometry.paths[index],
                             optimal_path=geometry.paths[0]))
        trials = prepare_trials(rows, geometry)
        parts = {subset: dict(trials=trials, sessions=np.array(["fixture"] * 4))
                 for subset in ("train", "validation")}
        prepared[dataset] = dict(geometry=geometry, subsets=parts)
        tensors[dataset] = {subset: TrialTensors.from_trials(trials, geometry, condition)
                            for subset in parts}
    record = dict(schema_version=common.SCHEMA, group="xixi_bhv", fit_seed=1234,
                  config=dict(model=dict(hidden_size=10, num_layers=2, head_size=6, dropout=.1),
                              training=dict(batch_size=3, learning_rate=.001, weight_decay=.0001,
                                            max_epochs=4, patience=100, validation_interval=1,
                                            lr_patience=30, min_lr=1e-5, gradient_clip=5.)),
                  datasets=datasets, history=[], evaluation_stage="validation_only")
    return record, prepared, tensors


class GRUPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.record, self.prepared, self.tensors = fixture()

    def arguments(self, output, epochs=4, resume=False):
        return SimpleNamespace(threads=1, seed=1234, output=Path(output), group="xixi_bhv",
                               resume=resume, smoke_test=False, max_epochs=epochs, device="cpu")

    def run_fit(self, args):
        with patch.object(training, "initial_record", return_value=deepcopy(self.record)), \
             patch.object(training, "prepare", return_value=(self.prepared, self.tensors)), \
             redirect_stdout(io.StringIO()):
            return training.fit(args)

    def test_resume_preserves_optimizer_rng_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_fit(self.arguments(root / "full", epochs=4))
            self.run_fit(self.arguments(root / "resumed", epochs=2))
            self.run_fit(self.arguments(root / "resumed", epochs=4, resume=True))
            suffix = Path("xixi_bhv/seed-1234/training_state.pt")
            full = torch.load(root / "full" / suffix, weights_only=False)
            resumed = torch.load(root / "resumed" / suffix, weights_only=False)
            for key in full["model"]:
                torch.testing.assert_close(full["model"][key], resumed["model"][key], rtol=0, atol=0)
            self.assertEqual(full["best_score"], resumed["best_score"])
            self.assertEqual(full["scheduler"], resumed["scheduler"])
            self.assertEqual([r["train_loss"] for r in full["record"]["history"]],
                             [r["train_loss"] for r in resumed["record"]["history"]])

    def test_smoke_does_not_save_formal_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.arguments(Path(directory) / "absent")
            args.smoke_test = True
            self.run_fit(args)
            self.assertFalse(args.output.exists())

    def test_prepare_loads_only_requested_subsets(self):
        record = dict(self.record, split={name: dict(train=[1], validation=[2], test=[3])
                                         for name in self.record["datasets"]})
        def load(name, config, split, trial_limit):
            self.assertEqual(set(split), {"train", "validation"})
            return self.prepared[name]
        with patch.object(common, "load_dataset", side_effect=load):
            _, tensors = common.prepare(record, ("train", "validation"))
        self.assertTrue(all("test" not in parts for parts in tensors.values()))

    def test_analysis_plots_simulation_and_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.run_fit(self.arguments(root))
            checkpoint = root / "xixi_bhv/seed-1234/checkpoint.pt"
            args = SimpleNamespace(threads=1, checkpoint=checkpoint, device="cpu", subset="validation",
                                   output=root / "analysis", simulate=True, simulation_seeds=[9, 10],
                                   max_fixations=4, batch_size=3)
            with patch.object(analysis, "prepare", return_value=(self.prepared, self.tensors)), \
                 redirect_stdout(io.StringIO()):
                analysis.analyze(args)
            self.assertEqual(len(list(args.output.rglob("*.png"))), 17)
            self.assertEqual(len(list(args.output.rglob("*_state.joblib"))), 10)
            state_path = next(args.output.rglob("*_state.joblib"))
            frame_path = state_path.with_name(state_path.name.replace("_state.joblib", ".joblib"))
            frame = joblib.load(frame_path)
            self.assertNotIn("fixation_duration", frame)
            self.assertEqual(len(frame), 4)
            # The cached replay is tied to weights, task order, seed and partition.
            dataset = "condition-0"
            model, _ = common.load_checkpoint(checkpoint)
            data = self.prepared[dataset]
            folder = args.output / dataset / "simulation"
            first = analysis.simulate_condition(model, self.tensors[dataset]["validation"],
                data["subsets"]["validation"]["trials"], data["geometry"], folder,
                common.file_hash(checkpoint), [9, 10], 4, 3)
            second = analysis.simulate_condition(model, self.tensors[dataset]["validation"],
                data["subsets"]["validation"]["trials"], data["geometry"], folder,
                common.file_hash(checkpoint), [9, 10], 4, 3)
            np.testing.assert_array_equal(first[0].fixations, second[0].fixations)
            with self.assertRaises(ValueError):
                analysis.simulate_condition(model, self.tensors[dataset]["validation"],
                    data["subsets"]["validation"]["trials"], data["geometry"], folder,
                    "changed-weights", [9], 4, 3)

    def test_test_requires_finished_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.pt"
            with patch.object(analysis, "load_checkpoint", return_value=(None, dict(training_complete=False))):
                with self.assertRaises(ValueError):
                    analysis.analyze(SimpleNamespace(threads=1, checkpoint=path, device="cpu", subset="test"))


if __name__ == "__main__":
    unittest.main()
