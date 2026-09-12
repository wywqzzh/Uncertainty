"""Small real network fits exercise checkpoint selection and deterministic replay."""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "The independent benchmark environment supplies PyTorch")
class RecurrentFitTests(unittest.TestCase):
    def setUp(self):
        from scripts.descriptive.sequence.recurrent import fit
        from uncertainty.task.geometry import make_geometry
        self.fit = fit
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        geometry = make_geometry(1.)
        lengths = np.array([0, 1, 3])
        fixation = np.array([[-1, -1, -1], [1, -1, -1], [2, 5, 11]])
        data = SimpleNamespace(fixations=fixation, lengths=lengths, chosen_paths=geometry.paths[:3],
                               trial_count=3, max_fixations=3, trial_ids=np.arange(3))
        self.prepared = {"inputs": np.random.default_rng(7).normal(size=(3, 4, 45)),
                         "targets": np.where(fixation > 0, fixation - 1, -1), "choice_targets": np.arange(3),
                         "lengths": lengths, "sessions": np.array(["synthetic"] * 3), "data": data, "geometry": geometry}
        self.cache = self.root / "cache.joblib"
        joblib.dump({"train": self.prepared, "validation": self.prepared, "gamma": 5.,
                     "split": {"dataset": "synthetic"}, "anchor_sha256": "synthetic",
                     "feature_schema": "synthetic"}, self.cache)
        self.config = {"hidden_size": 16, "learning_rate": .001, "batch_size": 2, "max_epochs": 4,
                       "patience": 2, "relative_improvement": 1e-6, "gradient_clip": 5.,
                       "choice_lambda": .3, "accuracy_lambda": 2., "accuracy_tau": .02, "gamma_lambda": .01}

    def task(self, path, smoke=False, seed=1234):
        return (self.cache, self.config, "mlp16", seed, "cpu", path, smoke)

    def test_seed_reproducibility_and_saved_checkpoint_metrics(self):
        left, right = self.root / "a.joblib", self.root / "b.joblib"
        self.fit.fit_one(self.task(left))
        self.fit.fit_one(self.task(right))
        a, b = joblib.load(left), joblib.load(right)
        self.assertEqual(a["best_epoch"], b["best_epoch"])
        for key in a["state_dict"]:
            np.testing.assert_array_equal(a["state_dict"][key], b["state_dict"][key])
        network = self.fit.make_network("mlp", 43, 16)
        network.load_state_dict({key: torch.from_numpy(value) for key, value in a["state_dict"].items()})
        replay = self.fit.evaluate(network, self.fit.tensors(self.prepared, "cpu", False), self.prepared,
                                   self.config, self.prepared["lengths"].mean())
        self.assertAlmostEqual(replay["selection_score"], a["validation"]["selection_score"], places=14)
        self.assertAlmostEqual(a["fit_result"]["objective_value"],
                               (replay["objective_per_training_prediction"] + .05) * 4, places=12)
        self.assertNotIn("test", a)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_patience_and_best_checkpoint_are_separate(self):
        original = self.fit.evaluate
        val_scores = iter([3., 3. - 1e-8, 3. - 2e-8])
        calls = 0
        def evaluate(*args):
            nonlocal calls
            result = original(*args)
            calls += 1
            if calls % 2 == 0:
                result["selection_score"] = next(val_scores)
            return result
        output = self.root / "checkpoint.joblib"
        with patch.object(self.fit, "evaluate", side_effect=evaluate):
            self.fit.fit_one(self.task(output))
        result = joblib.load(output)
        self.assertEqual((result["epochs"], result["best_epoch"], result["stop_reason"]), (3, 3, "patience"))

    def test_smoke_does_not_save_results(self):
        output = self.root / "no_output.joblib"
        self.fit.fit_one(self.task(output, smoke=True))
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
