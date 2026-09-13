"""Small real network fits exercise checkpoint selection and deterministic replay."""

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import yaml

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
                     "snapshot_sha256": "snapshot", "snapshot_source": {"sha256": "synthetic", "seed": 42},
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
        self.assertEqual(a["snapshot_sha256"], "snapshot")
        self.assertEqual(a["snapshot_source"], {"sha256": "synthetic", "seed": 42})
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

    def test_linear43_fit_and_final_replay(self):
        from scripts.descriptive.sequence.final import evaluate as final
        from scripts.descriptive.sequence.recurrent import data as recurrent_data
        outputs = [self.root / name for name in ("linear1.joblib", "linear2.joblib")]
        for output in outputs:
            self.fit.fit_one((self.cache, self.config, "linear43", 1234, "cpu", output, False))
        left, right = map(joblib.load, outputs)
        self.assertEqual(left["parameter_count"], 968)
        self.assertEqual(left["input_size"], 43)
        self.assertNotIn("test", left)
        self.assertEqual(left["best_epoch"], right["best_epoch"])
        for key in left["state_dict"]:
            np.testing.assert_array_equal(left["state_dict"][key], right["state_dict"][key])
        with patch.object(recurrent_data, "prepare_subset", return_value=self.prepared) as prepare:
            replay = final.replay_candidate(left, "validation", object())
        self.assertIsNone(prepare.call_args.args[2])
        self.assertFalse(prepare.call_args.kwargs["allow_test"])
        final.check_replay(replay, left["validation"], "linear43 synthetic")

    def test_linear43_cli_flat_layout_and_temporary_cache(self):
        config, _ = self.snapshot_config()
        config.pop("duration")
        config.update(models=["linear43"], seed=1234, count=2)
        config_path = self.root / "linear.yaml"
        config_path.write_text(yaml.safe_dump(config))
        output = self.root / "experiment"
        arguments = ["--config", str(config_path), "--output-dir", str(output),
                     "--flat-output", "--max-workers", "1"]
        cache = joblib.load(self.cache)
        cache_paths = []
        def prepare(configuration, path):
            cache_paths.append(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(cache, path)
            return cache
        with patch.object(self.fit, "prepare_cache", side_effect=prepare):
            self.assertEqual(self.fit.main(arguments), 0)
        files = sorted(output.glob("data/synthetic/*.joblib"))
        self.assertEqual([p.name for p in files], [f"synthetic_seed-{s}.joblib" for s in (1234, 1235)])
        self.assertFalse((output / "cache").exists())
        self.assertTrue(all(not path.exists() for path in cache_paths))
        for path in files:
            self.assertEqual(joblib.load(path)["model"], "linear43")
        from scripts.descriptive.sequence.recurrent import plot
        with patch.object(plot, "load_anchor"):
            self.assertEqual(plot.main(["--result-dir", str(output), "--flat-output"]), 0)
        self.assertTrue((output / "figs/synthetic/recurrent_learning_curves.png").exists())
        self.assertTrue((output / "figs/comparison/recurrent_seed_spread.png").exists())
        self.assertFalse((output / "linear43").exists())

    def test_linear43_cache_without_duration(self):
        config, _ = self.snapshot_config()
        config.pop("duration")
        with patch.object(self.fit, "prepare_subset", return_value=self.prepared) as prepare:
            cache = self.fit.prepare_cache(config, self.root / "untimed.joblib")
        self.assertIsNone(cache["duration"])
        self.assertTrue(all(call.args[2] is None for call in prepare.call_args_list))

    def snapshot_config(self):
        snapshot = yaml.safe_load((self.fit.root / "scripts/descriptive/sequence/configs/belief_anchor.yaml").read_text())
        snapshot["split"] = {"dataset": "synthetic"}
        snapshot["params"]["gamma"] = 5.
        path = self.root / "belief.yaml"
        path.write_text(yaml.safe_dump(snapshot))
        return {**self.config, "anchor": str(path), "duration": {"mode": "actual"}}, snapshot

    def test_prepare_cache_records_snapshot_and_rejects_changed_snapshot(self):
        config, snapshot = self.snapshot_config()
        path = self.root / "features.joblib"
        with patch.object(self.fit, "prepare_subset", return_value=self.prepared) as prepare:
            cache = self.fit.prepare_cache(config, path)
        self.assertEqual([call.args[1] for call in prepare.call_args_list], ["train", "validation"])
        self.assertEqual(cache["anchor_sha256"], snapshot["source"]["sha256"])
        self.assertEqual(cache["snapshot_source"], snapshot["source"])
        self.assertEqual(cache["snapshot_sha256"], hashlib.sha256(Path(config["anchor"]).read_bytes()).hexdigest())
        before = path.read_bytes()
        with patch.object(self.fit, "prepare_subset", side_effect=AssertionError("Cache should be reused")):
            self.fit.prepare_cache(config, path)
        self.assertEqual(path.read_bytes(), before)
        snapshot["params"]["gamma"] = 6.
        Path(config["anchor"]).write_text(yaml.safe_dump(snapshot))
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.fit.prepare_cache(config, path)
        self.assertEqual(path.read_bytes(), before)

    def test_legacy_cache_is_not_rewritten_and_new_fit_gets_provenance(self):
        config, snapshot = self.snapshot_config()
        cache = joblib.load(self.cache)
        cache.pop("snapshot_sha256")
        cache.pop("snapshot_source")
        cache.update(anchor_sha256=snapshot["source"]["sha256"], duration=config["duration"],
                     feature_schema="causal-mean-entropy-previous-node-completed-time-v1")
        joblib.dump(cache, self.cache)
        before = self.cache.read_bytes()
        with patch.object(self.fit, "prepare_subset", side_effect=AssertionError("Cache should be reused")):
            prepared = self.fit.prepare_cache(config, self.cache)
        self.assertEqual(prepared["snapshot_source"], snapshot["source"])
        self.assertEqual(self.cache.read_bytes(), before)
        output = self.root / "new.joblib"
        self.fit.fit_one((self.cache, config, "mlp16", 1234, "cpu", output, False))
        saved = joblib.load(output)
        self.assertEqual(saved["snapshot_source"], snapshot["source"])
        self.assertEqual(saved["snapshot_sha256"], prepared["snapshot_sha256"])
        self.assertEqual(self.cache.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
