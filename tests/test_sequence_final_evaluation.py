"""Synthetic/mock-only final unlock barriers, provenance and replay checks."""

import builtins
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib.util
from io import StringIO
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

from scripts.descriptive.sequence.final import evaluate as final
from uncertainty.categorical import CategoricalParams
from uncertainty.task import make_geometry


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(final, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.output = self.root / "output"
        self.manifest_path = self.root / "frozen.yaml"
        self.geometry = make_geometry(1.)
        self.config = {"task": {"scale": 1.}, "model": {"choice_model": True}, "fit": {}}
        self.split = {"dataset": "synthetic", "path": "never-open-original.joblib", "sha256": "0" * 64,
                      "train_sessions": ["01"], "validation_sessions": ["02"], "test_sessions": ["03"]}
        self.params = CategoricalParams(.8, .2, 2., .1, -.2, .3, .4, .5, (.1, .2, .3), .6,
                                        choice_beta_value=.7, choice_beta_uncertainty=.8)
        self.batches, self.summaries = {}, {}
        for subset, offset, session in (("train", 1, "01"), ("validation", 3, "02"), ("test", 5, "03")):
            data = SimpleNamespace(fixations=np.array([[1], [-1]]), lengths=np.array([1, 0]),
                                   trial_count=2, max_fixations=1, trial_ids=np.array([offset, offset + 1]),
                                   chosen_paths=self.geometry.paths[:2])
            frame = pd.DataFrame({"session_id": [session] * 2})
            run = SimpleNamespace(fixation_probabilities=np.full((2, 1, 14), 1 / 14),
                                  fixation_losses=np.array([[np.log(14)], [0.]]),
                                  choice_probabilities=np.full((2, 8), 1 / 8),
                                  choice_log_probabilities=np.full((2, 8), -np.log(8)),
                                  score=SimpleNamespace(exploration_nll=np.log(14)))
            self.batches[subset] = (data, self.geometry, SimpleNamespace(), frame, run)
            self.summaries[subset] = final.metrics(run, data, self.geometry, frame.session_id)
        self.payloads = {name: self.payload(index) for index, name in enumerate(("first", "second"), 1)}
        self.manifest = {"dataset": "synthetic", "candidates": {}}
        for name, payload in self.payloads.items():
            self.manifest["candidates"][name] = self.write_payload(name, payload)
        self.write_manifest()

    def payload(self, seed):
        return {"schema_version": "categorical-sequence-v1", "dataset": "synthetic", "fit_seed": seed,
                "split": deepcopy(self.split), "config": deepcopy(self.config),
                "evaluation_config": deepcopy(self.config), "evaluation_params": asdict(self.params),
                "fit_result": {"objective_value": 10., "params": {"deliberately": "not evaluation params"}},
                "trial_ids": self.summaries["train"]["trial_ids"].copy(),
                "train": deepcopy(self.summaries["train"]), "validation": deepcopy(self.summaries["validation"])}

    def write_payload(self, name, payload):
        path = self.root / f"{name}.joblib"
        joblib.dump(payload, path, compress=3)
        return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    def write_manifest(self):
        self.manifest_path.write_text(yaml.safe_dump(self.manifest, sort_keys=False))

    def add_neural(self):
        anchor = self.write_payload("anchor", self.payload(1353))
        self.manifest["anchor"] = anchor
        snapshot = {"schema_version": "sequence-belief-v1", "source": {**anchor, "seed": 1353},
                    "split": deepcopy(self.split), "task": {"scale": 1.}, "model": {},
                    "params": {k: v for k, v in asdict(self.params).items()
                               if v is not None and not k.startswith("choice_")}}
        snapshot_path = self.root / "belief.yaml"
        snapshot_path.write_text(yaml.safe_dump(snapshot))
        self.manifest["belief_snapshot"] = {"path": snapshot_path.name,
                                             "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest()}
        neural = self.payload(1234)
        neural.update(schema_version="sequence-recurrent-v1", model="gru16-time", input_size=45,
                      best_epoch=2, state_dict={"synthetic": np.zeros(1)}, feature_schema=final.FEATURE_SCHEMA,
                      anchor_sha256=anchor["sha256"])
        neural["config"] = {"anchor": anchor["path"], "duration": {"path": "unread-timed.joblib", "sha256": "1" * 64}}
        self.payloads["neural"] = neural
        self.manifest["candidates"]["neural"] = self.write_payload("neural", neural)
        self.write_manifest()

    def run_mocked(self, *, unlock=True, bad=None):
        calls = []
        def replay(payload, subset, anchor):
            calls.append((payload["fit_seed"], subset))
            if subset == "test":
                expected = {(value["fit_seed"], part) for value in self.payloads.values() for part in ("train", "validation")}
                self.assertTrue(expected.issubset(calls), calls)
            result = deepcopy(self.summaries[subset])
            if bad == (payload["fit_seed"], subset):
                result["eye_nll"] += 1e-6
            return result
        with patch.object(final, "replay_candidate", side_effect=replay), redirect_stdout(StringIO()):
            result = final.evaluate_manifest(self.manifest_path, self.output, unlock_test=unlock)
        return result, calls

    def test_default_cli_dry_run_including_neural_never_loads_subsets_or_torch(self):
        self.add_neural()
        original_import = builtins.__import__
        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("Dry-run must not import torch")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=no_torch), \
                patch.object(final.common, "load_subset", side_effect=AssertionError("No subset loading")), \
                patch.object(final, "replay_candidate", side_effect=AssertionError("No replay")), redirect_stdout(StringIO()):
            self.assertEqual(final.main(["--manifest", str(self.manifest_path), "--output-dir", str(self.output)]), 0)
        self.assertFalse(self.output.exists())

    def test_all_candidates_train_validation_barrier_then_atomic_metrics_only(self):
        self.add_neural()
        result, calls = self.run_mocked()
        self.assertEqual([subset for _, subset in calls], ["train", "validation"] * 3 + ["test"] * 3)
        output = self.output / "evaluation.joblib"
        saved = joblib.load(output)
        self.assertEqual(saved["manifest_sha256"], hashlib.sha256(self.manifest_path.read_bytes()).hexdigest())
        self.assertEqual(saved["candidates"]["neural"]["best_epoch"], 2)
        for row in result["candidates"].values():
            for subset in ("train", "validation", "test"):
                self.assertEqual(set(row[subset]), set(self.summaries[subset]))
            self.assertNotIn("state_dict", row)
            self.assertNotIn("inputs", row)
        self.assertEqual(list(self.output.iterdir()), [output])

    def test_last_candidates_validation_failure_prevents_any_test(self):
        self.add_neural()
        calls = []
        def replay(payload, subset, anchor):
            calls.append(subset)
            self.assertNotEqual(subset, "test")
            result = deepcopy(self.summaries[subset])
            if payload["fit_seed"] == 1234 and subset == "validation":
                result["choice_nll"] += 1e-6
            return result
        with patch.object(final, "replay_candidate", side_effect=replay):
            with self.assertRaisesRegex(ValueError, "neural/validation.*choice_nll"):
                final.evaluate_manifest(self.manifest_path, self.output, unlock_test=True)
        self.assertEqual(calls, ["train", "validation"] * 3)
        self.assertFalse(self.output.exists())

    def test_nll_tolerance_and_exact_counts(self):
        saved = self.summaries["train"]
        actual = deepcopy(saved)
        actual["eye_nll"] += 5e-9
        final.check_replay(actual, saved, "synthetic")
        actual["eye_nll"] += 1e-8
        with self.assertRaisesRegex(ValueError, "NLL mismatch"):
            final.check_replay(actual, saved, "synthetic")
        for key in ("prediction_count", "trial_eye_hits1", "choice_confusion", "trial_ids"):
            actual = deepcopy(saved)
            actual[key] = np.asarray(actual[key]) + 1
            with self.assertRaisesRegex(ValueError, "exact count/ID mismatch"):
                final.check_replay(actual, saved, "synthetic")

    def test_hash_checked_before_deserialization_and_paths_are_relative(self):
        reference = self.manifest["candidates"]["first"]
        with patch.object(final.joblib, "load") as load:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                final.read_frozen({**reference, "sha256": "0" * 64})
            load.assert_not_called()
        for path in ("../first.joblib", str(self.root / "first.joblib")):
            with self.assertRaisesRegex(ValueError, "project-relative"):
                final.read_frozen({**reference, "path": path})

    def test_split_ids_schema_and_neural_anchor_mismatches_fail_before_replay(self):
        for kind in ("split", "ids", "schema"):
            candidate = deepcopy(self.payloads["second"])
            if kind == "split":
                candidate["split"]["sha256"] = "2" * 64
            elif kind == "ids":
                candidate["validation"]["trial_ids"] = np.array([7, 8])
            else:
                candidate["schema_version"] = "old-whole-data"
            self.manifest["candidates"]["second"] = self.write_payload("second", candidate)
            self.write_manifest()
            with patch.object(final, "replay_candidate") as replay:
                with self.assertRaises(ValueError):
                    final.evaluate_manifest(self.manifest_path, self.output, unlock_test=True)
                replay.assert_not_called()
        self.manifest["candidates"]["second"] = self.write_payload("second", self.payloads["second"])
        self.add_neural()
        self.manifest["anchor"]["sha256"] = "3" * 64
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "anchor mismatch"):
            final.load_manifest(self.manifest_path)

    def test_completed_resume_performs_no_second_replay_and_rejects_changed_manifest(self):
        self.run_mocked()
        with patch.object(final, "replay_candidate", side_effect=AssertionError("Never repeat test")), redirect_stdout(StringIO()):
            final.evaluate_manifest(self.manifest_path, self.output, unlock_test=True)
            self.manifest_path.write_text(self.manifest_path.read_text() + "\n# Changed freeze\n")
            with self.assertRaisesRegex(ValueError, "does not match"):
                final.evaluate_manifest(self.manifest_path, self.output, unlock_test=True)

    def test_failed_atomic_write_leaves_no_partial_result(self):
        def fail_dump(result, path, **kwargs):
            path.write_bytes(b"partial")
            raise OSError("synthetic write failure")
        with patch.object(final.joblib, "dump", side_effect=fail_dump):
            with self.assertRaisesRegex(OSError, "write failure"):
                self.run_mocked()
        self.assertFalse(list(self.output.iterdir()))

    def test_incomplete_or_nonfinite_resume_is_rejected_without_replay(self):
        result, _ = self.run_mocked()
        for kind in ("missing", "nonfinite", "provenance"):
            with self.subTest(kind=kind):
                broken = deepcopy(result)
                row = broken["candidates"]["second"]
                if kind == "missing":
                    del row["test"]["choice_nll"]
                elif kind == "nonfinite":
                    row["test"]["eye_nll"] = np.nan
                else:
                    row["schema_version"] = "wrong"
                joblib.dump(broken, self.output / "evaluation.joblib")
                with patch.object(final, "replay_candidate", side_effect=AssertionError("No replay")):
                    with self.assertRaises((ValueError, KeyError)):
                        final.evaluate_manifest(self.manifest_path, self.output, unlock_test=True)

    def test_categorical_replay_uses_saved_eval_config_and_params(self):
        payload = self.payloads["first"]
        data, geometry, model, frame, run = self.batches["train"]
        with patch.object(final.common, "load_subset", return_value=(data, geometry, model, frame)) as load, \
                patch.object(final, "run_model", return_value=run) as replay:
            result = final.replay_candidate(payload, "train")
        self.assertIs(load.call_args.args[0], payload["evaluation_config"])
        self.assertIs(load.call_args.args[1], payload["split"])
        self.assertEqual(load.call_args.args[2], "train")
        self.assertEqual(asdict(replay.call_args.args[3]), payload["evaluation_params"])
        final.check_replay(result, payload["train"], "synthetic")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Optional independent torch environment")
    def test_neural_numpy_checkpoint_cpu_replay_and_saved_training_denominator(self):
        import torch
        from scripts.descriptive.sequence.recurrent import data as recurrent_data, fit
        torch.set_num_threads(1)
        data, geometry, _, frame, _ = self.batches["test"]  # Entirely synthetic.
        prepared = {"inputs": np.random.default_rng(17).normal(size=(2, 2, 45)),
                    "targets": np.array([[0], [-1]]), "choice_targets": np.array([0, 1]),
                    "lengths": data.lengths, "data": data, "geometry": geometry,
                    "sessions": frame.session_id.to_numpy()}
        network = fit.make_network("gru", 45, 16)
        config = {"hidden_size": 16, "choice_lambda": .3, "accuracy_lambda": 2., "accuracy_tau": .02,
                  "duration": {"path": "never-read-synthetic.joblib", "sha256": "0" * 64}}
        payload = {"schema_version": "sequence-recurrent-v1", "model": "gru16-time", "input_size": 45,
                   "config": config, "train": {"prediction_count": 22438, "trial_count": 3357},
                   "state_dict": {key: value.detach().numpy().copy() for key, value in network.state_dict().items()}}
        expected = fit.evaluate(network, fit.tensors(prepared, "cpu", True), prepared, config, 22438 / 3357)
        anchor = object()
        with patch.object(recurrent_data, "prepare_subset", return_value=prepared) as prepare, \
                patch.object(fit, "evaluate", wraps=fit.evaluate) as evaluate:
            actual = final.replay_candidate(payload, "test", anchor)
        self.assertIs(prepare.call_args.args[0], anchor)
        self.assertIs(prepare.call_args.args[2], config["duration"])
        self.assertEqual(prepare.call_args.kwargs, {"allow_test": True})
        self.assertEqual(evaluate.call_args.args[4], 22438 / 3357)
        self.assertEqual(next(evaluate.call_args.args[0].parameters()).device.type, "cpu")
        self.assertEqual(next(evaluate.call_args.args[0].parameters()).dtype, torch.float64)
        final.check_replay(actual, expected, "synthetic neural")


if __name__ == "__main__":
    unittest.main()
