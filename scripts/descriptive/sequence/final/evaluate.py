#!/usr/bin/env python
"""Frozen final evaluation. Default: hashes/saved IDs only, no subset loading.

Manifest: {dataset, candidates: {name: {path, sha256}}, anchor?: {path, sha256}}.
Paths are project-relative; every payload retains its own identical split.
--unlock-test first verifies ALL candidates on train/validation, then scores
test. One atomic evaluation.joblib stores metrics, never fits or trajectories.
"""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import joblib
import numpy as np
import yaml

from scripts.descriptive.sequence import common
from scripts.descriptive.sequence.evaluation import metrics
from uncertainty.categorical import run_model

SCHEMA = "sequence-final-v1"
FEATURE_SCHEMA = "causal-mean-entropy-previous-node-completed-time-v1"
IDENTITY = ("trial_ids", "sessions", "trial_prediction_count", "trial_count", "prediction_count")
COUNTS = (*IDENTITY, "step_count", "confusion", "choice_confusion", "trial_eye_hits1",
          "trial_eye_hits2", "trial_choice_hits1", "trial_choice_hits2")
LOSSES = ("eye_nll", "choice_nll", "eye_nll_mean", "choice_nll_mean", "selection_score",
          "trial_eye_nll", "trial_choice_nll")


def read_frozen(reference):
    relative = Path(reference["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Frozen artifact path must be project-relative without '..'")
    content = (ROOT / relative).read_bytes()
    if hashlib.sha256(content).hexdigest() != reference["sha256"]:
        raise ValueError(f"Frozen artifact SHA-256 mismatch: {relative}")
    return joblib.load(BytesIO(content))


def check_identity(values, split, subset):
    ids, sessions, lengths = (np.asarray(values[key]) for key in IDENTITY[:3])
    if (ids.ndim != 1 or sessions.shape != ids.shape or lengths.shape != ids.shape
            or len(np.unique(ids)) != len(ids) or values["trial_count"] != len(ids)
            or not len(ids) or not np.isfinite(lengths).all() or np.any(lengths < 0)
            or np.any(lengths != np.floor(lengths)) or values["prediction_count"] != lengths.sum()
            or values["prediction_count"] <= 0 or set(sessions) != set(split[f"{subset}_sessions"])):
        raise ValueError(f"Invalid saved {subset} IDs, sessions or counts")


def check_replay(actual, saved, context):
    for key in COUNTS:
        if not np.array_equal(actual[key], saved[key]):
            raise ValueError(f"{context}: exact count/ID mismatch: {key}")
    for key in LOSSES:
        left, right = np.asarray(actual[key]), np.asarray(saved[key])
        if (left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all()
                or not np.allclose(left, right, rtol=0., atol=1e-8)):
            raise ValueError(f"{context}: NLL mismatch: {key}")


def load_manifest(path):
    content = path.read_bytes()
    manifest = yaml.safe_load(content)
    if not isinstance(manifest.get("candidates"), dict) or not manifest["candidates"]:
        raise ValueError("Manifest requires named frozen candidates")
    candidates, anchors, split, reference = {}, {}, None, None
    anchor_hash = None
    for name, source in manifest["candidates"].items():
        payload = read_frozen(source)
        if payload["schema_version"] not in ("categorical-sequence-v1", "sequence-recurrent-v1"):
            raise ValueError(f"Unsupported result schema: {name}")
        if payload["dataset"] != manifest["dataset"] or payload["split"]["dataset"] != manifest["dataset"]:
            raise ValueError(f"Dataset mismatch: {name}")
        if split is None:
            split, reference = payload["split"], payload
            sessions = [split[f"{subset}_sessions"] for subset in ("train", "validation", "test")]
            flat = [session for group in sessions for session in group]
            if any(not group for group in sessions) or len(flat) != len(set(flat)):
                raise ValueError("Frozen split sessions must be nonempty and disjoint")
        if payload["split"] != split or manifest.get("split", split) != split:
            raise ValueError(f"Frozen split mismatch: {name}")
        for subset in ("train", "validation"):
            check_identity(payload[subset], split, subset)
            for key in IDENTITY:
                if not np.array_equal(payload[subset][key], reference[subset][key]):
                    raise ValueError(f"Candidate {subset} rows differ: {name}/{key}")
        if np.intersect1d(payload["train"]["trial_ids"], payload["validation"]["trial_ids"]).size:
            raise ValueError(f"Overlapping train/validation IDs: {name}")
        if payload["schema_version"] == "sequence-recurrent-v1":
            from scripts.descriptive.sequence.recurrent.data import load_anchor
            if (payload.get("feature_schema") != FEATURE_SCHEMA
                    or payload["model"] not in ("mlp16", "gru16", "gru16-time")
                    or payload["input_size"] != (45 if payload["model"].endswith("-time") else 43)):
                raise ValueError(f"Unsupported neural features/model: {name}")
            expected = {"path": payload["config"]["anchor"], "sha256": payload["anchor_sha256"]}
            if manifest.get("anchor", expected) != expected or anchor_hash not in (None, expected["sha256"]):
                raise ValueError(f"Neural anchor mismatch: {name}")
            anchor_hash = expected["sha256"]
            snapshot = manifest.get("belief_snapshot")
            if snapshot is not None:
                snapshot_path = Path(snapshot["path"])
                if snapshot_path.is_absolute() or ".." in snapshot_path.parts:
                    raise ValueError("Belief snapshot path must be project-relative")
                if hashlib.sha256((ROOT / snapshot_path).read_bytes()).hexdigest() != snapshot["sha256"]:
                    raise ValueError("Belief snapshot SHA-256 mismatch")
            anchor = load_anchor(payload, ROOT / snapshot["path"] if snapshot else None)
            if anchor["split"] != split:
                raise ValueError(f"Neural anchor split mismatch: {name}")
            anchors[name] = anchor
        candidates[name] = payload
    return manifest, hashlib.sha256(content).hexdigest(), split, candidates, anchors


def replay_candidate(payload, subset, anchor=None):
    if payload["schema_version"] == "categorical-sequence-v1":
        data, geometry, model, frame = common.load_subset(payload["evaluation_config"], payload["split"], subset)
        run = run_model(data, geometry, model, common.saved_parameters(payload["evaluation_params"]))
        return metrics(run, data, geometry, frame.session_id.astype(str))
    # Import PyTorch only for explicitly requested neural replay, never dry-run.
    import torch
    from scripts.descriptive.sequence.recurrent import fit
    from scripts.descriptive.sequence.recurrent.data import prepare_subset
    torch.set_num_threads(1)
    timed = payload["model"].endswith("-time")
    prepared = prepare_subset(anchor, subset, payload["config"]["duration"] if timed else None,
                              allow_test=subset == "test")
    network = fit.make_network("mlp" if payload["model"] == "mlp16" else "gru",
                               payload["input_size"], payload["config"]["hidden_size"]).to("cpu", dtype=torch.float64)
    network.load_state_dict({key: torch.from_numpy(value) for key, value in payload["state_dict"].items()})
    mean_length = payload["train"]["prediction_count"] / payload["train"]["trial_count"]
    return fit.evaluate(network, fit.tensors(prepared, "cpu", timed), prepared, payload["config"], mean_length)


def evaluate_manifest(manifest_path, output_dir, *, unlock_test=False):
    manifest, digest, split, candidates, anchors = load_manifest(Path(manifest_path))
    if unlock_test is not True:
        print(f"DRY RUN: validated {len(candidates)} frozen candidates; no subsets loaded; manifest_sha256={digest}")
        return None
    output = Path(output_dir) / "evaluation.joblib"
    if output.exists():
        saved = joblib.load(output)
        if (saved.get("schema_version") != SCHEMA or saved.get("manifest_sha256") != digest
                or saved.get("manifest") != manifest or saved.get("split") != split
                or saved.get("dataset") != manifest["dataset"] or set(saved["candidates"]) != set(candidates)):
            raise ValueError("Existing final evaluation does not match the frozen manifest")
        for name, payload in candidates.items():
            row = saved["candidates"][name]
            keys = ("fit_seed", "schema_version") + (("model", "best_epoch") if "model" in payload else ())
            if (row["source"] != manifest["candidates"][name]
                    or any(row.get(key) != payload[key] for key in keys)):
                raise ValueError(f"Existing candidate provenance mismatch: {name}")
            for subset in ("train", "validation", "test"):
                check_identity(row[subset], split, subset)
            for subset in ("train", "validation"):
                check_replay(row[subset], payload[subset], f"existing {name}/{subset}")
            check_replay(row["test"], row["test"], f"existing {name}/test")
        print(f"Reusing completed {output}; no second test evaluation")
        return saved
    results = {}
    # This barrier must cover ALL candidates before any test data is requested.
    for name, payload in candidates.items():
        row = {"source": manifest["candidates"][name], "fit_seed": payload["fit_seed"],
               "schema_version": payload["schema_version"]}
        if "model" in payload:
            row.update(model=payload["model"], best_epoch=payload["best_epoch"])
        for subset in ("train", "validation"):
            row[subset] = replay_candidate(payload, subset, anchors.get(name))
            check_replay(row[subset], payload[subset], f"{name}/{subset}")
        results[name] = row
    reference = None
    for name, payload in candidates.items():
        values = replay_candidate(payload, "test", anchors.get(name))
        check_identity(values, split, "test")
        if reference is None:
            reference = values
        if any(not np.array_equal(values[key], reference[key]) for key in IDENTITY):
            raise ValueError(f"Candidate test rows differ: {name}")
        if np.intersect1d(values["trial_ids"], np.r_[payload["train"]["trial_ids"], payload["validation"]["trial_ids"]]).size:
            raise ValueError(f"Test IDs overlap training/validation: {name}")
        if any(not np.isfinite(values[key]).all() for key in LOSSES):
            raise ValueError(f"Non-finite test NLL: {name}")
        results[name]["test"] = values
    result = {"schema_version": SCHEMA, "manifest_sha256": digest, "manifest": manifest,
              "dataset": manifest["dataset"], "split": split, "candidates": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        joblib.dump(result, temporary, compress=3)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"saved {output}")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration/categorical_sequence/final")
    parser.add_argument("--unlock-test", action="store_true", help="Explicitly permit test after all train/validation checks")
    args = parser.parse_args(argv)
    evaluate_manifest(args.manifest, args.output_dir, unlock_test=args.unlock_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
