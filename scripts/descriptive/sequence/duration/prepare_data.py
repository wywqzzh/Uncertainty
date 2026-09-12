#!/usr/bin/env python
"""Append locked-rule fixation times without changing the processed dataset.

Plan section 6.1: remove center/blank segments before consecutive-node merging;
sum retained segment durations, never their enclosing time span. Extraction may
cover all sessions, but audits and duration statistics use choice-valid TRAIN
trials only. No model, prediction, fitting or shared subset loader is invoked.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import h5py
import joblib
import numpy as np
from pandas.testing import assert_frame_equal
import yaml

from scripts.data import process_dataset_eye as eye_source

existing = eye_source.existing
extract_segments = eye_source.extract_segments
RELATIVE = Path("Xixi_mask_bhv/Xixi_mask_bhv-c0.0625_dedup.joblib")
TIME_FIELDS = ("fixation_start_ms", "fixation_duration_ms")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge_segments(result):
    """Return node/start/duration tuples, excluding discarded segments and gaps."""
    nodes = np.asarray(result.nodes)
    starts = np.asarray(result.start_ms, dtype=np.float64)
    durations = np.asarray(result.duration_ms, dtype=np.float64)
    if nodes.ndim != 1 or nodes.shape != starts.shape or nodes.shape != durations.shape:
        raise ValueError("Segment nodes, starts and durations must be aligned 1D arrays")
    if (not np.isfinite(nodes).all() or np.any(nodes != np.floor(nodes))
            or np.any(nodes < -1) or np.any(nodes > 14)):
        raise ValueError("Invalid segment node; expected -1, 0 or 1..14")
    if (not np.isfinite(starts).all() or not np.isfinite(durations).all()
            or np.any(durations <= 0) or np.any(starts[1:] < starts[:-1] + durations[:-1])):
        raise ValueError("Segment times must be finite, positive-duration and non-overlapping")
    merged, first, total = [], [], []
    for node, start, duration in zip(nodes, starts, durations, strict=True):
        if node in (0, -1):
            continue
        if merged and node == merged[-1]:
            total[-1] += float(duration)
        else:
            merged.append(int(node))
            first.append(float(start))
            total.append(float(duration))
    return tuple(merged), tuple(first), tuple(total)


def read_trial(handle, row, *, return_debug=False):
    """Read only this saved row's BHV eye recording using the existing HDF API."""
    context = f"{Path(handle.filename).name} session={row.session_id} trial={row.session_trial_index} UID={row.trial_uid}"
    try:
        bhv = handle["BHV"]
        index = int(row.session_trial_index) - 1
        if index < 0 or index >= bhv["sample"].shape[1]:
            raise ValueError("session_trial_index outside BHV trial range")
        rate = (existing._group_scalar(handle, handle["MLConfig"], "AISampleRate")
                if "MLConfig/AISampleRate" in handle else 100.)
        if not np.isfinite(rate) or rate <= 0 or rate != row.eye_sample_rate:
            raise ValueError("Eye sample rate differs from saved row or is invalid")
        values = existing._hdf_array(handle, bhv["sample"], index).reshape(-1)
        number = existing._hdf_array(handle, bhv["trial_num"], index).item()
        contrast = existing._hdf_array(handle, bhv["unfix_shape_contrast_level"], index).item()
        if (number != row.trial_num or not np.array_equal(values, row.node_values)
                or contrast != row.contrast):
            raise ValueError("Raw trial identity/content differs from saved row")
        changes = existing._dereference(handle, bhv["VariableChanges"][0, index])
        result = extract_segments(
            existing._hdf_array(handle, bhv["Eye"], index).T,
            existing._hdf_array(handle, bhv["event_marker_time"], index).T,
            existing._group_scalar(handle, changes, "target_dist"),
            existing._group_scalar(handle, changes, "hold_radius"), rate,
            return_debug=return_debug)
        nodes, starts, durations = merge_segments(result)
        if nodes != row.fixation_seq:
            raise ValueError(f"Fixation sequence mismatch: saved={row.fixation_seq}, extracted={nodes}")
    except (ValueError, KeyError, TypeError, IndexError) as error:
        raise ValueError(f"{context}: {error}") from error
    return starts, durations, result


def audit_segments(row, result, starts, durations):
    """Check retained segments against actual 1 ms fixation cells for five trials."""
    retained = ~np.isin(result.nodes, (0, -1))
    for start, duration in zip(result.start_ms[retained], result.duration_ms[retained], strict=True):
        debug = result.debug
        if debug is None or debug.fixation_mask is None:
            raise ValueError(f"UID={row.trial_uid}: retained segment has no debug fixation mask")
        active = (debug.time_ms >= start) & (debug.time_ms < start + duration)
        if active.sum() != duration or not np.all(debug.fixation_mask[active]):
            raise ValueError(f"UID={row.trial_uid}: duration does not equal retained fixation cells")
    if sum(durations) != float(result.duration_ms[retained].sum()):
        raise ValueError(f"UID={row.trial_uid}: merged duration does not conserve retained cells")
    segments = [(int(n), float(s), float(d)) for n, s, d in
                zip(result.nodes, result.start_ms, result.duration_ms, strict=True)]
    print(f"AUDIT TRAIN UID={row.trial_uid} session={row.session_id} trial={row.session_trial_index}\n"
          f"  segments (node,start_ms,duration_ms)={segments}\n"
          f"  merged={list(zip(row.fixation_seq, starts, durations))}; retained_ms={sum(durations):g}", flush=True)


def add_timing(frame, raw_dir, audit_uids=()):
    """Audit first, then append exactly two columns in original row/index order."""
    if frame.trial_uid.duplicated().any() or frame.duplicated(["session_id", "session_trial_index"]).any():
        raise ValueError("Trial UIDs and session/trial keys must be unique")
    if any(field in frame for field in TIME_FIELDS):
        raise ValueError("Input already contains timing columns")
    datasets = frame.dataset.unique()
    if len(datasets) != 1 or datasets[0] not in existing.CONTRAST_DATASETS:
        raise ValueError("Expected one BHV contrast dataset")
    paths, source_format = existing._source_files(raw_dir, existing.CONTRAST_DATASETS[datasets[0]])
    if source_format != "bhv":
        raise ValueError("Timing extraction requires raw BHV recordings")
    sources = {path.name[:6]: path for path in paths}
    if len(sources) != len(paths) or not set(frame.session_id).issubset(sources):
        raise ValueError("Raw BHV sessions must uniquely cover all saved rows")
    timings = {}
    by_uid = frame.set_index("trial_uid", drop=False)
    for uid in audit_uids:
        row = next(by_uid.loc[[uid]].itertuples(index=False))
        with h5py.File(sources[row.session_id], "r") as handle:
            starts, durations, result = read_trial(handle, row, return_debug=True)
        audit_segments(row, result, starts, durations)
        timings[uid] = (starts, durations)
    for session, rows in frame.groupby("session_id", sort=False):
        with h5py.File(sources[session], "r") as handle:
            for row in rows.itertuples(index=False):
                if row.trial_uid not in timings:
                    starts, durations, _ = read_trial(handle, row)
                    timings[row.trial_uid] = (starts, durations)
        print(f"timed session={session}: {len(rows)} rows", flush=True)
    timed = frame.copy(deep=True)
    for index, field in enumerate(TIME_FIELDS):
        timed[field] = [timings[uid][index] for uid in frame.trial_uid]
    assert_frame_equal(frame, timed[frame.columns], check_exact=True)
    if frame.attrs != timed.attrs:
        raise ValueError("Original frame attrs changed")
    return timed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed_eye" / RELATIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed_eye_timed" / RELATIVE)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--split-config", type=Path, default=ROOT / "scripts/descriptive/sequence/configs/split.yaml")
    parser.add_argument("--audit-seed", type=int, default=20260912)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    protected = (ROOT / "data/processed", ROOT / "data/processed_eye", args.raw_dir)
    if output == args.input.resolve() or any(output.is_relative_to(path.resolve()) for path in protected):
        parser.error("Output must not overwrite source, original processed data or raw data")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    start = perf_counter()
    split = yaml.safe_load(args.split_config.read_text())
    fingerprint = sha256(args.input)
    if fingerprint != split["sha256"] or args.input.stem != split["dataset"]:
        raise ValueError("Input dataset/fingerprint differs from locked split")
    frame = joblib.load(args.input)
    train_mask = frame.choice_valid & frame.session_id.isin(split["train_sessions"])
    train_ids = frame.loc[train_mask, "trial_uid"].sort_values().to_numpy()
    if not len(train_ids):
        raise ValueError("No choice-valid TRAIN trials for timing audit")
    audit_ids = np.random.default_rng(args.audit_seed).choice(train_ids, min(5, len(train_ids)), replace=False)
    print(f"input_sha256={fingerprint}; rows={len(frame)}; audit_seed={args.audit_seed}", flush=True)
    timed = add_timing(frame, args.raw_dir, audit_ids)
    if sha256(args.input) != fingerprint:
        raise ValueError("Source file changed during extraction")
    existing._save(timed, output)
    saved = joblib.load(output)
    assert_frame_equal(timed, saved, check_exact=True)
    if saved.attrs != frame.attrs:
        raise ValueError("Saved attrs differ from original")
    lengths = frame.fixation_seq.map(len)
    print(f"saved {output}\nrows={len(timed)}; choice_valid={int(frame.choice_valid.sum())}; "
          f"empty_choice_valid={int((frame.choice_valid & lengths.eq(0)).sum())}; "
          "original columns/attrs/index/UID/sequence exactly preserved", flush=True)
    durations = np.concatenate([np.asarray(values, dtype=np.float64)
                                for values in timed.loc[train_mask, "fixation_duration_ms"]])
    if len(durations):
        quantiles = np.quantile(durations, [0, .5, .9, .95, 1])
        print(f"TRAIN only: trials={int(train_mask.sum())}; fixations={len(durations)}; "
              f"duration_ms mean={durations.mean():.6g}; min/median/p90/p95/max={quantiles.tolist()}", flush=True)
    print(f"output_sha256={sha256(output)}\nelapsed_seconds={perf_counter() - start:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
