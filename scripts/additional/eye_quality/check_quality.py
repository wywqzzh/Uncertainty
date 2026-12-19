"""Read-only audit of eye extraction for all choice-valid Yaya MVB trials."""
from concurrent.futures import ProcessPoolExecutor
import json
import time

import h5py
import joblib
import numpy as np
import pandas as pd

from uncertainty.data.preprocessing import (
    _dereference, _group_scalar, _hdf_array, extract_segments,
)
from uncertainty.paths import ROOT
from uncertainty.task import make_geometry

OUT = ROOT / "exploration/yaya_mask_mvb_eye_quality"


def check_session(task):
    session, records = task
    source = ROOT / "data/raw/Yaya_mvb_mat" / f"{session}_Yaya_mvb_mask_layer3_v260703.mat"
    trials, segments = [], []
    with h5py.File(source, "r") as handle:
        bhv = handle["BHV"]
        rate = _group_scalar(handle, handle["MLConfig"], "AISampleRate")
        for row in records:
            index = int(row["session_trial_index"]) - 1
            changes = _dereference(handle, bhv["VariableChanges"][0, index])
            distance = _group_scalar(handle, changes, "target_dist")
            radius = _group_scalar(handle, changes, "hold_radius")
            coordinates = make_geometry(distance, layout="bhv").coordinates
            eye = _hdf_array(handle, bhv["Eye"], index).T
            events = _hdf_array(handle, bhv["event_marker_time"], index).T
            result = extract_segments(eye, events, distance, radius, rate, return_debug=True)
            debug = result.debug
            valid = result.nodes > 0
            nodes = result.nodes[valid]
            dedup = nodes[np.r_[True, nodes[1:] != nodes[:-1]]] if len(nodes) else nodes
            np.testing.assert_array_equal(dedup, row["fixation_seq"])
            common = dict(session_id=session, trial_uid=row["trial_uid"],
                          session_trial_index=index + 1, contrast=row["contrast"], sample_rate=rate)
            trial = dict(**common, finite_eye=bool(np.isfinite(eye).all()),
                         fixation_count=len(dedup), node_segments=int(valid.sum()),
                         all_segments=len(result.nodes),
                         detector_ok=debug is not None and debug.saccade_mask is not None)
            if trial["detector_ok"]:
                trace = debug.smoothed_positions
                squared = ((trace[:, None, :] - coordinates[None, :, :]) ** 2).sum(axis=2)
                nearest = squared.argmin(axis=1)
                sample_node = np.where(squared.min(axis=1) <= radius ** 2, nearest, -1)
                trial.update(window_ms=len(trace), saccade_ms=int(debug.saccade_mask.sum()),
                             blank_ms=float(result.duration_ms[result.nodes == -1].sum()),
                             center_ms=float(result.duration_ms[result.nodes == 0].sum()),
                             node_ms=float(result.duration_ms[valid].sum()))
                for number, (node, mean, start, duration) in enumerate(zip(
                        result.nodes, result.positions, result.start_ms, result.duration_ms)):
                    first = int(round(start - debug.time_ms[0]))
                    stop = first + int(duration)
                    points = trace[first:stop]
                    d = np.linalg.norm(mean[None] - coordinates, axis=1)
                    closest = int(d.argmin())
                    label = int(node) if node >= 0 else closest
                    offset = mean - coordinates[label]
                    deviation = np.linalg.norm(points - mean, axis=1)
                    target_distance = np.linalg.norm(points - coordinates[label], axis=1)
                    occupancy = np.bincount(sample_node[first:stop] + 1, minlength=16)
                    segments.append(dict(
                        **common, segment_index=number, node=int(node),
                        start_ms=float(start), duration_ms=float(duration),
                        edge=number in (0, len(result.nodes) - 1),
                        nearest_node=closest, offset_deg=float(d[label]),
                        dx=float(offset[0]), dy=float(offset[1]),
                        spread_rms_deg=float(np.sqrt(np.mean(deviation ** 2))),
                        spread_p95_deg=float(np.quantile(deviation, .95)),
                        inside_roi_fraction=float(np.mean(target_distance <= radius)),
                        stable_task_rois=int(np.sum(occupancy[2:] >= 40)),
                        other_task_roi_ms=int(occupancy[2:].sum() - (occupancy[node + 1] if node > 0 else 0)),
                    ))
            trials.append(trial)
    return trials, segments


def summarize(trials, segments):
    nodes = segments.loc[segments.node > 0]
    output = dict(trials=len(trials), node_segments=len(nodes),
                  dedup_fixations=int(trials.fixation_count.sum()),
                  empty_trials=int((trials.fixation_count == 0).sum()),
                  failed_detection=int((~trials.detector_ok).sum()),
                  window_ms=int(trials.window_ms.sum()),
                  node_ms=int(trials.node_ms.sum()), blank_ms=int(trials.blank_ms.sum()),
                  center_ms=int(trials.center_ms.sum()), saccade_ms=int(trials.saccade_ms.sum()))
    for column in ("offset_deg", "duration_ms", "spread_rms_deg", "inside_roi_fraction"):
        output[column] = nodes[column].quantile([.05, .25, .5, .75, .95, .99]).to_dict()
    for threshold in (20, 40, 60):
        short = nodes.duration_ms < threshold
        output[f"node_segments_lt_{threshold}ms"] = int(short.sum())
        output[f"node_time_lt_{threshold}ms_fraction"] = float(nodes.loc[short, "duration_ms"].sum() / nodes.duration_ms.sum())
        output[f"interior_node_segments_lt_{threshold}ms"] = int((short & ~nodes.edge).sum())
    output["node_offset_gt_2deg"] = int((nodes.offset_deg > 2).sum())
    output["node_offset_gt_2_2deg"] = int((nodes.offset_deg > 2.2).sum())
    output["node_roi_inside_time_fraction"] = float(np.average(nodes.inside_roi_fraction, weights=nodes.duration_ms))
    output["node_segments_less_80pct_inside"] = int((nodes.inside_roi_fraction < .8).sum())
    output["node_segments_spread_gt_1deg"] = int((nodes.spread_rms_deg > 1).sum())
    output["multi_roi_node_segments"] = int((nodes.stable_task_rois >= 2).sum())
    output["multi_roi_blank_segments"] = int(((segments.node == -1) & (segments.stable_task_rois >= 2)).sum())
    output["blank_segments"] = int((segments.node == -1).sum())
    output["mean_dx"] = float(nodes.dx.mean())
    output["mean_dy"] = float(nodes.dy.mean())
    return output


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    frames = [joblib.load(path) for path in sorted((ROOT / "data/processed/Yaya_mask_mvb").glob("*_dedup.joblib"))]
    frame = pd.concat(frames, ignore_index=True)
    valid = frame.loc[frame.choice_valid]
    tasks = [(str(session), group.to_dict("records")) for session, group in valid.groupby("session_id")]
    trial_rows, segment_rows = [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for number, (trials, segments) in enumerate(pool.map(check_session, tasks), 1):
            trial_rows.extend(trials)
            segment_rows.extend(segments)
            print(f"{number}/{len(tasks)} sessions; {len(trial_rows)} valid trials; {time.perf_counter()-start:.1f}s", flush=True)
    trials = pd.DataFrame(trial_rows)
    segments = pd.DataFrame(segment_rows)
    trials.to_csv(OUT / "trial_quality.csv", index=False)
    segments.to_csv(OUT / "segment_quality.csv", index=False)
    summary = {"all": summarize(trials, segments)}
    for rate, group in trials.groupby("sample_rate"):
        summary[str(int(rate)) + "Hz"] = summarize(group, segments.loc[segments.sample_rate == rate])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    session_rows = []
    for session, group in trials.groupby("session_id"):
        sg = segments.loc[segments.session_id == session]
        result = summarize(group, sg)
        result.pop("offset_deg")
        result.pop("duration_ms")
        result.pop("spread_rms_deg")
        result.pop("inside_roi_fraction")
        result.update(session_id=session, sample_rate=float(group.sample_rate.iloc[0]),
                      offset_median=float(sg.loc[sg.node > 0, "offset_deg"].median()))
        session_rows.append(result)
    pd.DataFrame(session_rows).to_csv(OUT / "session_quality.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)
