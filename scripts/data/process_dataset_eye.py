"""Build separate datasets with native/linear eye extraction, then compare sequences."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import process_dataset as existing
from uncertainty.eye_tracking import FixationConfig, FixationResult, extract_fixations


def extract_segments(eye: np.ndarray, events: np.ndarray, distance: float,
                     radius: float, rate: float, *, return_debug: bool = False) -> FixationResult:
    """Use the existing BHV layout/settings, retaining segment times and nodes."""
    a = 1 + np.sqrt(3) / 2
    positions = distance * np.array([
        [0, 0], [-1, 0], [1, 0], [-a, .5], [-a, -.5], [a, .5], [a, -.5],
        [-a, 1.5], [-a - 1, .5], [-a - 1, -.5], [-a, -1.5],
        [a, 1.5], [a + 1, .5], [a + 1, -.5], [a, -1.5],
    ])
    config = FixationConfig(resample_method="none" if rate == 1000 else "linear",
                            sample_rate_hz=rate, sample_start_ms=1000 / rate,
                            roi_radius=radius)
    return extract_fixations(eye, events, positions, config=config, return_debug=return_debug)


def extract_sequence(eye: np.ndarray, events: np.ndarray, distance: float,
                     radius: float, rate: float) -> tuple[int, ...]:
    """Use the BHV display layout and discard only center/blank after extraction."""
    result = extract_segments(eye, events, distance, radius, rate)
    return tuple(int(node) for node in result.nodes if node not in (0, -1))


def process_dataset(dataset: str, raw_dir: Path) -> pd.DataFrame:
    source_name = existing.CONTRAST_DATASETS.get(dataset, dataset)
    sources, source_format = existing._source_files(raw_dir, source_name)
    if source_format == "table":
        # lookLoca is authoritative, including trials with an empty sequence.
        return existing.trial_frame(dataset, existing._read_table_trials(sources))
    trials = []
    for path in sources:
        with h5py.File(path, "r") as handle:
            bhv = handle["BHV"]
            count = bhv["sample"].shape[1]
            rate = existing._group_scalar(handle, handle["MLConfig"], "AISampleRate") \
                if "MLConfig/AISampleRate" in handle else 100.0
            sequence_field = next((key for key in ("fixation_seq", "lookLoca") if key in bhv), None)
            masks = existing._mask_values(path.with_name(path.stem + "_mask_params.mat"), count)
            for index in range(count):
                changes = existing._dereference(handle, bhv["VariableChanges"][0, index])
                mask_num = existing._group_scalar(handle, changes, "mask_line_num")
                width = existing._group_scalar(handle, changes, "noise_line_width")
                if masks is not None and (not np.isclose(mask_num, masks[0][index])
                                          or not np.isclose(width, masks[1][index])):
                    raise ValueError(f"Mask metadata mismatch: {path.name} trial {index + 1}")
                if sequence_field is not None:
                    sequence = existing._hdf_array(handle, bhv[sequence_field], index).reshape(-1)
                    if sequence_field == "lookLoca":
                        sequence = sequence - 100
                        sequence = sequence[np.isfinite(sequence) & (sequence >= 1) & (sequence <= 14)]
                    else:
                        sequence = sequence[(sequence != 0) & (sequence != -1)]
                else:
                    eye = existing._hdf_array(handle, bhv["Eye"], index).T
                    events = existing._hdf_array(handle, bhv["event_marker_time"], index).T
                    sequence = extract_sequence(
                        eye, events, existing._group_scalar(handle, changes, "target_dist"),
                        existing._group_scalar(handle, changes, "hold_radius"), rate)
                trial = dict(
                    session_id=path.name[:6], session_trial_index=index + 1,
                    trial_num=existing._hdf_array(handle, bhv["trial_num"], index).item(),
                    condition=existing._hdf_array(handle, bhv["condition"], index).item(),
                    trial_error=existing._hdf_array(handle, bhv["trial_error"], index).item(),
                    node_values=existing._hdf_array(handle, bhv["sample"], index).reshape(-1),
                    fixation_seq=sequence,
                    chosen_path=existing._path_nodes(existing._hdf_array(handle, bhv["outcome"], index).reshape(-1)),
                    optimal_path=existing._path_nodes(existing._hdf_array(handle, bhv["best_path"], index).reshape(-1)),
                    mask_num=mask_num, noise_line_width=width,
                )
                if dataset in existing.CONTRAST_DATASETS:
                    trial.update(
                        contrast=float(existing._hdf_array(handle, bhv["unfix_shape_contrast_level"], index).item()),
                        eye_sample_rate=rate,
                        reveal_radius=existing._group_scalar(handle, changes, "reveal_radius"),
                        reveal_hold_time=existing._group_scalar(handle, changes, "reveal_hold_time"),
                    )
                    if not np.isfinite(trial["contrast"]) or trial["contrast"] < 0:
                        raise ValueError(f"Invalid contrast: {path.name} trial {index + 1}")
                trials.append(trial)
        print(f"read {path.name}: {count} trials; {sequence_field or ('native' if rate == 1000 else 'linear')}; "
              f"{rate:g} Hz", flush=True)
    frame = existing.trial_frame(dataset, trials)
    frame.attrs["fixation_extraction"] = dict(
        method="native_1000_linear_other", start_event=20, end_event=22,
        window="first start event to first subsequent end event",
        remove_nodes=(0, -1), sample_clock="first sample at 1000 / rate ms",
        layout="BHV vertical/horizontal terminal branches",
    )
    return frame


def compare_sequences(old: pd.DataFrame, new: pd.DataFrame) -> dict[str, float]:
    """Align trial IDs, verify non-sequence fields, and measure Levenshtein distance."""
    old = old.set_index("trial_uid").sort_index()
    new = new.set_index("trial_uid").sort_index()
    assert_frame_equal(old.drop(columns="fixation_seq"), new.drop(columns="fixation_seq"))
    edits = []
    for a, b in zip(old.fixation_seq, new.fixation_seq, strict=True):
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            current = [i]
            for j, y in enumerate(b, 1):
                current.append(min(current[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
            row = current
        edits.append(row[-1])
    edits = np.asarray(edits)
    old_lengths = old.fixation_seq.map(len).to_numpy()
    new_lengths = new.fixation_seq.map(len).to_numpy()
    valid = new.choice_valid.to_numpy(dtype=bool)
    metrics = dict(trials=len(new), identical_pct=100 * float(np.mean(edits == 0)),
                   old_fixations=int(old_lengths.sum()), new_fixations=int(new_lengths.sum()),
                   mean_edits=float(edits.mean()),
                   normalized_edits=float(np.mean(edits / np.maximum(1, np.maximum(old_lengths, new_lengths)))),
                   valid_identical_pct=100 * float(np.mean(edits[valid] == 0)) if valid.any() else float("nan"),
                   old_empty=int(np.sum(old_lengths == 0)), new_empty=int(np.sum(new_lengths == 0)))
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=(*existing.DATASETS, "all"))
    parser.add_argument("--raw-dir", type=Path, default=existing.PROJECT_ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=existing.PROJECT_ROOT / "data/processed_eye")
    parser.add_argument("--compare-dir", type=Path, default=existing.PROJECT_ROOT / "data/processed")
    args = parser.parse_args(argv)
    if args.output_dir.resolve() == args.compare_dir.resolve():
        parser.error("Output must differ from the previous processed directory")
    datasets = list(existing.DATASETS) if "all" in args.datasets else list(dict.fromkeys(args.datasets))
    for dataset in datasets:
        frame = process_dataset(dataset, args.raw_dir)
        groups = ((Path(dataset) / f"{dataset}-c{contrast:g}.joblib", group)
                  for contrast, group in frame.groupby("contrast", sort=True)) \
            if dataset in existing.CONTRAST_DATASETS else [(
                Path(dataset) / f"{dataset}.joblib" if dataset == "Xixi_mask_8"
                else Path(f"{dataset}.joblib"), frame)]
        for relative, group in groups:
            for dedup in (False, True):
                target = relative.with_name(relative.stem + "_dedup.joblib") if dedup else relative
                data = existing.deduplicate_fixations(group) if dedup else group
                baseline = args.compare_dir / target
                if baseline.exists():
                    metrics = compare_sequences(joblib.load(baseline), data)
                    print(f"COMPARE {target}: {metrics}", flush=True)
                else:
                    print(f"No baseline: {baseline}", flush=True)
                existing._save(data, args.output_dir / target)
                print(f"saved {args.output_dir / target}: {len(data)} trials", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
