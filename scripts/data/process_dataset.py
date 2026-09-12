#!/usr/bin/env python
"""Build original and consecutive-fixation-deduplicated processed datasets."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.task import make_geometry  # noqa: E402


CONTRAST_DATASETS = {"Xixi_mask_bhv": "Xixi_bhv_mat", "Yaya_mask_bhv": "Yaya_bhv_mat"}
DATASETS = ("Xixi5", "Xixi15", "Yaya20", "Yaya_mask_3", "Xixi_mask_8", *CONTRAST_DATASETS)


def _matlab_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def _read_matlab_tables(paths: list[Path]) -> list[dict[str, object]]:
    """Decode MATLAB table files in one MATLAB process."""
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        inputs = ",".join(f"'{_matlab_path(path)}'" for path in paths)
        outputs = ",".join(
            f"'{_matlab_path(directory / f'extracted_{index}.mat')}'"
            for index in range(len(paths))
        )
        code = f"""
inputs = {{{inputs}}};
outputs = {{{outputs}}};
for i = 1:numel(inputs)
    source = load(inputs{{i}}, 'BHV_comp', 'lookLoca');
    trials = source.BHV_comp;
    trial_num = trials.trial_num;
    condition = trials.condition;
    trial_error = trials.trial_error;
    sample = trials.sample;
    outcome = trials.outcome;
    best_path = trials.best_path;
    lookLoca = source.lookLoca;
    if ismember('day', trials.Properties.VariableNames)
        day = trials.day;
    else
        day = nan(height(trials), 1);
    end
    save(outputs{{i}}, 'day', 'trial_num', 'condition', 'trial_error', ...
        'sample', 'outcome', 'best_path', 'lookLoca', '-v7');
end
"""
        script = directory / "extract_tables.m"
        script.write_text(code, encoding="utf-8")
        command = f"run('{_matlab_path(script)}')"
        completed = subprocess.run(
            ["matlab", "-batch", command],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "MATLAB table extraction failed:\n"
                + completed.stdout
                + completed.stderr
            )
        return [
            loadmat(directory / f"extracted_{index}.mat")
            for index in range(len(paths))
        ]


def _records(values: object, count: int) -> list[np.ndarray]:
    """Unpack MATLAB cells without squeezing away the trial dimension."""
    array = np.asarray(values)
    if array.dtype == object:
        records = array.reshape(-1)
    else:
        records = array.reshape(count, -1)
    if len(records) != count:
        raise ValueError(f"expected {count} trial records, found {len(records)}")
    return [np.asarray(value).reshape(-1) for value in records]


def _integers(values: object, field: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(array)) or not np.all(array == np.floor(array)):
        raise ValueError(f"{field} must contain finite integers")
    return array.astype(np.int64)


def _path_nodes(indicator: np.ndarray) -> tuple[int, ...]:
    return tuple(int(index) + 1 for index in np.flatnonzero(indicator == 1))


def _read_table_trials(paths: list[Path]) -> list[dict[str, object]]:
    trials: list[dict[str, object]] = []
    for source_path, source in zip(paths, _read_matlab_tables(paths), strict=True):
        trial_num = _integers(source["trial_num"], "trial_num")
        count = trial_num.size
        condition = _integers(source["condition"], "condition")
        trial_error = _integers(source["trial_error"], "trial_error")
        day = np.asarray(source["day"], dtype=np.float64).reshape(-1)
        samples = _records(source["sample"], count)
        outcomes = _records(source["outcome"], count)
        best_paths = _records(source["best_path"], count)
        locations = _records(source["lookLoca"], count)
        session_counts: dict[str, int] = {}

        filename_day = source_path.stem.rsplit("_", 1)[-1]
        for index in range(count):
            raw_locations = np.asarray(locations[index], dtype=np.float64)
            normalized_locations = raw_locations - 100.0
            fixation_mask = (
                np.isfinite(normalized_locations)
                & (normalized_locations >= 1.0)
                & (normalized_locations <= 14.0)
            )
            fixations = normalized_locations[fixation_mask]
            session = str(int(day[index])) if np.isfinite(day[index]) else filename_day
            session_counts[session] = session_counts.get(session, 0) + 1
            trials.append(
                {
                    "session_id": session,
                    "session_trial_index": session_counts[session],
                    "trial_num": int(trial_num[index]),
                    "condition": int(condition[index]),
                    "trial_error": int(trial_error[index]),
                    "node_values": samples[index],
                    "fixation_seq": fixations,
                    "chosen_path": _path_nodes(outcomes[index]),
                    "optimal_path": _path_nodes(best_paths[index]),
                    "mask_num": None,
                    "noise_line_width": np.nan,
                }
            )
    return trials


def _dereference(handle: h5py.File, value: object) -> h5py.Dataset | h5py.Group:
    current = value
    if isinstance(current, h5py.Reference):
        current = handle[current]
    while isinstance(current, h5py.Dataset) and current.dtype == object and current.size == 1:
        current = handle[current[()].reshape(-1)[0]]
    if not isinstance(current, (h5py.Dataset, h5py.Group)):
        raise TypeError("invalid MATLAB HDF5 reference")
    return current


def _hdf_array(handle: h5py.File, refs: h5py.Dataset, index: int) -> np.ndarray:
    value = _dereference(handle, refs[0, index])
    if not isinstance(value, h5py.Dataset):
        raise TypeError(f"expected numeric dataset, found group {value.name}")
    return np.asarray(value[()])


def _group_scalar(handle: h5py.File, group: h5py.Group, field: str) -> float:
    value = _dereference(handle, group[field])
    if not isinstance(value, h5py.Dataset):
        raise TypeError(f"expected scalar dataset for {field}")
    array = np.asarray(value[()]).reshape(-1)
    if array.size != 1:
        raise ValueError(f"{field} must be scalar")
    return float(array[0])


def _fixation_sequence(
    eye: np.ndarray,
    markers: np.ndarray,
    coordinates: np.ndarray,
    reveal_radius: float,
    reveal_hold_time: float,
    sample_rate: float = 100.0,
) -> tuple[int, ...]:
    if eye.size == 0 or markers.size == 0:
        return ()
    eye = np.asarray(eye, dtype=np.float64)
    markers = np.asarray(markers, dtype=np.float64)
    if eye.ndim != 2 or markers.ndim != 2:
        raise ValueError("Eye and event_marker_time must be two-dimensional")
    if eye.shape[0] == 2 and eye.shape[1] != 2:
        eye = eye.T
    if markers.shape[0] == 2 and markers.shape[1] != 2:
        markers = markers.T
    if eye.shape[1] != 2 or markers.shape[1] != 2:
        raise ValueError("Eye and event_marker_time must contain x/y and code/time columns")

    starts = markers[markers[:, 0] == 20, 1]
    if starts.size == 0:
        return ()
    start = float(starts[0])
    ends = markers[(markers[:, 0] == 22) & (markers[:, 1] > start), 1]
    if ends.size == 0:
        return ()
    end = float(ends[0])

    sample_times = np.arange(1, eye.shape[0] + 1, dtype=np.float64) * (1000.0 / sample_rate)
    active = (sample_times >= start) & (sample_times <= end)
    eye = eye[active]
    sample_times = sample_times[active]
    if eye.size == 0:
        return ()

    differences = eye[:, None, :] - coordinates[None, :, :]
    distance_sq = np.sum(differences * differences, axis=2)
    labels = np.argmin(distance_sq, axis=1) + 1
    minimum = np.min(distance_sq, axis=1)
    labels[(minimum > reveal_radius * reveal_radius) | ~np.isfinite(minimum)] = 0

    boundaries = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, labels.size]
    fixations = []
    for run in range(boundaries.size - 1):
        first = int(boundaries[run])
        last = int(boundaries[run + 1] - 1)
        node = int(labels[first])
        if node and sample_times[last] - sample_times[first] >= reveal_hold_time:
            fixations.append(node)
    return tuple(fixations)


def _mask_values(path: Path, count: int) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    with h5py.File(path, "r") as handle:
        mask = handle["mask_para"]
        if mask["mask_num"].shape[1] != count:
            raise ValueError(f"mask trial count does not match behavior data: {path}")
        numbers = np.asarray(
            [_hdf_array(handle, mask["mask_num"], index).reshape(-1)[0] for index in range(count)]
        )
        widths = np.asarray(
            [
                _hdf_array(handle, mask["noise_line_width"], index).reshape(-1)[0]
                for index in range(count)
            ]
        )
    return numbers, widths


def _read_bhv_trials(paths: list[Path], *, contrast_conditions: bool = False) -> list[dict[str, object]]:
    trials: list[dict[str, object]] = []
    # Preserve the extraction rule used by the validated datasets. These are
    # analysis thresholds, not the per-trial stimulus reveal settings.
    coordinates = make_geometry(5.0).coordinates[1:]
    reveal_radius, reveal_hold_time = 2.5, 40.0
    for source_path in paths:
        day = source_path.name[:6]
        with h5py.File(source_path, "r") as handle:
            behavior = handle["BHV"]
            count = behavior["sample"].shape[1]
            sample_rate = _group_scalar(handle, handle["MLConfig"], "AISampleRate") if contrast_conditions else 100.0
            if not np.isfinite(sample_rate) or sample_rate <= 0:
                raise ValueError(f"invalid eye sample rate in {source_path}")
            separate_mask = _mask_values(
                source_path.with_name(source_path.stem + "_mask_params.mat"), count
            )
            for index in range(count):
                changes = _dereference(handle, behavior["VariableChanges"][0, index])
                mask_num = _group_scalar(handle, changes, "mask_line_num")
                line_width = _group_scalar(handle, changes, "noise_line_width")
                if separate_mask is not None:
                    if not np.isclose(mask_num, separate_mask[0][index]):
                        raise ValueError(f"mask_num mismatch in {source_path}, trial {index + 1}")
                    if not np.isclose(line_width, separate_mask[1][index]):
                        raise ValueError(f"noise_line_width mismatch in {source_path}, trial {index + 1}")
                eye = _hdf_array(handle, behavior["Eye"], index)
                markers = _hdf_array(handle, behavior["event_marker_time"], index)
                trials.append(
                    {
                        "session_id": day,
                        "session_trial_index": index + 1,
                        "trial_num": _hdf_array(handle, behavior["trial_num"], index).item(),
                        "condition": _hdf_array(handle, behavior["condition"], index).item(),
                        "trial_error": _hdf_array(handle, behavior["trial_error"], index).item(),
                        "node_values": _hdf_array(handle, behavior["sample"], index).reshape(-1),
                        "fixation_seq": _fixation_sequence(
                            eye,
                            markers,
                            coordinates,
                            reveal_radius,
                            reveal_hold_time,
                            sample_rate,
                        ),
                        "chosen_path": _path_nodes(
                            _hdf_array(handle, behavior["outcome"], index).reshape(-1)
                        ),
                        "optimal_path": _path_nodes(
                            _hdf_array(handle, behavior["best_path"], index).reshape(-1)
                        ),
                        "mask_num": mask_num,
                        "noise_line_width": line_width,
                    }
                )
                if contrast_conditions:
                    contrast = float(_hdf_array(handle, behavior["unfix_shape_contrast_level"], index).item())
                    if not np.isfinite(contrast) or contrast < 0:
                        raise ValueError(f"invalid contrast in {source_path}, trial {index + 1}")
                    trials[-1].update(
                        contrast=contrast, eye_sample_rate=sample_rate,
                        reveal_radius=_group_scalar(handle, changes, "reveal_radius"),
                        reveal_hold_time=_group_scalar(handle, changes, "reveal_hold_time"),
                    )
        print(f"read {source_path.name}: trials={count}, eye_sample_rate={sample_rate:g} Hz", flush=True)
    return trials


def _source_files(raw_dir: Path, dataset: str) -> tuple[list[Path], str]:
    single = raw_dir / f"{dataset}.mat"
    multiple = raw_dir / dataset
    if single.exists() == multiple.exists():
        raise FileNotFoundError(
            f"expected exactly one of {single} or {multiple} to exist"
        )
    files = [single] if single.is_file() else sorted(
        path for path in multiple.glob("*.mat") if not path.name.endswith("_mask_params.mat")
    )
    if not files:
        raise FileNotFoundError(f"no behavior MAT files found in {multiple}")
    formats = set()
    for path in files:
        if h5py.is_hdf5(path):
            with h5py.File(path, "r") as handle:
                if "BHV" not in handle and "BHV_comp" not in handle:
                    raise ValueError(f"no BHV or BHV_comp found in {path}")
                formats.add("bhv" if "BHV" in handle else "table")
        else:
            # MATLAB decodes the proprietary table objects in older MAT files.
            formats.add("table")
    if len(formats) != 1:
        raise ValueError(f"mixed BHV and table formats in {multiple}")
    return files, formats.pop()


def process_dataset(dataset: str, raw_dir: Path) -> pd.DataFrame:
    """Read, merge, normalize, and validate one named raw dataset."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
    source_name = CONTRAST_DATASETS.get(dataset, dataset)
    sources, source_format = _source_files(raw_dir, source_name)
    if dataset in CONTRAST_DATASETS:
        for mask in sorted((raw_dir / source_name).glob("*_mask_params.mat")):
            if not mask.with_name(mask.name.removesuffix("_mask_params.mat") + ".mat").exists():
                print(f"skipping unpaired mask parameters (no behavior file): {mask.name}", flush=True)
        trials = _read_bhv_trials(sources, contrast_conditions=True)
    else:
        trials = _read_bhv_trials(sources) if source_format == "bhv" else _read_table_trials(sources)
    return trial_frame(dataset, trials)


def trial_frame(dataset: str, trials: list[dict[str, object]]) -> pd.DataFrame:
    """Normalize trial fields independently of how fixation sequences were obtained."""
    geometry = make_geometry(1.0)
    node_count = geometry.node_count
    legal_paths = {tuple(int(node) for node in path) for path in geometry.paths}

    rows = []
    for uid, trial in enumerate(trials, 1):
        context = f"{dataset} trial {uid}"
        values = tuple(map(int, _integers(trial["node_values"], f"{context} node_values")))
        fixations = tuple(map(int, _integers(trial["fixation_seq"], f"{context} fixation_seq")))
        trial_num, condition, trial_error = _integers(
            [trial["trial_num"], trial["condition"], trial["trial_error"]], context
        )
        chosen = tuple(trial["chosen_path"])
        optimal = tuple(trial["optimal_path"])
        if len(values) != node_count or any(value < 1 or value > 6 for value in values):
            raise ValueError(f"{dataset} trial {uid} has invalid node_values")
        if any(node < 1 or node > node_count for node in fixations):
            raise ValueError(f"{dataset} trial {uid} has invalid fixation_seq")
        if optimal not in legal_paths:
            raise ValueError(f"{dataset} trial {uid} has invalid optimal_path {optimal}")
        choice_valid = chosen in legal_paths
        mask_num = trial["mask_num"]
        line_width = trial["noise_line_width"]
        if mask_num is not None:
            mask_num = int(_integers([mask_num], f"{context} mask_num")[0])
            if mask_num < 0 or not np.isfinite(line_width) or line_width <= 0:
                raise ValueError(f"{context} has invalid mask parameters")
        rows.append(
            {
                "trial_uid": uid,
                "dataset": dataset,
                "session_id": str(trial["session_id"]),
                "session_trial_index": int(trial["session_trial_index"]),
                "trial_num": int(trial_num),
                "condition": int(condition),
                "trial_error": int(trial_error),
                "node_values": values,
                "fixation_seq": fixations,
                "chosen_path": chosen,
                "optimal_path": optimal,
                "chosen_path_value": int(sum(values[node - 1] for node in chosen))
                if len(chosen) == 3
                else np.nan,
                "optimal_path_value": int(sum(values[node - 1] for node in optimal)),
                "is_optimal": bool(choice_valid and chosen == optimal),
                "choice_valid": choice_valid,
                "has_mask_params": trial["mask_num"] is not None,
                "mask_num": mask_num,
                "noise_line_width": line_width,
            }
        )
        if dataset in CONTRAST_DATASETS:
            rows[-1].update({key: trial[key] for key in (
                "contrast", "eye_sample_rate", "reveal_radius", "reveal_hold_time"
            )})

    frame = pd.DataFrame(rows)
    frame["mask_num"] = pd.array(frame["mask_num"], dtype="Int64")
    frame["noise_line_width"] = pd.array(frame["noise_line_width"], dtype="Float64")
    return frame


def deduplicate_fixations(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse only adjacent repeats while preserving every other field."""
    deduplicated = frame.copy()
    deduplicated["fixation_seq"] = deduplicated["fixation_seq"].map(
        lambda sequence: tuple(
            node for index, node in enumerate(sequence)
            if index == 0 or node != sequence[index - 1]
        )
    )
    return deduplicated


def _save(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        joblib.dump(frame, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=(*DATASETS, "all"))
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    args = parser.parse_args(argv)
    datasets = list(DATASETS) if "all" in args.datasets else list(dict.fromkeys(args.datasets))

    for dataset in datasets:
        print(f"processing {dataset}", flush=True)
        frame = process_dataset(dataset, args.raw_dir)
        groups = (
            ((args.output_dir / dataset / f"{dataset}-c{contrast:g}.joblib", group)
             for contrast, group in frame.groupby("contrast", sort=True))
            if dataset in CONTRAST_DATASETS else [(
                args.output_dir / dataset / f"{dataset}.joblib" if dataset == "Xixi_mask_8"
                else args.output_dir / f"{dataset}.joblib", frame)]
        )
        for output, group in groups:
            deduplicated = deduplicate_fixations(group)
            deduplicated_output = output.with_name(output.stem + "_dedup.joblib")
            _save(group, output)
            _save(deduplicated, deduplicated_output)
            fixation_count = sum(len(sequence) for sequence in group.fixation_seq)
            deduplicated_count = sum(len(sequence) for sequence in deduplicated.fixation_seq)
            print(
                f"saved {output}: trials={len(group)}, choice_valid={int(group.choice_valid.sum())}, "
                f"fixations={fixation_count}",
                flush=True,
            )
            print(
                f"saved {deduplicated_output}: trials={len(deduplicated)}, "
                f"choice_valid={int(deduplicated.choice_valid.sum())}, "
                f"fixations={deduplicated_count}, removed={fixation_count - deduplicated_count}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
