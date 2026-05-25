from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SUMMARY_PROJECTION_COLUMNS = (
    "dataset",
    "update_mode",
    "normalization",
    "sigma_prior_mode",
    "sigma_prior_value",
    "status",
    "returncode",
)
IGNORED_PAYLOAD_KEYS = frozenset({"elapsed_seconds"})


def _fail(message: str) -> None:
    raise AssertionError(message)


def assert_exact_equal(expected: Any, actual: Any, path: str = "root") -> None:
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray):
            _fail(f"{path}: expected ndarray, got {type(actual).__name__}.")
        if expected.dtype != actual.dtype:
            _fail(f"{path}: dtype mismatch {expected.dtype!r} != {actual.dtype!r}.")
        if expected.shape != actual.shape:
            _fail(f"{path}: shape mismatch {expected.shape!r} != {actual.shape!r}.")
        if not np.array_equal(expected, actual):
            mismatch = np.argwhere(expected != actual)
            detail = ""
            if mismatch.size:
                first = tuple(int(x) for x in mismatch[0])
                detail = f" first mismatch at {first}: {expected[first]!r} != {actual[first]!r}"
            _fail(f"{path}: ndarray values differ.{detail}")
        return

    if isinstance(expected, np.generic):
        if not isinstance(actual, np.generic):
            _fail(f"{path}: expected numpy scalar, got {type(actual).__name__}.")
        if expected.dtype != actual.dtype:
            _fail(f"{path}: scalar dtype mismatch {expected.dtype!r} != {actual.dtype!r}.")
        if bool(expected != actual):
            _fail(f"{path}: scalar mismatch {expected!r} != {actual!r}.")
        return

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            _fail(f"{path}: expected dict, got {type(actual).__name__}.")
        expected_keys = [key for key in expected.keys() if key not in IGNORED_PAYLOAD_KEYS]
        actual_keys = [key for key in actual.keys() if key not in IGNORED_PAYLOAD_KEYS]
        if expected_keys != actual_keys:
            _fail(f"{path}: dict keys differ {expected_keys!r} != {actual_keys!r}.")
        for key in expected_keys:
            assert_exact_equal(expected[key], actual[key], f"{path}.{key}")
        return

    if isinstance(expected, list):
        if not isinstance(actual, list):
            _fail(f"{path}: expected list, got {type(actual).__name__}.")
        if len(expected) != len(actual):
            _fail(f"{path}: list length mismatch {len(expected)} != {len(actual)}.")
        for idx, (left, right) in enumerate(zip(expected, actual, strict=True)):
            assert_exact_equal(left, right, f"{path}[{idx}]")
        return

    if isinstance(expected, tuple):
        if not isinstance(actual, tuple):
            _fail(f"{path}: expected tuple, got {type(actual).__name__}.")
        if len(expected) != len(actual):
            _fail(f"{path}: tuple length mismatch {len(expected)} != {len(actual)}.")
        for idx, (left, right) in enumerate(zip(expected, actual, strict=True)):
            assert_exact_equal(left, right, f"{path}[{idx}]")
        return

    if isinstance(expected, float):
        if not isinstance(actual, float):
            _fail(f"{path}: expected float, got {type(actual).__name__}.")
        if math.isnan(expected) or math.isnan(actual):
            if not (math.isnan(expected) and math.isnan(actual)):
                _fail(f"{path}: nan mismatch {expected!r} != {actual!r}.")
            return
        if expected != actual:
            _fail(f"{path}: float mismatch {expected!r} != {actual!r}.")
        return

    if type(expected) is not type(actual):
        _fail(f"{path}: type mismatch {type(expected).__name__} != {type(actual).__name__}.")
    if expected != actual:
        _fail(f"{path}: value mismatch {expected!r} != {actual!r}.")


def deterministic_relative_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".log":
            continue
        if path.name == "model_grid_summary.csv" or path.suffix == ".joblib":
            paths.append(path.relative_to(root))
    return sorted(paths)


def read_summary_projection(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in SUMMARY_PROJECTION_COLUMNS if column not in reader.fieldnames]
        if missing:
            _fail(f"{path}: missing summary columns {missing!r}.")
        return [
            {column: row[column] for column in SUMMARY_PROJECTION_COLUMNS}
            for row in reader
        ]


def compare_reference(reference_dir: Path, candidate_dir: Path) -> None:
    reference_paths = deterministic_relative_paths(reference_dir)
    candidate_paths = deterministic_relative_paths(candidate_dir)
    if reference_paths != candidate_paths:
        _fail(
            "deterministic output path mismatch:\n"
            f"reference={reference_paths!r}\n"
            f"candidate={candidate_paths!r}"
        )

    for relative_path in reference_paths:
        expected_path = reference_dir / relative_path
        actual_path = candidate_dir / relative_path
        if relative_path.name == "model_grid_summary.csv":
            assert_exact_equal(
                read_summary_projection(expected_path),
                read_summary_projection(actual_path),
                str(relative_path),
            )
            continue
        if relative_path.suffix == ".joblib":
            assert_exact_equal(
                joblib.load(expected_path),
                joblib.load(actual_path),
                str(relative_path),
            )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exact-compare deterministic fit_model_grid reference outputs."
    )
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    compare_reference(args.reference_dir, args.candidate_dir)
    print("fit_model_grid reference comparison passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
