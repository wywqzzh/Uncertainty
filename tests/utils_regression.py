from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np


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


def assert_exact_equal(expected: Any, actual: Any, path: str = "root") -> None:
    """Assert exact recursive equality for regression payloads."""
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray):
            raise AssertionError(f"{path}: expected ndarray, got {type(actual).__name__}.")
        if expected.dtype != actual.dtype:
            raise AssertionError(f"{path}: dtype mismatch {expected.dtype!r} != {actual.dtype!r}.")
        if expected.shape != actual.shape:
            raise AssertionError(f"{path}: shape mismatch {expected.shape!r} != {actual.shape!r}.")
        if not np.array_equal(expected, actual):
            mismatch = np.argwhere(expected != actual)
            detail = ""
            if mismatch.size:
                first = tuple(int(x) for x in mismatch[0])
                detail = f" first mismatch at {first}: {expected[first]!r} != {actual[first]!r}"
            raise AssertionError(f"{path}: ndarray values differ.{detail}")
        return

    if isinstance(expected, np.generic):
        if not isinstance(actual, np.generic):
            raise AssertionError(f"{path}: expected numpy scalar, got {type(actual).__name__}.")
        if expected.dtype != actual.dtype:
            raise AssertionError(f"{path}: scalar dtype mismatch {expected.dtype!r} != {actual.dtype!r}.")
        if bool(expected != actual):
            raise AssertionError(f"{path}: scalar mismatch {expected!r} != {actual!r}.")
        return

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise AssertionError(f"{path}: expected dict, got {type(actual).__name__}.")
        expected_keys = [key for key in expected.keys() if key not in IGNORED_PAYLOAD_KEYS]
        actual_keys = [key for key in actual.keys() if key not in IGNORED_PAYLOAD_KEYS]
        if expected_keys != actual_keys:
            raise AssertionError(f"{path}: dict keys differ {expected_keys!r} != {actual_keys!r}.")
        for key in expected_keys:
            assert_exact_equal(expected[key], actual[key], f"{path}.{key}")
        return

    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise AssertionError(f"{path}: expected list, got {type(actual).__name__}.")
        if len(expected) != len(actual):
            raise AssertionError(f"{path}: list length mismatch {len(expected)} != {len(actual)}.")
        for idx, (left, right) in enumerate(zip(expected, actual, strict=True)):
            assert_exact_equal(left, right, f"{path}[{idx}]")
        return

    if isinstance(expected, tuple):
        if not isinstance(actual, tuple):
            raise AssertionError(f"{path}: expected tuple, got {type(actual).__name__}.")
        if len(expected) != len(actual):
            raise AssertionError(f"{path}: tuple length mismatch {len(expected)} != {len(actual)}.")
        for idx, (left, right) in enumerate(zip(expected, actual, strict=True)):
            assert_exact_equal(left, right, f"{path}[{idx}]")
        return

    if isinstance(expected, float):
        if not isinstance(actual, float):
            raise AssertionError(f"{path}: expected float, got {type(actual).__name__}.")
        if math.isnan(expected) or math.isnan(actual):
            if not (math.isnan(expected) and math.isnan(actual)):
                raise AssertionError(f"{path}: nan mismatch {expected!r} != {actual!r}.")
            return
        if expected != actual:
            raise AssertionError(f"{path}: float mismatch {expected!r} != {actual!r}.")
        return

    if type(expected) is not type(actual):
        raise AssertionError(
            f"{path}: type mismatch {type(expected).__name__} != {type(actual).__name__}."
        )
    if expected != actual:
        raise AssertionError(f"{path}: value mismatch {expected!r} != {actual!r}.")


def assert_joblib_payloads_equal(expected_path: Path, actual_path: Path) -> None:
    expected = joblib.load(expected_path)
    actual = joblib.load(actual_path)
    assert_exact_equal(expected, actual, str(expected_path))


def read_summary_projection(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in SUMMARY_PROJECTION_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise AssertionError(f"{path}: missing summary columns {missing!r}.")
        return [
            {column: row[column] for column in SUMMARY_PROJECTION_COLUMNS}
            for row in reader
        ]


def assert_summary_projection_equal(expected_path: Path, actual_path: Path) -> None:
    expected = read_summary_projection(expected_path)
    actual = read_summary_projection(actual_path)
    assert_exact_equal(expected, actual, str(expected_path))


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
