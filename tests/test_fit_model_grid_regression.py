from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_ROOT = PROJECT_ROOT / "tests"
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from utils_regression import (
    assert_joblib_payloads_equal,
    assert_summary_projection_equal,
    deterministic_relative_paths,
)

SCRIPT_PATH = PROJECT_ROOT / "scripts" / "descriptive" / "fit_model_grid.py"
FIT_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "descriptive" / "fit_subject_stages.py"
REGRESSION_ROOT = PROJECT_ROOT / "tests" / "regression_data" / "fit_model_grid_slice"
DATA_DIR = REGRESSION_ROOT / "data"


THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def _run_slice(output_dir: Path, summary_path: Path, extra_args: list[str]) -> None:
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--datasets",
        "Yaya_mask",
        "--data-dir",
        str(DATA_DIR),
        "--fit-script",
        str(FIT_SCRIPT_PATH),
        "--output-dir",
        str(output_dir),
        "--summary-path",
        str(summary_path),
        "--optimizer",
        "de_lbfgsb",
        "--backend",
        "numba",
        "--n-restarts",
        "1",
        "--seed",
        "0",
        "--trial-filter",
        "all",
        "--biases",
        "side,switch,class",
        "--sigma-prior",
        "10",
        "--max-workers",
        "1",
        *extra_args,
    ]
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


def _assert_output_tree_matches(reference_dir: Path, candidate_dir: Path) -> None:
    reference_paths = deterministic_relative_paths(reference_dir)
    candidate_paths = deterministic_relative_paths(candidate_dir)
    if reference_paths != candidate_paths:
        raise AssertionError(
            "deterministic output paths differ:\n"
            f"reference={reference_paths!r}\n"
            f"candidate={candidate_paths!r}"
        )
    for relative_path in reference_paths:
        expected_path = reference_dir / relative_path
        actual_path = candidate_dir / relative_path
        if relative_path.name == "model_grid_summary.csv":
            assert_summary_projection_equal(expected_path, actual_path)
        elif relative_path.suffix == ".joblib":
            assert_joblib_payloads_equal(expected_path, actual_path)


class FitModelGridRegressionTests(unittest.TestCase):
    def test_slice_a_update_modes_raw_sigma_prior_branches_exact_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            candidate_dir = Path(tmpdir) / "slice_a_outputs"
            _run_slice(
                output_dir=candidate_dir,
                summary_path=candidate_dir / "model_grid_summary.csv",
                extra_args=[
                    "--update-modes",
                    "single,init_sigma,separate",
                    "--normalizations",
                    "raw",
                    "--sigma-prior-mode",
                    "both",
                ],
            )
            _assert_output_tree_matches(REGRESSION_ROOT / "slice_a_outputs", candidate_dir)

    def test_slice_b_normalization_branches_exact_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            candidate_dir = Path(tmpdir) / "slice_b_outputs"
            _run_slice(
                output_dir=candidate_dir,
                summary_path=candidate_dir / "model_grid_summary.csv",
                extra_args=[
                    "--update-modes",
                    "single",
                    "--normalizations",
                    "global_scaling,stepwise_zscore",
                    "--sigma-prior-mode",
                    "learn",
                ],
            )
            _assert_output_tree_matches(REGRESSION_ROOT / "slice_b_outputs", candidate_dir)


if __name__ == "__main__":
    unittest.main()
