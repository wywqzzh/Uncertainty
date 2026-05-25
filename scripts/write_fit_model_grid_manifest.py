from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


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
THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def package_version(module_name: str) -> str | None:
    try:
        module = __import__(module_name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "unknown"))


def git_sha() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except Exception:
        return None
    return completed.stdout.strip()


def summary_projection_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [
            {column: row[column] for column in SUMMARY_PROJECTION_COLUMNS}
            for row in reader
        ]
    return json.dumps(rows, sort_keys=True, separators=(",", ":"))


def deterministic_outputs(root: Path) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix == ".log":
            continue
        relative = str(path.relative_to(root))
        if path.suffix == ".joblib":
            outputs.append(
                {
                    "path": relative,
                    "mode": "sha256",
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        elif path.name == "model_grid_summary.csv":
            projection = summary_projection_text(path)
            outputs.append(
                {
                    "path": relative,
                    "mode": "summary_projection_sha256",
                    "size_bytes": path.stat().st_size,
                    "summary_projection_sha256": sha256_text(projection),
                }
            )
    return outputs


def input_hashes(data_paths: list[Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in data_paths
    ]


def build_manifest(reference_dir: Path, command: str, data_paths: list[Path]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "reference_dir": str(reference_dir),
        "command": command,
        "git_sha": git_sha(),
        "platform": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "packages": {
            "numpy": package_version("numpy"),
            "scipy": package_version("scipy"),
            "joblib": package_version("joblib"),
            "numba": package_version("numba"),
            "pandas": package_version("pandas"),
        },
        "thread_env": {key: os.environ.get(key) for key in THREAD_ENV_KEYS},
        "inputs": input_hashes(data_paths),
        "deterministic_outputs": deterministic_outputs(reference_dir),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write a fit_model_grid reference manifest.")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--command", type=str, required=True)
    parser.add_argument("--data-path", type=Path, action="append", required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    manifest = build_manifest(
        reference_dir=args.reference_dir,
        command=args.command,
        data_paths=[path.resolve() for path in args.data_path],
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
