#!/usr/bin/env python
"""Fit descriptive exploration models back to simulated datasets."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.model.descriptive.fitting import OPTIMIZER_CHOICES  # noqa: E402
from uncertainty.model.descriptive.params import (  # noqa: E402
    DEFAULT_EXPLORE_BOUND_PRESET,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    VALID_EXPLORE_BOUND_PRESETS,
    normalize_model_spec,
)
from uncertainty.outputs import fit_result_path, load_fit_result  # noqa: E402
from uncertainty.paths import SIMULATION_FIT_OUTPUT_DIR, SIMULATION_OUTPUT_DIR  # noqa: E402


DEFAULT_DATASETS = "Yaya_mask,eyeMovement_Yaya_20sessions,Xixi,Xixi_new"
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class RecoveryFitTask:
    dataset: str
    simulation_path: Path
    simulation_model_spec: dict[str, Any]
    fit_model_spec: dict[str, Any]
    fit_seed: int
    command: tuple[str, ...]
    expected_result_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    simulation_path: Path
    fit_seed: int
    status: str
    returncode: int
    elapsed_seconds: float


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    for suffix in ("__sim_clean.joblib", "_sim_clean.joblib", "_clean.joblib", ".joblib", "__sim_clean", "_sim_clean", "_clean"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _metadata_path_from_simulation_path(joblib_path: str | Path) -> Path:
    path = Path(joblib_path)
    name = path.name
    if not name.endswith("__sim_clean.joblib"):
        raise ValueError(f"Simulation joblib must end with '__sim_clean.joblib': {path}")
    return path.with_name(name[: -len("__sim_clean.joblib")] + "__sim_metadata.joblib")


def load_simulation_metadata(joblib_path: str | Path) -> dict[str, Any]:
    metadata_path = _metadata_path_from_simulation_path(joblib_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Could not find simulation metadata file: {metadata_path}")
    metadata = joblib.load(metadata_path)
    if not isinstance(metadata, dict):
        raise TypeError(f"Simulation metadata must be a dict, got {type(metadata).__name__}.")
    if "model_spec" not in metadata:
        raise ValueError(f"Simulation metadata is missing model_spec: {metadata_path}")
    metadata = dict(metadata)
    metadata["model_spec"] = normalize_model_spec(metadata["model_spec"])
    return metadata


def discover_simulation_joblib_paths(datasets: list[str], simulation_data_dir: str | Path) -> list[Path]:
    root = Path(simulation_data_dir)
    paths: list[Path] = []
    for dataset in datasets:
        paths.extend(sorted(root.glob(f"{dataset}__sim-*__sim_clean.joblib")))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    if not unique:
        raise FileNotFoundError(f"Could not find simulation joblib files under {root}.")
    return unique


def build_fit_model_spec(
    simulation_model_spec: dict[str, Any],
    *,
    biases: str | None = None,
    forgetting: bool | None = None,
    exploration_policy: str | None = None,
    lookahead_objective: str | None = None,
    fixed_beta_u: float | None = None,
    fixed_gamma_obs: float | None = None,
    sigma_max_cap: float | None = None,
) -> dict[str, Any]:
    source = normalize_model_spec(simulation_model_spec)
    policy = str(exploration_policy or source.get("exploration_policy", "direct"))
    spec: dict[str, Any] = {
        "enabled_biases": parse_biases(biases) if biases is not None else source["enabled_biases"],
        "forgetting": bool(source.get("forgetting", False) if forgetting is None else forgetting),
        "exploration_policy": policy,
        "fixed_beta_u": fixed_beta_u if fixed_beta_u is not None else source.get("fixed_beta_u"),
        "fixed_gamma_obs": fixed_gamma_obs if fixed_gamma_obs is not None else source.get("fixed_gamma_obs"),
        "sigma_max_cap": float(sigma_max_cap if sigma_max_cap is not None else source.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
    }
    if policy == "lookahead_focal":
        spec["lookahead_objective"] = str(lookahead_objective or source.get("lookahead_objective", "sigma_confidence"))
    return normalize_model_spec(spec)


def expected_output_path(
    simulation_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    fit_model_spec: dict[str, Any],
    fit_seed: int,
) -> Path:
    return fit_result_path(output_dir, simulation_path, optimizer, fit_model_spec, fit_seed)


def build_fit_command(
    *,
    fit_script: str | Path,
    simulation_path: str | Path,
    output_dir: str | Path,
    trial_filter: str,
    optimizer: str,
    backend: str,
    n_restarts: int,
    n_global_restarts: int,
    global_restart_workers: int,
    fit_seed: int,
    bound_preset: str,
    fit_model_spec: dict[str, Any],
    verbose: bool,
) -> tuple[str, ...]:
    spec = normalize_model_spec(fit_model_spec)
    command = [
        sys.executable,
        str(Path(fit_script)),
        "--joblib-path",
        str(Path(simulation_path)),
        "--output-dir",
        str(Path(output_dir)),
        "--trial-filter",
        str(trial_filter),
        "--optimizer",
        str(optimizer),
        "--backend",
        str(backend),
        "--n-restarts",
        str(int(n_restarts)),
        "--n-global-restarts",
        str(int(n_global_restarts)),
        "--global-restart-workers",
        str(int(global_restart_workers)),
        "--seed",
        str(int(fit_seed)),
        "--biases",
        ",".join(spec["enabled_biases"]) or "none",
        "--bound-preset",
        str(bound_preset),
        "--exploration-policy",
        str(spec.get("exploration_policy", "direct")),
    ]
    command.append("--forgetting" if spec.get("forgetting", False) else "--no-forgetting")
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        command.extend(["--lookahead-objective", str(spec.get("lookahead_objective", "sigma_confidence"))])
    if spec.get("fixed_beta_u") is not None:
        command.extend(["--fixed-beta-u", str(float(spec["fixed_beta_u"]))])
    if spec.get("fixed_gamma_obs") is not None:
        command.extend(["--fixed-gamma-obs", str(float(spec["fixed_gamma_obs"]))])
    if float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)) != DESCRIPTIVE_SIGMA_MAX_CAP:
        command.extend(["--sigma-max-cap", str(float(spec["sigma_max_cap"]))])
    if verbose:
        command.append("--verbose")
    return tuple(command)


def expand_tasks(
    *,
    datasets: list[str],
    simulation_data_dir: str | Path,
    output_dir: str | Path,
    fit_script: str | Path,
    trial_filter: str,
    optimizer: str,
    backend: str,
    n_restarts: int,
    n_global_restarts: int,
    global_restart_workers: int,
    fit_seed: int,
    bound_preset: str,
    fit_biases: str | None,
    fit_forgetting: bool | None,
    fit_policy: str | None,
    fit_lookahead_objective: str | None,
    fixed_beta_u: float | None,
    fixed_gamma_obs: float | None,
    sigma_max_cap: float | None,
    verbose: bool = False,
) -> list[RecoveryFitTask]:
    tasks: list[RecoveryFitTask] = []
    for simulation_path in discover_simulation_joblib_paths(datasets, simulation_data_dir):
        metadata = load_simulation_metadata(simulation_path)
        simulation_spec = metadata["model_spec"]
        fit_spec = build_fit_model_spec(
            simulation_spec,
            biases=fit_biases,
            forgetting=fit_forgetting,
            exploration_policy=fit_policy,
            lookahead_objective=fit_lookahead_objective,
            fixed_beta_u=fixed_beta_u,
            fixed_gamma_obs=fixed_gamma_obs,
            sigma_max_cap=sigma_max_cap,
        )
        output_path = expected_output_path(simulation_path, output_dir, optimizer, fit_spec, fit_seed)
        command = build_fit_command(
            fit_script=fit_script,
            simulation_path=simulation_path,
            output_dir=output_dir,
            trial_filter=trial_filter,
            optimizer=optimizer,
            backend=backend,
            n_restarts=n_restarts,
            n_global_restarts=n_global_restarts,
            global_restart_workers=global_restart_workers,
            fit_seed=fit_seed,
            bound_preset=bound_preset,
            fit_model_spec=fit_spec,
            verbose=verbose,
        )
        dataset = str(metadata.get("dataset", _normalize_dataset_name(simulation_path.name.split("__sim-", 1)[0])))
        tasks.append(
            RecoveryFitTask(
                dataset=dataset,
                simulation_path=simulation_path,
                simulation_model_spec=simulation_spec,
                fit_model_spec=fit_spec,
                fit_seed=int(fit_seed),
                command=command,
                expected_result_path=output_path,
            )
        )
    return tasks


def result_exists(task: RecoveryFitTask) -> bool:
    try:
        load_fit_result(task.expected_result_path, require_complete=False)
    except (FileNotFoundError, TypeError, ValueError, OSError):
        return False
    return True


def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def run_task(task: RecoveryFitTask, *, dry_run: bool = False, skip_existing: bool = False) -> TaskResult:
    start = time.perf_counter()
    if skip_existing and result_exists(task):
        return TaskResult(task.dataset, task.simulation_path, task.fit_seed, "skipped", 0, 0.0)
    if dry_run:
        print(" ".join(shlex.quote(part) for part in task.command))
        return TaskResult(task.dataset, task.simulation_path, task.fit_seed, "dry_run", 0, 0.0)
    completed = subprocess.run(task.command, env=_limited_env(), check=False)
    status = "ok" if completed.returncode == 0 else "failed"
    return TaskResult(
        task.dataset,
        task.simulation_path,
        task.fit_seed,
        status,
        int(completed.returncode),
        time.perf_counter() - start,
    )


def run_grid(
    tasks: list[RecoveryFitTask],
    *,
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
) -> list[TaskResult]:
    if not tasks:
        return []
    workers = default_max_workers(len(tasks)) if max_workers is None else int(max_workers)
    workers = max(1, min(workers, len(tasks)))
    if workers == 1 or dry_run:
        return [run_task(task, dry_run=dry_run, skip_existing=skip_existing) for task in tasks]
    results: list[TaskResult] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(run_task, task, dry_run=False, skip_existing=skip_existing): task
            for task in tasks
        }
        for future in as_completed(future_map):
            results.append(future.result())
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit the current descriptive exploration model to simulated datasets.")
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_OUTPUT_DIR)
    parser.add_argument("--fit-script", type=Path, default=PROJECT_ROOT / "scripts/descriptive/core/fit_one.py")
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_FIT_OUTPUT_DIR)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="de_lbfgsb")
    parser.add_argument("--backend", choices=("numba",), default="numba")
    parser.add_argument("--n-restarts", type=int, default=1)
    parser.add_argument("--n-global-restarts", type=int, default=1)
    parser.add_argument("--global-restart-workers", type=int, default=1)
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument("--bound-preset", choices=tuple(sorted(VALID_EXPLORE_BOUND_PRESETS)), default=DEFAULT_EXPLORE_BOUND_PRESET)
    parser.add_argument("--fit-biases", default=None)
    parser.add_argument("--fit-forgetting", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fit-policy", choices=("direct", "lookahead_focal"), default=None)
    parser.add_argument("--fit-lookahead-objective", choices=("expected_reward", "sigma_confidence"), default=None)
    parser.add_argument("--fixed-beta-u", type=float, default=None)
    parser.add_argument("--fixed-gamma-obs", type=float, default=None)
    parser.add_argument("--sigma-max-cap", type=float, default=None)
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        tasks = expand_tasks(
            datasets=parse_datasets(args.datasets),
            simulation_data_dir=args.simulation_data_dir,
            output_dir=args.output_dir,
            fit_script=args.fit_script,
            trial_filter=args.trial_filter,
            optimizer=args.optimizer,
            backend=args.backend,
            n_restarts=args.n_restarts,
            n_global_restarts=args.n_global_restarts,
            global_restart_workers=args.global_restart_workers,
            fit_seed=args.fit_seed,
            bound_preset=args.bound_preset,
            fit_biases=args.fit_biases,
            fit_forgetting=args.fit_forgetting,
            fit_policy=args.fit_policy,
            fit_lookahead_objective=args.fit_lookahead_objective,
            fixed_beta_u=args.fixed_beta_u,
            fixed_gamma_obs=args.fixed_gamma_obs,
            sigma_max_cap=args.sigma_max_cap,
            verbose=args.verbose,
        )
    except (ValueError, FileNotFoundError, TypeError) as exc:
        parser.error(str(exc))

    results = run_grid(
        tasks,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        skip_existing=args.skip_existing,
    )
    failures = [result for result in results if result.status == "failed"]
    for result in results:
        print(
            f"{result.dataset}\t{result.simulation_path.name}\tseed={result.fit_seed}\t"
            f"{result.status}\t{result.returncode}\t{result.elapsed_seconds:.2f}s"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
