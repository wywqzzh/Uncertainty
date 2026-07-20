#!/usr/bin/env python
"""Run independent exploration-only fits for identifiability analysis."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_subject_stages as staged_fit  # noqa: E402
from uncertainty.model.descriptive.fitting import get_default_explore_params  # noqa: E402
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402
from uncertainty.outputs import (  # noqa: E402
    atomic_dump_fit_result,
    dataset_token,
    fit_result_path,
    load_fit_result,
)
from uncertainty.paths import (  # noqa: E402
    PROCESSED_DATA_DIR,
    exploration_data_dir,
)


DEFAULT_DATASETS = (
    "Yaya_mask",
    "eyeMovement_Yaya_20sessions",
    "Xixi",
    "Xixi_new",
)


def experiment_model_spec(
    update_mode: str,
    initialization_mode: str = "center_observation",
    first_fixation_mode: str = "predict",
    forgetting: bool = False,
    fixed_beta_u: float | None = None,
    exploration_policy: str = "direct",
) -> dict:
    """Return the fixed model specification for one identifiability experiment."""
    return normalize_model_spec(
        {
            "update_mode": str(update_mode),
            "initialization_mode": str(initialization_mode),
            "first_fixation_mode": str(first_fixation_mode),
            "normalization": "raw",
            "enabled_biases": ("side", "switch", "class"),
            "sigma_prior_mode": "fixed",
            "sigma_prior_value": 5.0,
            "observation_mode": "expected",
            "forgetting": bool(forgetting),
            "fixed_beta_u": fixed_beta_u,
            "exploration_policy": str(exploration_policy),
        }
    )


DEFAULT_MODEL_SPEC = experiment_model_spec("separate")
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class FitTask:
    dataset: str
    joblib_path: Path
    fit_seed: int
    result_path: Path
    model_spec: dict


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(part.strip() for part in str(value).split(",") if part.strip())
    if not datasets:
        raise ValueError("At least one dataset is required.")
    return datasets


def generate_fit_seeds(seed_root: int, n_seeds: int) -> tuple[int, ...]:
    """Generate deterministic unique uint32 seeds from one experiment seed."""
    count = int(n_seeds)
    if count < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}.")
    children = np.random.SeedSequence(int(seed_root)).spawn(count)
    seeds = tuple(
        int(child.generate_state(1, dtype=np.uint32)[0])
        for child in children
    )
    if len(set(seeds)) != count:
        raise RuntimeError("Generated fit seeds must be unique.")
    return seeds


def resolve_joblib_path(dataset: str, data_dir: str | Path) -> Path:
    name = str(dataset).strip()
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    path = Path(data_dir) / f"{name}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find processed dataset: {path}")
    return path


def result_path_for_task(
    output_dir: str | Path,
    joblib_path: str | Path,
    fit_seed: int,
    model_spec: dict | None = None,
) -> Path:
    dataset_dir = Path(output_dir) / dataset_token(joblib_path)
    return fit_result_path(
        dataset_dir,
        joblib_path,
        "de_lbfgsb",
        DEFAULT_MODEL_SPEC if model_spec is None else normalize_model_spec(model_spec),
        fit_seed,
    )


def result_matches_task(task: FitTask) -> bool:
    try:
        result = load_fit_result(task.result_path, require_complete=False)
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return False
    exploration = result.get("exploration")
    if not isinstance(exploration, dict):
        return False
    belief = exploration.get("belief")
    if not isinstance(belief, dict):
        return False
    optimizer_runs = exploration.get("optimizer_runs")
    if not isinstance(optimizer_runs, list) or len(optimizer_runs) != 1:
        return False
    n_trials = int(result["dataset"].get("n_trials", -1))
    belief_trajs = belief.get("belief_trajs")
    trial_ids = belief.get("trial_ids")
    saved_prediction_count = result["dataset"].get("n_exploration_predictions")
    if saved_prediction_count is None and isinstance(belief_trajs, list):
        try:
            saved_prediction_count = sum(
                len(trajectory["fix_prob_seq"]) for trajectory in belief_trajs
            )
        except (KeyError, TypeError):
            saved_prediction_count = -1
    if saved_prediction_count is None:
        saved_prediction_count = -1
    return bool(
        result.get("status") == "exploration_complete"
        and result.get("choice") is None
        and result.get("stopping") is None
        and int(result["run"].get("seed", -1)) == task.fit_seed
        and int(result["run"].get("n_restarts", -1)) == 1
        and int(result["run"].get("n_global_restarts", -1)) == 1
        and int(result["run"].get("global_restart_workers", -1)) == 1
        and int(result["run"].get("n_jobs", -1)) == 1
        and int(saved_prediction_count) >= 0
        and normalize_model_spec(result["run"].get("model_spec")) == task.model_spec
        and Path(result["dataset"].get("source_path", "")).resolve()
        == task.joblib_path.resolve()
        and np.isfinite(float(exploration.get("ll", np.nan)))
        and n_trials > 0
        and isinstance(belief_trajs, list)
        and len(belief_trajs) == n_trials
        and isinstance(trial_ids, list)
        and len(trial_ids) == n_trials
        and "__" not in task.result_path.name
    )


def invalid_result_tasks(tasks: list[FitTask], workers: int) -> list[FitTask]:
    """Return invalid tasks after loading result files in parallel."""
    worker_count = min(int(workers), len(tasks))
    if worker_count < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    if worker_count == 1:
        matches = [result_matches_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=get_context("spawn"),
        ) as executor:
            matches = list(executor.map(result_matches_task, tasks, chunksize=1))
    return [task for task, matches_task in zip(tasks, matches, strict=True) if not matches_task]


def pending_result_tasks(
    tasks: list[FitTask],
    *,
    skip_existing: bool,
    workers: int,
) -> list[FitTask]:
    """Return missing or invalid tasks, validating existing files in parallel."""
    if not skip_existing:
        return list(tasks)
    existing = [task for task in tasks if task.result_path.exists()]
    invalid_existing = invalid_result_tasks(existing, workers) if existing else []
    invalid_paths = {task.result_path for task in invalid_existing}
    return [
        task
        for task in tasks
        if not task.result_path.exists() or task.result_path in invalid_paths
    ]


def build_tasks(
    datasets: tuple[str, ...],
    data_dir: str | Path,
    output_dir: str | Path,
    fit_seeds: tuple[int, ...],
    model_spec: dict,
) -> list[FitTask]:
    normalized_spec = normalize_model_spec(model_spec)
    tasks: list[FitTask] = []
    for dataset in datasets:
        joblib_path = resolve_joblib_path(dataset, data_dir)
        canonical_dataset = dataset_token(joblib_path)
        for fit_seed in fit_seeds:
            tasks.append(
                FitTask(
                    dataset=canonical_dataset,
                    joblib_path=joblib_path,
                    fit_seed=fit_seed,
                    result_path=result_path_for_task(
                        output_dir,
                        joblib_path,
                        fit_seed,
                        normalized_spec,
                    ),
                    model_spec=normalized_spec,
                )
            )
    return tasks


def run_one(task: FitTask) -> Path:
    """Fit and atomically save one exploration-only result."""
    exploration = staged_fit.fit_exploration_stage(
        joblib_path=task.joblib_path,
        init_explore_params=get_default_explore_params(task.model_spec),
        n_restarts=1,
        seed=task.fit_seed,
        trial_filter="all",
        l=1.0,
        verbose=False,
        optimizer="de_lbfgsb",
        backend="numba",
        n_jobs=1,
        model_spec=task.model_spec,
        n_global_restarts=1,
        global_restart_workers=1,
    )
    result = staged_fit.build_fit_result(
        exploration,
        optimizer="de_lbfgsb",
        backend="numba",
        n_jobs=1,
        n_restarts=1,
        n_global_restarts=1,
        global_restart_workers=1,
        seed=task.fit_seed,
        l=1.0,
    )
    return atomic_dump_fit_result(result, task.result_path)


def worker_command(script_path: Path, task: FitTask) -> tuple[str, ...]:
    command = [
        sys.executable,
        str(script_path),
        "--run-one",
        "--dataset",
        task.dataset,
        "--joblib-path",
        str(task.joblib_path),
        "--result-path",
        str(task.result_path),
        "--fit-seed",
        str(task.fit_seed),
        "--update-mode",
        str(task.model_spec["update_mode"]),
        "--initialization-mode",
        str(task.model_spec["initialization_mode"]),
        "--first-fixation-mode",
        str(task.model_spec["first_fixation_mode"]),
        "--forgetting" if task.model_spec.get("forgetting", False) else "--no-forgetting",
    ]
    if task.model_spec.get("fixed_beta_u") is not None:
        command.extend(["--fixed-beta-u", str(float(task.model_spec["fixed_beta_u"]))])
    command.extend(
        ["--exploration-policy", str(task.model_spec.get("exploration_policy", "direct"))]
    )
    return tuple(command)


def run_subprocess(command: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(THREAD_LIMIT_ENV)
    env["PYTHONPATH"] = str(SRC_ROOT)
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Independent expected-observation exploration fits across many seeds."
    )
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument(
        "--update-mode",
        choices=("single", "separate"),
        default="separate",
        help="Observation-noise parameter sharing mode for every fit.",
    )
    parser.add_argument(
        "--initialization-mode",
        choices=("center_observation", "prior_only"),
        default="center_observation",
    )
    parser.add_argument(
        "--first-fixation-mode",
        choices=("predict", "condition"),
        default="predict",
    )
    parser.add_argument(
        "--exploration-policy",
        choices=("direct", "lookahead_focal"),
        default="direct",
        help="Fixation policy used by exploration likelihood and replay.",
    )
    parser.add_argument(
        "--forgetting",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fit retention and forget unfixated beliefs after each real fixation.",
    )
    parser.add_argument(
        "--fixed-beta-u",
        type=float,
        default=None,
        help="Fix beta_u at this value; omit to fit beta_u.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=exploration_data_dir("01_predict_sep", "free"),
    )
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=min(200, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")

    parser.add_argument("--run-one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", help=argparse.SUPPRESS)
    parser.add_argument("--joblib-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--fit-seed", type=int, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.run_one:
        if args.dataset is None or args.joblib_path is None or args.result_path is None or args.fit_seed is None:
            parser.error("--run-one requires dataset, joblib-path, result-path, and fit-seed.")
        task = FitTask(
            dataset=str(args.dataset),
            joblib_path=Path(args.joblib_path),
            fit_seed=int(args.fit_seed),
            result_path=Path(args.result_path),
            model_spec=experiment_model_spec(
                args.update_mode,
                args.initialization_mode,
                args.first_fixation_mode,
                args.forgetting,
                args.fixed_beta_u,
                args.exploration_policy,
            ),
        )
        output = run_one(task)
        print(f"Saved {output}")
        return 0

    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1.")
    try:
        datasets = parse_datasets(args.datasets)
        fit_seeds = generate_fit_seeds(args.seed_root, args.n_seeds)
        model_spec = experiment_model_spec(
            args.update_mode,
            args.initialization_mode,
            args.first_fixation_mode,
            args.forgetting,
            args.fixed_beta_u,
            args.exploration_policy,
        )
        tasks = build_tasks(
            datasets,
            args.data_dir,
            args.output_dir,
            fit_seeds,
            model_spec,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        print(
            f"Validating {len(tasks)} fit results with {args.max_workers} workers...",
            flush=True,
        )
        invalid = invalid_result_tasks(tasks, args.max_workers)
        print(
            f"Validated {len(tasks) - len(invalid)}/{len(tasks)} fit results; "
            f"invalid={len(invalid)}",
            flush=True,
        )
        for task in invalid[:12]:
            print(f"INVALID {task.result_path}")
        return 1 if invalid else 0
    pending = pending_result_tasks(
        tasks,
        skip_existing=bool(args.skip_existing),
        workers=args.max_workers,
    )
    print(
        f"Configured {len(tasks)} fits across {len(datasets)} datasets; "
        f"pending={len(pending)} workers={args.max_workers} model_spec={model_spec}",
        flush=True,
    )
    if args.dry_run:
        for task in pending[:12]:
            print(task.result_path)
        if len(pending) > 12:
            print(f"... {len(pending) - 12} additional tasks")
        return 0
    if not pending:
        return 0

    script_path = Path(__file__).resolve()
    failures: list[tuple[FitTask, subprocess.CompletedProcess[str]]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(pending))) as executor:
        future_to_task = {
            executor.submit(run_subprocess, worker_command(script_path, task)): task
            for task in pending
        }
        for completed, future in enumerate(as_completed(future_to_task), start=1):
            task = future_to_task[future]
            process = future.result()
            if process.returncode != 0:
                failures.append((task, process))
                print(
                    f"FAILED dataset={task.dataset} seed={task.fit_seed} "
                    f"returncode={process.returncode}\n{process.stdout}\n{process.stderr}",
                    flush=True,
                )
            elif completed % 10 == 0 or completed == len(pending):
                elapsed = time.perf_counter() - started
                print(
                    f"Completed {completed}/{len(pending)} fits "
                    f"elapsed={elapsed:.1f}s failures={len(failures)}",
                    flush=True,
                )

    if failures:
        print(f"Finished with {len(failures)} failed fits.", flush=True)
        return 1
    print(
        f"Finished {len(pending)} fits in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
