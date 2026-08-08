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
from uncertainty.model.descriptive.fitting import (  # noqa: E402
    CONFIDENCE_KERNEL_NAME,
    CONFIDENCE_TRIAL_BATCH_SIZE,
    MVN_CONFIDENCE_KERNEL_NAME,
    OPTIMIZER_CHOICES,
    PAIRWISE_CONFIDENCE_KERNEL_NAME,
    QMC_DIFF_CONFIDENCE_KERNEL_NAME,
    get_default_explore_params,
)
from uncertainty.model.descriptive.params import (  # noqa: E402
    DEFAULT_EXPLORE_BOUND_PRESET,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    VALID_EXPLORE_BOUND_PRESETS,
    exploration_optimizer_bounds,
    normalize_model_spec,
)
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
    enabled_biases: tuple[str, ...] | str = ("side", "switch", "class"),
    use_distance: bool = True,
    fixed_gamma_obs: float | None = None,
    sigma_max_cap: float = DESCRIPTIVE_SIGMA_MAX_CAP,
    lookahead_objective: str = "expected_reward",
    lookahead_confidence_samples: int = 64,
    lookahead_confidence_seed: int = 20260719,
    lookahead_quadrature_order: int = 5,
    lookahead_confidence_method: str = "sobol",
) -> dict:
    """Return the fixed model specification for one identifiability experiment."""
    return normalize_model_spec(
        {
            "update_mode": str(update_mode),
            "initialization_mode": str(initialization_mode),
            "first_fixation_mode": str(first_fixation_mode),
            "normalization": "raw",
            "enabled_biases": enabled_biases,
            "sigma_prior_mode": "fixed",
            "sigma_prior_value": 5.0,
            "observation_mode": "expected",
            "forgetting": bool(forgetting),
            "fixed_beta_u": fixed_beta_u,
            "fixed_gamma_obs": fixed_gamma_obs,
            "sigma_max_cap": sigma_max_cap,
            "exploration_policy": str(exploration_policy),
            "lookahead_objective": str(lookahead_objective),
            "lookahead_confidence_samples": int(lookahead_confidence_samples),
            "lookahead_confidence_seed": int(lookahead_confidence_seed),
            "lookahead_quadrature_order": int(lookahead_quadrature_order),
            "lookahead_confidence_method": str(lookahead_confidence_method),
            "use_distance": bool(use_distance),
        }
    )


DEFAULT_MODEL_SPEC = experiment_model_spec("separate")
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def mem_available_gib() -> float:
    """Read currently available system memory from Linux procfs."""
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / (1024.0**2)
    raise RuntimeError("Could not read MemAvailable from /proc/meminfo.")


def validate_memory_capacity(
    peak_rss_gib: float,
    max_workers: int,
) -> tuple[float, float]:
    """Apply the preregistered process-pool memory safety formula."""
    peak = float(peak_rss_gib)
    workers = int(max_workers)
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError(f"peak_rss_gib must be positive and finite, got {peak_rss_gib}.")
    if workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}.")
    available = mem_available_gib()
    required = 1.25 * peak * workers + 20.0
    if required >= available:
        raise RuntimeError(
            "Memory safety check failed: "
            f"required={required:.2f} GiB, MemAvailable={available:.2f} GiB."
        )
    return required, available


@dataclass(frozen=True)
class FitTask:
    dataset: str
    joblib_path: Path
    fit_seed: int
    result_path: Path
    model_spec: dict
    bound_preset: str = DEFAULT_EXPLORE_BOUND_PRESET
    optimizer: str = "de_lbfgsb"


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(part.strip() for part in str(value).split(",") if part.strip())
    if not datasets:
        raise ValueError("At least one dataset is required.")
    return datasets


def parse_dataset_seed_counts(
    value: str | None,
    datasets: tuple[str, ...],
    default_count: int,
) -> dict[str, int]:
    """Return per-dataset seed budgets while preserving dataset order."""
    if int(default_count) < 1:
        raise ValueError("n_seeds must be >= 1.")
    if value is None or not str(value).strip():
        return {dataset: int(default_count) for dataset in datasets}

    parsed: dict[str, int] = {}
    for item in str(value).split(","):
        name, separator, count_text = item.strip().partition("=")
        if not separator or not name or not count_text:
            raise ValueError(
                "dataset_seed_counts must use comma-separated dataset=count entries."
            )
        if name in parsed:
            raise ValueError(f"Duplicate dataset seed count: {name!r}.")
        count = int(count_text)
        if count < 1:
            raise ValueError(f"Seed count for {name} must be >= 1, got {count}.")
        parsed[name] = count

    if set(parsed) != set(datasets):
        raise ValueError(
            "dataset_seed_counts must contain every requested dataset exactly once; "
            f"expected {datasets}, got {tuple(parsed)}."
        )
    return {dataset: parsed[dataset] for dataset in datasets}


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
    optimizer: str = "de_lbfgsb",
) -> Path:
    dataset_dir = Path(output_dir) / dataset_token(joblib_path)
    return fit_result_path(
        dataset_dir,
        joblib_path,
        optimizer,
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
    expected_bounds = exploration_optimizer_bounds(task.model_spec, task.bound_preset)
    saved_preset = exploration.get(
        "optimizer_bound_preset",
        DEFAULT_EXPLORE_BOUND_PRESET,
    )
    saved_bounds_raw = exploration.get("optimizer_bounds")
    if saved_bounds_raw is None:
        bounds_match = task.bound_preset == DEFAULT_EXPLORE_BOUND_PRESET
    elif isinstance(saved_bounds_raw, dict):
        try:
            saved_bounds = {
                str(key): tuple(float(item) for item in value)
                for key, value in saved_bounds_raw.items()
            }
        except (TypeError, ValueError):
            bounds_match = False
        else:
            bounds_match = saved_bounds == expected_bounds
    else:
        bounds_match = False
    confidence_metadata_match = True
    if task.model_spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        confidence_method = task.model_spec.get("lookahead_confidence_method", "sobol")
        if confidence_method == "mvn_cdf":
            expected_kernel = MVN_CONFIDENCE_KERNEL_NAME
        elif confidence_method == "pairwise_closed":
            expected_kernel = PAIRWISE_CONFIDENCE_KERNEL_NAME
        elif confidence_method == "qmc_diff":
            expected_kernel = QMC_DIFF_CONFIDENCE_KERNEL_NAME
        else:
            expected_kernel = CONFIDENCE_KERNEL_NAME
        confidence_metadata_match = bool(
            result["run"].get("confidence_kernel") == expected_kernel
            and int(result["run"].get("confidence_trial_batch_size", -1))
            == CONFIDENCE_TRIAL_BATCH_SIZE
        )
    return bool(
        result.get("status") == "exploration_complete"
        and result.get("choice") is None
        and result.get("stopping") is None
        and int(result["run"].get("seed", -1)) == task.fit_seed
        and int(result["run"].get("n_restarts", -1)) == 1
        and int(result["run"].get("n_global_restarts", -1)) == 1
        and int(result["run"].get("global_restart_workers", -1)) == 1
        and int(result["run"].get("n_jobs", -1)) == 1
        and str(result["run"].get("optimizer", "de_lbfgsb")) == task.optimizer
        and int(saved_prediction_count) >= 0
        and normalize_model_spec(result["run"].get("model_spec")) == task.model_spec
        and str(saved_preset) == task.bound_preset
        and bounds_match
        and confidence_metadata_match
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
    bound_preset: str = DEFAULT_EXPLORE_BOUND_PRESET,
    optimizer: str = "de_lbfgsb",
) -> list[FitTask]:
    normalized_spec = normalize_model_spec(model_spec)
    preset_name = str(bound_preset).strip().lower()
    exploration_optimizer_bounds(normalized_spec, preset_name)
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
                        optimizer,
                    ),
                    model_spec=normalized_spec,
                    bound_preset=preset_name,
                    optimizer=str(optimizer),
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
        optimizer=task.optimizer,
        backend="numba",
        n_jobs=1,
        model_spec=task.model_spec,
        n_global_restarts=1,
        global_restart_workers=1,
        optimizer_bounds=exploration_optimizer_bounds(
            task.model_spec,
            task.bound_preset,
        ),
    )
    exploration["optimizer_bound_preset"] = task.bound_preset
    result = staged_fit.build_fit_result(
        exploration,
        optimizer=task.optimizer,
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
        "--optimizer",
        task.optimizer,
        "--update-mode",
        str(task.model_spec["update_mode"]),
        "--initialization-mode",
        str(task.model_spec["initialization_mode"]),
        "--first-fixation-mode",
        str(task.model_spec["first_fixation_mode"]),
        "--bound-preset",
        task.bound_preset,
        "--forgetting" if task.model_spec.get("forgetting", False) else "--no-forgetting",
    ]
    if task.model_spec.get("fixed_beta_u") is not None:
        command.extend(["--fixed-beta-u", str(float(task.model_spec["fixed_beta_u"]))])
    if task.model_spec.get("fixed_gamma_obs") is not None:
        command.extend(
            ["--fixed-gamma-obs", str(float(task.model_spec["fixed_gamma_obs"]))]
        )
    if float(task.model_spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)) != DESCRIPTIVE_SIGMA_MAX_CAP:
        command.extend(
            ["--sigma-max-cap", str(float(task.model_spec["sigma_max_cap"]))]
        )
    command.extend(
        ["--exploration-policy", str(task.model_spec.get("exploration_policy", "direct"))]
    )
    if task.model_spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        command.extend(
            [
                "--lookahead-objective",
                "path_confidence",
                "--lookahead-confidence-method",
                str(task.model_spec.get("lookahead_confidence_method", "sobol")),
                "--lookahead-confidence-samples",
                str(int(task.model_spec["lookahead_confidence_samples"])),
                "--lookahead-confidence-seed",
                str(int(task.model_spec["lookahead_confidence_seed"])),
                "--lookahead-quadrature-order",
                str(int(task.model_spec["lookahead_quadrature_order"])),
            ]
        )
    biases = task.model_spec["enabled_biases"]
    command.extend(["--biases", ",".join(biases) if biases else "none"])
    command.append("--distance" if task.model_spec.get("use_distance", True) else "--no-distance")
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
        "--optimizer",
        choices=OPTIMIZER_CHOICES,
        default="de_lbfgsb",
        help="Exploration optimizer used for every fit.",
    )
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
        "--lookahead-objective",
        choices=("expected_reward", "path_confidence"),
        default="expected_reward",
        help="Terminal objective used by focal lookahead.",
    )
    parser.add_argument("--lookahead-confidence-samples", type=int, default=64)
    parser.add_argument("--lookahead-confidence-seed", type=int, default=20260719)
    parser.add_argument("--lookahead-quadrature-order", type=int, default=5)
    parser.add_argument(
        "--lookahead-confidence-method",
        choices=("sobol", "mvn_cdf", "pairwise_closed", "qmc_diff"),
        default="sobol",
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
    parser.add_argument(
        "--fixed-gamma-obs",
        type=float,
        default=None,
        help="Fix gamma_obs at this value; omit to fit gamma_obs.",
    )
    parser.add_argument(
        "--sigma-max-cap",
        type=float,
        default=DESCRIPTIVE_SIGMA_MAX_CAP,
        help="Maximum additive-power observation-noise endpoint.",
    )
    parser.add_argument(
        "--biases",
        default="side,switch,class",
        help="Comma-separated subset of side,switch,class,tree, or 'none'.",
    )
    parser.add_argument(
        "--distance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the Euclidean fixation-distance cost.",
    )
    parser.add_argument(
        "--bound-preset",
        choices=tuple(sorted(VALID_EXPLORE_BOUND_PRESETS)),
        default=DEFAULT_EXPLORE_BOUND_PRESET,
        help="Exploration optimizer-bound preset saved with each result.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=exploration_data_dir("01_predict_sep", "free"),
    )
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument(
        "--dataset-seed-counts",
        default=None,
        help=(
            "Optional dataset=count mapping. When provided, overrides --n-seeds "
            "separately for each requested dataset."
        ),
    )
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=min(100, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--peak-rss-gib",
        type=float,
        default=None,
        help=(
            "Measured single-process peak RSS. Required for non-dry-run "
            "profile_de_lbfgsb pools."
        ),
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
                args.biases,
                args.distance,
                args.fixed_gamma_obs,
                args.sigma_max_cap,
                args.lookahead_objective,
                args.lookahead_confidence_samples,
                args.lookahead_confidence_seed,
                args.lookahead_quadrature_order,
                args.lookahead_confidence_method,
            ),
            bound_preset=str(args.bound_preset),
            optimizer=str(args.optimizer),
        )
        output = run_one(task)
        print(f"Saved {output}")
        return 0

    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1.")
    try:
        datasets = parse_datasets(args.datasets)
        seed_counts = parse_dataset_seed_counts(
            args.dataset_seed_counts,
            datasets,
            args.n_seeds,
        )
        model_spec = experiment_model_spec(
            args.update_mode,
            args.initialization_mode,
            args.first_fixation_mode,
            args.forgetting,
            args.fixed_beta_u,
            args.exploration_policy,
            args.biases,
            args.distance,
            args.fixed_gamma_obs,
            args.sigma_max_cap,
            args.lookahead_objective,
            args.lookahead_confidence_samples,
            args.lookahead_confidence_seed,
            args.lookahead_quadrature_order,
            args.lookahead_confidence_method,
        )
        tasks = []
        for dataset in datasets:
            tasks.extend(
                build_tasks(
                    (dataset,),
                    args.data_dir,
                    args.output_dir,
                    generate_fit_seeds(args.seed_root, seed_counts[dataset]),
                    model_spec,
                    args.bound_preset,
                    args.optimizer,
                )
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
        f"pending={len(pending)} workers={args.max_workers} "
        f"seed_counts={seed_counts} bound_preset={args.bound_preset} "
        f"model_spec={model_spec}",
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
    if args.optimizer == "profile_de_lbfgsb":
        if args.peak_rss_gib is None:
            parser.error(
                "--peak-rss-gib is required before launching profile_de_lbfgsb fits."
            )
        try:
            required_gib, available_gib = validate_memory_capacity(
                args.peak_rss_gib,
                min(args.max_workers, len(pending)),
            )
        except (RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        print(
            f"Memory safety check passed: required={required_gib:.2f} GiB "
            f"MemAvailable={available_gib:.2f} GiB",
            flush=True,
        )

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
