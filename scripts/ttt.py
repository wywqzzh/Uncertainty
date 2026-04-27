from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
SIMULATION_FIT_DIR = PROJECT_ROOT / "outputs" / "simulation_fit"
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class SimulationFitTask:
    dataset: str
    simulation_update_mode: str
    simulation_normalization: str
    simulation_biases: str
    fit_update_mode: str
    fit_normalization: str
    fit_biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    joblib_path: Path
    command: tuple[str, ...]
    log_path: Path
    expected_exploration_path: Path
    expected_choice_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    simulation_update_mode: str
    simulation_normalization: str
    simulation_biases: str
    fit_update_mode: str
    fit_normalization: str
    fit_biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务开始时打印 simulation spec 与 fit spec，避免日志过于稀疏。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    for suffix in ("_sim_clean.joblib", "_clean.joblib", ".joblib", "_sim_clean", "_clean"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _safe_log_stem_for_spec(joblib_path: str | Path, model_spec: dict) -> str:
    dataset = _normalize_dataset_name(Path(joblib_path).name)
    return f"{dataset}__{model_spec_suffix(model_spec)}".replace("/", "_").replace("\\", "_")


def _metadata_path_from_simulation_path(joblib_path: str | Path) -> Path:
    path = Path(joblib_path)
    name = path.name
    if not name.endswith("_sim_clean.joblib"):
        raise ValueError(f"Simulation joblib must end with '_sim_clean.joblib': {path}")
    return path.with_name(name[: -len("_sim_clean.joblib")] + "_sim_metadata.joblib")


def _load_simulation_model_spec(joblib_path: str | Path) -> dict:
    metadata_path = _metadata_path_from_simulation_path(joblib_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Could not find simulation metadata file: {metadata_path}")
    metadata = joblib.load(metadata_path)
    if not isinstance(metadata, dict):
        raise TypeError(f"Simulation metadata must be a dict, got {type(metadata).__name__}.")
    if "model_spec" not in metadata:
        raise ValueError(f"Simulation metadata is missing 'model_spec': {metadata_path}")
    return normalize_model_spec(metadata["model_spec"])


def discover_simulation_joblib_paths(datasets: list[str], simulation_data_dir: str | Path) -> list[Path]:
    root = Path(simulation_data_dir)
    paths: list[Path] = []
    for dataset in datasets:
        name = _normalize_dataset_name(dataset)
        paths.extend(sorted(root.glob(f"**/{name}_sim_clean.joblib")))
    unique_paths: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)
    if not unique_paths:
        raise FileNotFoundError(
            f"Could not find any simulation joblib files under {root} for datasets={datasets!r}"
        )
    return unique_paths


def _result_prefix(joblib_path: str | Path, optimizer: str) -> str:
    stem = Path(joblib_path).stem
    if stem.endswith("_clean"):
        stem = stem[: -len("_clean")]
    return f"{stem}_{str(optimizer).lower()}"


def expected_output_paths(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    model_spec: dict,
) -> tuple[Path, Path]:
    result_dir = Path(output_dir) / model_spec_suffix(model_spec)
    prefix = _result_prefix(joblib_path, optimizer)
    return (
        result_dir / f"{prefix}_exploration_params.joblib",
        result_dir / f"{prefix}_choice_params.joblib",
    )


def build_fit_command(
    fit_script: str | Path,
    joblib_path: str | Path,
    output_dir: str | Path,
    trial_filter: str,
    optimizer: str,
    backend: str,
    n_restarts: int,
    seed: int,
    l: float,
    biases: str,
    update_mode: str,
    normalization: str,
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
) -> tuple[str, ...]:
    command = (
        sys.executable,
        str(Path(fit_script)),
        "--joblib-path",
        str(Path(joblib_path)),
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
        "--seed",
        str(int(seed)),
        "--l",
        str(float(l)),
        "--biases",
        str(biases),
        "--update-mode",
        str(update_mode),
        "--normalization",
        str(normalization),
        "--n-jobs",
        "1",
        "--sigma-prior-mode",
        str(sigma_prior_mode),
    )
    if sigma_prior_value is not None:
        command += ("--sigma-prior", str(float(sigma_prior_value)))
    return command


def expand_tasks(
    datasets: list[str],
    simulation_data_dir: str | Path,
    fit_script: str | Path,
    output_dir: str | Path,
    trial_filter: str,
    optimizer: str,
    backend: str,
    n_restarts: int,
    seed: int,
    l: float,
    simulation_update_modes: list[str],
    simulation_normalizations: list[str],
    sigma_prior_modes: list[str],
    sigma_prior_value: float | None,
) -> list[SimulationFitTask]:
    # 这里按 simulation 数据文件自身的 model_spec 自动展开任务。
    tasks: list[SimulationFitTask] = []
    logs_dir = Path(output_dir) / "logs"
    simulation_paths = discover_simulation_joblib_paths(datasets, simulation_data_dir)
    for joblib_path in simulation_paths:
        spec = _load_simulation_model_spec(joblib_path)
        if spec["update_mode"] not in simulation_update_modes:
            continue
        if spec["normalization"] not in simulation_normalizations:
            continue
        sim_biases_text = ",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none"
        for fit_spec in [
            fit_spec
            for sigma_mode in sigma_prior_modes
            for fit_spec in expand_sigma_prior_model_specs(
                spec,
                sigma_prior_mode=sigma_mode,
                sigma_prior_value=sigma_prior_value,
            )
        ]:
            fit_biases_text = (
                ",".join(fit_spec["enabled_biases"]) if fit_spec["enabled_biases"] else "none"
            )
            task_output_dir = Path(output_dir)
            exploration_path, choice_path = expected_output_paths(
                joblib_path,
                task_output_dir,
                optimizer,
                fit_spec,
            )
            command = build_fit_command(
                fit_script,
                joblib_path,
                task_output_dir,
                trial_filter,
                optimizer,
                backend,
                n_restarts,
                seed,
                l,
                fit_biases_text,
                fit_spec["update_mode"],
                fit_spec["normalization"],
                fit_spec["sigma_prior_mode"],
                float(fit_spec["sigma_prior_value"]),
            )
            tasks.append(
                SimulationFitTask(
                    dataset=_normalize_dataset_name(Path(joblib_path).name),
                    simulation_update_mode=spec["update_mode"],
                    simulation_normalization=spec["normalization"],
                    simulation_biases=sim_biases_text,
                    fit_update_mode=fit_spec["update_mode"],
                    fit_normalization=fit_spec["normalization"],
                    fit_biases=fit_biases_text,
                    sigma_prior_mode=str(fit_spec["sigma_prior_mode"]),
                    sigma_prior_value=float(fit_spec["sigma_prior_value"]),
                    joblib_path=Path(joblib_path),
                    command=command,
                    log_path=logs_dir / f"{_safe_log_stem_for_spec(joblib_path, fit_spec)}.log",
                    expected_exploration_path=exploration_path,
                    expected_choice_path=choice_path,
                )
            )
    if not tasks:
        raise FileNotFoundError(
            "No simulation joblib files matched the requested update_mode/normalization filters."
        )
    return tasks


def task_outputs_exist(task: SimulationFitTask) -> bool:
    return task.expected_exploration_path.exists() and task.expected_choice_path.exists()


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def run_task(task: SimulationFitTask) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _print_task_start(
        "fit-sim-grid",
        dataset=task.dataset,
        joblib_path=task.joblib_path,
        output_dir=task.expected_exploration_path.parent,
        sim_update=task.simulation_update_mode,
        sim_norm=task.simulation_normalization,
        sim_biases=task.simulation_biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
    )
    with task.log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(shlex.quote(part) for part in task.command) + "\n\n")
        log_file.flush()
        completed = subprocess.run(
            task.command,
            cwd=PROJECT_ROOT,
            env=_limited_env(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return TaskResult(
        dataset=task.dataset,
        simulation_update_mode=task.simulation_update_mode,
        simulation_normalization=task.simulation_normalization,
        simulation_biases=task.simulation_biases,
        fit_update_mode=task.fit_update_mode,
        fit_normalization=task.fit_normalization,
        fit_biases=task.fit_biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        returncode=int(completed.returncode),
        elapsed_seconds=float(time.perf_counter() - start),
        log_path=task.log_path,
        status="ok" if completed.returncode == 0 else "failed",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "simulation_update_mode",
                "simulation_normalization",
                "simulation_biases",
                "fit_update_mode",
                "fit_normalization",
                "fit_biases",
                "sigma_prior_mode",
                "sigma_prior_value",
                "status",
                "returncode",
                "elapsed_seconds",
                "log_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "dataset": result.dataset,
                    "simulation_update_mode": result.simulation_update_mode,
                    "simulation_normalization": result.simulation_normalization,
                    "simulation_biases": result.simulation_biases,
                    "fit_update_mode": result.fit_update_mode,
                    "fit_normalization": result.fit_normalization,
                    "fit_biases": result.fit_biases,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "status": result.status,
                    "returncode": result.returncode,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "log_path": str(result.log_path),
                }
            )
    return path


def _print_summary(results: list[TaskResult]) -> None:
    print(
        "dataset\tsim_update\tsim_norm\tsim_biases\tfit_update\tfit_norm\tfit_biases\t"
        "sigma_prior_mode\tsigma_prior_value\t"
        "status\treturncode\telapsed_seconds\tlog_path"
    )
    for result in results:
        print(
            f"{result.dataset}\t{result.simulation_update_mode}\t{result.simulation_normalization}\t"
            f"{result.simulation_biases}\t{result.fit_update_mode}\t{result.fit_normalization}\t"
            f"{result.fit_biases}\t{result.sigma_prior_mode}\t{result.sigma_prior_value:.6f}\t{result.status}\t"
            f"{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )


def run_grid(
    tasks: list[SimulationFitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[SimulationFitTask] = []
    for task in tasks:
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    simulation_update_mode=task.simulation_update_mode,
                    simulation_normalization=task.simulation_normalization,
                    simulation_biases=task.simulation_biases,
                    fit_update_mode=task.fit_update_mode,
                    fit_normalization=task.fit_normalization,
                    fit_biases=task.fit_biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="skipped",
                )
            )
            continue
        if dry_run:
            print(" ".join(shlex.quote(part) for part in task.command))
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    simulation_update_mode=task.simulation_update_mode,
                    simulation_normalization=task.simulation_normalization,
                    simulation_biases=task.simulation_biases,
                    fit_update_mode=task.fit_update_mode,
                    fit_normalization=task.fit_normalization,
                    fit_biases=task.fit_biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)

    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())

    results.sort(
        key=lambda item: (
            item.dataset,
            item.simulation_update_mode,
            item.simulation_normalization,
            item.simulation_biases,
            item.fit_update_mode,
            item.fit_normalization,
            item.fit_biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    write_summary(results, summary_path)
    _print_summary(results)
    failed = [result for result in results if result.returncode != 0]
    if failed:
        print("\nFailed tasks:")
        for result in failed:
            print(
                f"{result.dataset} sim={result.simulation_update_mode}/{result.simulation_normalization}/"
                f"{result.simulation_biases} fit={result.fit_update_mode}/{result.fit_normalization}/"
                f"{result.fit_biases} sigma_prior={result.sigma_prior_mode}:{result.sigma_prior_value} "
                f"log={result.log_path}"
            )
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 批处理只需要知道哪些 simulation 数据要处理，spec 从 metadata 自动读取。
    parser = argparse.ArgumentParser(description="Fit simulated datasets across model-family grids.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--simulation-update-modes",
        "--update-modes",
        "--update-mode",
        dest="simulation_update_modes",
        type=str,
        default="single,init_sigma,separate",
    )
    parser.add_argument(
        "--simulation-normalizations",
        "--normalizations",
        "--normalization",
        dest="simulation_normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
    )
    parser.add_argument("--fit-script", type=Path, default=PROJECT_ROOT / "scripts" / "2.fit_subject_stages.py")
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_FIT_DIR)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--optimizer", choices=("lbfgsb", "de", "de_lbfgsb", "cmaes"), default="de_lbfgsb")
    parser.add_argument("--backend", choices=("numba",), default="numba")
    parser.add_argument("--n-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="learn",
        help="Comma-separated fit sigma_prior modes: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=None,
        help="Fixed fit sigma_prior value used when sigma_prior_mode includes fixed.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        simulation_update_modes = parse_choice_list(
            args.simulation_update_modes,
            ("single", "init_sigma", "separate"),
            "simulation update mode",
        )
        simulation_normalizations = parse_choice_list(
            args.simulation_normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "simulation normalization",
        )
        sigma_prior_modes = parse_choice_list(
            args.sigma_prior_mode,
            ("learn", "fixed", "both"),
            "sigma_prior_mode",
        )
        if args.sigma_prior is None and any(mode in {"fixed", "both"} for mode in sigma_prior_modes):
            parser.error("--sigma-prior is required when sigma_prior_mode includes fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))
    tasks = expand_tasks(
        datasets=datasets,
        simulation_data_dir=args.simulation_data_dir,
        fit_script=args.fit_script,
        output_dir=args.output_dir,
        trial_filter=args.trial_filter,
        optimizer=args.optimizer,
        backend=args.backend,
        n_restarts=args.n_restarts,
        seed=args.seed,
        l=args.l,
        simulation_update_modes=simulation_update_modes,
        simulation_normalizations=simulation_normalizations,
        sigma_prior_modes=sigma_prior_modes,
        sigma_prior_value=args.sigma_prior,
    )
    summary_path = args.summary_path or args.output_dir / "simulation_fit_summary.csv"
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=summary_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
