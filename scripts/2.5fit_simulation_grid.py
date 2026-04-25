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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.utils import model_spec_suffix, normalize_model_spec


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
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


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


def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _spec(update_mode: str, normalization: str, biases: str) -> dict:
    return normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
        }
    )


def simulation_data_path(
    dataset: str,
    simulation_data_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    path = Path(simulation_data_dir) / model_spec_suffix(_spec(update_mode, normalization, biases)) / (
        f"{_normalize_dataset_name(dataset)}_sim_clean.joblib"
    )
    if not path.exists():
        raise FileNotFoundError(f"Could not find simulation joblib: {path}")
    return path


def _result_prefix(joblib_path: str | Path, optimizer: str) -> str:
    stem = Path(joblib_path).stem
    if stem.endswith("_clean"):
        stem = stem[: -len("_clean")]
    return f"{stem}_{str(optimizer).lower()}"


def expected_output_paths(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
) -> tuple[Path, Path]:
    result_dir = Path(output_dir) / model_spec_suffix(_spec(update_mode, normalization, biases))
    prefix = _result_prefix(joblib_path, optimizer)
    return (
        result_dir / f"{prefix}_exploration_params.joblib",
        result_dir / f"{prefix}_choice_params.joblib",
    )


def _safe_log_stem(task: SimulationFitTask) -> str:
    sim_suffix = model_spec_suffix(
        _spec(task.simulation_update_mode, task.simulation_normalization, task.simulation_biases)
    )
    fit_suffix = model_spec_suffix(
        _spec(task.fit_update_mode, task.fit_normalization, task.fit_biases)
    )
    return f"{task.dataset}__sim-{sim_suffix}__fit-{fit_suffix}".replace("/", "_").replace("\\", "_")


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
) -> tuple[str, ...]:
    return (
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
    )


def expand_tasks(
    datasets: list[str],
    simulation_data_dir: str | Path,
    fit_script: str | Path,
    output_dir: str | Path,
    simulation_update_modes: list[str],
    simulation_normalizations: list[str],
    simulation_biases: list[str],
    fit_update_modes: list[str],
    fit_normalizations: list[str],
    fit_biases: list[str],
    trial_filter: str,
    optimizer: str,
    backend: str,
    n_restarts: int,
    seed: int,
    l: float,
) -> list[SimulationFitTask]:
    tasks: list[SimulationFitTask] = []
    logs_dir = Path(output_dir) / "logs"
    for dataset in datasets:
        dataset_name = _normalize_dataset_name(dataset)
        for sim_update in simulation_update_modes:
            for sim_norm in simulation_normalizations:
                for sim_biases in simulation_biases:
                    sim_suffix = model_spec_suffix(_spec(sim_update, sim_norm, sim_biases))
                    joblib_path = simulation_data_path(
                        dataset_name,
                        simulation_data_dir,
                        sim_update,
                        sim_norm,
                        sim_biases,
                    )
                    for fit_update in fit_update_modes:
                        for fit_norm in fit_normalizations:
                            for fit_bias in fit_biases:
                                task_output_dir = Path(output_dir) / sim_suffix
                                exploration_path, choice_path = expected_output_paths(
                                    joblib_path,
                                    task_output_dir,
                                    optimizer,
                                    fit_update,
                                    fit_norm,
                                    fit_bias,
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
                                    fit_bias,
                                    fit_update,
                                    fit_norm,
                                )
                                task = SimulationFitTask(
                                    dataset=dataset_name,
                                    simulation_update_mode=sim_update,
                                    simulation_normalization=sim_norm,
                                    simulation_biases=sim_biases,
                                    fit_update_mode=fit_update,
                                    fit_normalization=fit_norm,
                                    fit_biases=fit_bias,
                                    joblib_path=joblib_path,
                                    command=command,
                                    log_path=logs_dir / "placeholder.log",
                                    expected_exploration_path=exploration_path,
                                    expected_choice_path=choice_path,
                                )
                                tasks.append(
                                    SimulationFitTask(
                                        **{
                                            **task.__dict__,
                                            "log_path": logs_dir / f"{_safe_log_stem(task)}.log",
                                        }
                                    )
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
        "status\treturncode\telapsed_seconds\tlog_path"
    )
    for result in results:
        print(
            f"{result.dataset}\t{result.simulation_update_mode}\t{result.simulation_normalization}\t"
            f"{result.simulation_biases}\t{result.fit_update_mode}\t{result.fit_normalization}\t"
            f"{result.fit_biases}\t{result.status}\t"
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
                f"{result.fit_biases} log={result.log_path}"
            )
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit simulated datasets across model-family grids.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument("--fit-script", type=Path, default=PROJECT_ROOT / "scripts" / "2.0fit_subject_stages.py")
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_FIT_DIR)
    parser.add_argument("--simulation-update-modes", type=str, default="init_sigma")
    parser.add_argument("--simulation-normalizations", type=str, default="global_scaling")
    parser.add_argument("--simulation-biases", type=str, default="side,switch,class")
    parser.add_argument("--update-mode", "--update-modes", dest="update_modes", type=str, default="init_sigma")
    parser.add_argument("--normalization", "--normalizations", dest="normalizations", type=str, default="global_scaling")
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--optimizer", choices=("lbfgsb", "de", "de_lbfgsb", "cmaes"), default="de_lbfgsb")
    parser.add_argument("--backend", choices=("numba", "numpy"), default="numba")
    parser.add_argument("--n-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        sim_update_modes = parse_choice_list(args.simulation_update_modes, ("single", "init_sigma", "separate"), "simulation_update_mode")
        sim_normalizations = parse_choice_list(args.simulation_normalizations, ("raw", "global_scaling", "stepwise_zscore"), "simulation_normalization")
        simulation_biases = parse_bias_specs(args.simulation_biases)
        fit_update_modes = parse_choice_list(args.update_modes, ("single", "init_sigma", "separate"), "update_mode")
        fit_normalizations = parse_choice_list(args.normalizations, ("raw", "global_scaling", "stepwise_zscore"), "normalization")
        fit_biases = parse_bias_specs(args.biases)
    except ValueError as exc:
        parser.error(str(exc))
    tasks = expand_tasks(
        datasets=datasets,
        simulation_data_dir=args.simulation_data_dir,
        fit_script=args.fit_script,
        output_dir=args.output_dir,
        simulation_update_modes=sim_update_modes,
        simulation_normalizations=sim_normalizations,
        simulation_biases=simulation_biases,
        fit_update_modes=fit_update_modes,
        fit_normalizations=fit_normalizations,
        fit_biases=fit_biases,
        trial_filter=args.trial_filter,
        optimizer=args.optimizer,
        backend=args.backend,
        n_restarts=args.n_restarts,
        seed=args.seed,
        l=args.l,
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
