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
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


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
    update_mode: str
    normalization: str
    sigma_prior_mode: str
    sigma_prior_value: float
    command: tuple[str, ...]
    log_path: Path
    expected_exploration_path: Path
    expected_choice_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    update_mode: str
    normalization: str
    sigma_prior_mode: str
    sigma_prior_value: float
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务开始时输出当前组合，便于直接定位是哪一组参数在运行。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    if name.endswith(".joblib"):
        name = name[: -len(".joblib")]
    return name


def parse_datasets(datasets: str) -> list[str]:
    names = [_normalize_dataset_name(part) for part in str(datasets).split(",") if part.strip()]
    if not names:
        raise ValueError("At least one dataset must be provided.")
    return names


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    choices = [part.strip() for part in str(value).split(",") if part.strip()]
    if not choices:
        raise ValueError(f"At least one {label} must be provided.")
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        valid_text = ",".join(valid_values)
        invalid_text = ",".join(invalid)
        raise ValueError(f"Invalid {label}: {invalid_text}. Valid values are: {valid_text}.")
    return choices


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def resolve_joblib_path(dataset: str, data_dir: str | Path) -> Path:
    name = _normalize_dataset_name(dataset)
    path = Path(data_dir) / f"{name}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find clean joblib for dataset {dataset!r}: {path}")
    return path


def _result_prefix(joblib_path: str | Path, optimizer: str) -> str:
    stem = Path(joblib_path).stem
    if stem.endswith("_clean"):
        stem = stem[: -len("_clean")]
    return f"{stem}_{str(optimizer).lower()}"


def _safe_log_stem(
    dataset: str,
    update_mode: str,
    normalization: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> str:
    safe_dataset = _normalize_dataset_name(dataset).replace("/", "_").replace("\\", "_")
    sigma_label = (
        f"spf-{float(sigma_prior_value)}" if sigma_prior_mode == "fixed" else str(sigma_prior_mode)
    )
    return f"{safe_dataset}__{update_mode}__{normalization}__{sigma_label}"


def expected_output_paths(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> tuple[Path, Path]:
    spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
        }
    )
    result_dir = Path(output_dir) / model_spec_suffix(spec)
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
    datasets: Iterable[str],
    data_dir: str | Path,
    fit_script: str | Path,
    output_dir: str | Path,
    trial_filter: str,
    optimizer: str,
    backend: str,
    n_restarts: int,
    seed: int,
    l: float,
    biases: str,
    sigma_prior_modes: Iterable[str],
    sigma_prior_value: float | None,
    update_modes: Iterable[str] = ("single", "init_sigma", "separate"),
    normalizations: Iterable[str] = ("raw", "global_scaling", "stepwise_zscore"),
) -> list[FitTask]:
    # 外层只负责展开网格，真正的计算交给子进程执行。
    tasks: list[FitTask] = []
    logs_dir = Path(output_dir) / "logs"
    update_mode_list = list(update_modes)
    normalization_list = list(normalizations)
    for dataset in datasets:
        dataset_name = _normalize_dataset_name(dataset)
        joblib_path = resolve_joblib_path(dataset_name, data_dir)
        for update_mode in update_mode_list:
            for normalization in normalization_list:
                base_spec = {
                    "update_mode": update_mode,
                    "normalization": normalization,
                    "enabled_biases": parse_biases(biases),
                }
                for sigma_spec in [
                    spec
                    for sigma_mode in sigma_prior_modes
                    for spec in expand_sigma_prior_model_specs(
                        base_spec,
                        sigma_prior_mode=sigma_mode,
                        sigma_prior_value=sigma_prior_value,
                    )
                ]:
                    sigma_mode = str(sigma_spec["sigma_prior_mode"])
                    sigma_value = float(sigma_spec["sigma_prior_value"])
                    log_path = logs_dir / (
                        f"{_safe_log_stem(dataset_name, update_mode, normalization, sigma_mode, sigma_value)}.log"
                    )
                    exploration_path, choice_path = expected_output_paths(
                        joblib_path,
                        output_dir,
                        optimizer,
                        update_mode,
                        normalization,
                        biases,
                        sigma_mode,
                        sigma_value,
                    )
                    command = build_fit_command(
                        fit_script=fit_script,
                        joblib_path=joblib_path,
                        output_dir=output_dir,
                        trial_filter=trial_filter,
                        optimizer=optimizer,
                        backend=backend,
                        n_restarts=n_restarts,
                        seed=seed,
                        l=l,
                        biases=biases,
                        update_mode=update_mode,
                        normalization=normalization,
                        sigma_prior_mode=sigma_mode,
                        sigma_prior_value=sigma_value,
                    )
                    tasks.append(
                        FitTask(
                            dataset=dataset_name,
                            joblib_path=joblib_path,
                            update_mode=update_mode,
                            normalization=normalization,
                            sigma_prior_mode=sigma_mode,
                            sigma_prior_value=sigma_value,
                            command=command,
                            log_path=log_path,
                            expected_exploration_path=exploration_path,
                            expected_choice_path=choice_path,
                        )
                    )
    return tasks


def task_outputs_exist(task: FitTask) -> bool:
    return task.expected_exploration_path.exists() and task.expected_choice_path.exists()


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def run_task(task: FitTask) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _print_task_start(
        "fit-grid",
        dataset=task.dataset,
        update_mode=task.update_mode,
        normalization=task.normalization,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output=task.expected_exploration_path.parent,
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
    elapsed = float(time.perf_counter() - start)
    status = "ok" if completed.returncode == 0 else "failed"
    return TaskResult(
        dataset=task.dataset,
        update_mode=task.update_mode,
        normalization=task.normalization,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        returncode=int(completed.returncode),
        elapsed_seconds=elapsed,
        log_path=task.log_path,
        status=status,
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "update_mode",
                "normalization",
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
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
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
        "dataset\tupdate_mode\tnormalization\tsigma_prior_mode\tsigma_prior_value\t"
        "status\treturncode\telapsed_seconds\tlog_path"
    )
    for result in results:
        print(
            f"{result.dataset}\t{result.update_mode}\t{result.normalization}\t"
            f"{result.sigma_prior_mode}\t{result.sigma_prior_value:.6f}\t"
            f"{result.status}\t{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )


def run_grid(
    tasks: list[FitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[FitTask] = []

    for task in tasks:
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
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
                    update_mode=task.update_mode,
                    normalization=task.normalization,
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
            future_to_task = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(future_to_task):
                results.append(future.result())

    results.sort(
        key=lambda item: (
            item.dataset,
            item.update_mode,
            item.normalization,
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
            print(f"{result.dataset} {result.update_mode} {result.normalization} log={result.log_path}")
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 默认一次跑完整个数据集网格，也允许用参数裁剪到子集。
    parser = argparse.ArgumentParser(description="Run model-family fit grid across datasets.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated dataset prefixes.",
    )
    parser.add_argument(
        "--update-modes",
        "--update-mode",
        dest="update_modes",
        type=str,
        default="single,init_sigma,separate",
        help="Comma-separated update modes.",
    )
    parser.add_argument(
        "--normalizations",
        "--normalization",
        dest="normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
        help="Comma-separated normalization modes.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--fit-script", type=Path, default=PROJECT_ROOT / "scripts" / "2.fit_subject_stages.py")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "subject_fit")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--optimizer", choices=("lbfgsb", "de", "de_lbfgsb", "cmaes"), default="de_lbfgsb")
    parser.add_argument("--backend", choices=("numba",), default="numba")
    parser.add_argument("--n-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="fixed",
        help="Comma-separated sigma_prior modes: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=10,
        help="Fixed sigma_prior value used when sigma_prior_mode includes fixed.",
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
        update_modes = parse_choice_list(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = parse_choice_list(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        sigma_prior_modes = parse_choice_list(
            args.sigma_prior_mode,
            ("learn", "fixed", "both"),
            "sigma_prior_mode",
        )
        sigma_prior_value = args.sigma_prior
        if sigma_prior_value is None and any(mode in {"fixed", "both"} for mode in sigma_prior_modes):
            parser.error("--sigma-prior is required when sigma_prior_mode includes fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))
    tasks = expand_tasks(
        datasets=datasets,
        data_dir=args.data_dir,
        fit_script=args.fit_script,
        output_dir=args.output_dir,
        trial_filter=args.trial_filter,
        optimizer=args.optimizer,
        backend=args.backend,
        n_restarts=args.n_restarts,
        seed=args.seed,
        l=args.l,
        biases=args.biases,
        sigma_prior_modes=sigma_prior_modes,
        sigma_prior_value=sigma_prior_value,
        update_modes=update_modes,
        normalizations=normalizations,
    )
    summary_path = args.summary_path or args.output_dir / "model_grid_summary.csv"
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=summary_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
