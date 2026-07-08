# ===========================================================================
# fit_model_grid.py —— 模型族网格调度器
# ===========================================================================
# 功能概述：
#   1. 为多个数据集 × 多种模型规格（update_mode × normalization × sigma_prior）
#      自动展开全部参数组合网格。
#   2. 每个组合作为一个子进程调用 scripts/descriptive/fit_subject_stages.py 执行分阶段拟合。
#   3. 支持并行执行、跳过已有结果、dry-run 预览、以及 CSV 结果汇总。
#
# 与 fit_subject_stages.py 的关系：
#   fit_subject_stages.py 负责单数据集单规格的 exploration + choice 拟合；
#   本脚本负责在多个数据集和多种规格上调度 fit_subject_stages.py。
#
# 使用方式：
#   python scripts/descriptive/fit_model_grid.py
#     --datasets Yaya_mask,eyeMovement_Yaya_20sessions,Xixi
#     --update-modes single,init_sigma,separate
#     --normalizations raw,global_scaling,stepwise_zscore
#     --sigma-prior-mode learn,fixed
#     --sigma-prior 10
#     --max-workers 4
# ===========================================================================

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


# 将 src-layout 包目录加入 sys.path，确保可以导入 uncertainty.model。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.model.descriptive.params import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


# 限制底层数值库的线程数，每个子进程只用一个线程，避免并行时线程爆炸
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


# ===========================================================================
# 数据结构：任务描述与结果记录
# ===========================================================================

# FitTask：描述单个拟合任务（数据集名 + 模型规格 + 子进程命令）
@dataclass(frozen=True)
class FitTask:
    dataset: str
    joblib_path: Path
    update_mode: str
    normalization: str
    sigma_prior_mode: str
    sigma_prior_value: float
    observation_mode: str
    observation_samples: int
    observation_seed: int
    fit_stopping: bool
    command: tuple[str, ...]
    log_path: Path
    expected_exploration_path: Path
    expected_stopping_path: Path | None
    expected_choice_path: Path


# TaskResult：记录单个拟合任务的执行结果
@dataclass(frozen=True)
class TaskResult:
    dataset: str
    update_mode: str
    normalization: str
    sigma_prior_mode: str
    sigma_prior_value: float
    observation_mode: str
    observation_samples: int
    observation_seed: int
    fit_stopping: bool
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


# ===========================================================================
# 工具函数：名称规范化、路径解析、参数解析
# ===========================================================================

def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务开始时输出当前组合，便于直接定位是哪一组参数在运行。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_dataset_name(dataset: str) -> str:
    # 统一数据集命名：去掉 _clean 后缀和 .joblib 扩展名
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    if name.endswith(".joblib"):
        name = name[: -len(".joblib")]
    return name


def parse_datasets(datasets: str) -> list[str]:
    # 解析逗号分隔的数据集名称列表
    names = [_normalize_dataset_name(part) for part in str(datasets).split(",") if part.strip()]
    if not names:
        raise ValueError("At least one dataset must be provided.")
    return names


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    # 解析并验证逗号分隔的选项列表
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
    # 解析 bias 类型字符串（如 "side,switch,class"），返回去重后的元组
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def resolve_joblib_path(dataset: str, data_dir: str | Path) -> Path:
    # 根据数据集名称在 data/ 目录下查找对应的 _clean.joblib 文件
    name = _normalize_dataset_name(dataset)
    path = Path(data_dir) / f"{name}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find clean joblib for dataset {dataset!r}: {path}")
    return path


def _result_prefix(joblib_path: str | Path, optimizer: str) -> str:
    # 生成结果文件前缀，如 "Xixi_de_lbfgsb"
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
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> str:
    # 构造安全的日志文件名（替换路径分隔符等特殊字符）
    safe_dataset = _normalize_dataset_name(dataset).replace("/", "_").replace("\\", "_")
    sigma_label = (
        f"spf-{float(sigma_prior_value)}" if sigma_prior_mode == "fixed" else str(sigma_prior_mode)
    )
    observation_label = ""
    if str(observation_mode).lower() != "expected":
        observation_label = (
            f"__obs-{observation_mode}-n{int(observation_samples)}-seed{int(observation_seed)}"
        )
    return f"{safe_dataset}__{update_mode}__{normalization}__{sigma_label}{observation_label}"


def expected_output_paths(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> tuple[Path, Path]:
    # 根据模型规格计算 exploration 和 choice 结果文件的输出路径
    spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
            "observation_mode": observation_mode,
            "observation_samples": observation_samples,
            "observation_seed": observation_seed,
        }
    )
    result_dir = Path(output_dir) / model_spec_suffix(spec)
    prefix = _result_prefix(joblib_path, optimizer)
    return (
        result_dir / f"{prefix}_exploration_params.joblib",
        result_dir / f"{prefix}_choice_params.joblib",
    )


def expected_stopping_output_path(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    # stopping 输出与同一模型规格下的 exploration/choice 输出共用目录。
    spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
            "observation_mode": observation_mode,
            "observation_samples": observation_samples,
            "observation_seed": observation_seed,
        }
    )
    result_dir = Path(output_dir) / model_spec_suffix(spec)
    prefix = _result_prefix(joblib_path, optimizer)
    return result_dir / f"{prefix}_stopping_params.joblib"


# ===========================================================================
# 子进程命令构造
# ===========================================================================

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
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
    fit_stopping: bool = False,
) -> tuple[str, ...]:
    # 构造对 fit_subject_stages.py 的子进程调用命令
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
        "--observation-mode",
        str(observation_mode),
        "--observation-samples",
        str(int(observation_samples)),
        "--observation-seed",
        str(int(observation_seed)),
    )
    # fixed 模式需要显式传入 sigma_prior 值
    if sigma_prior_value is not None:
        command += ("--sigma-prior", str(float(sigma_prior_value)))
    if fit_stopping:
        command += ("--fit-stopping",)
    return command


# ===========================================================================
# 网格展开：数据集 × update_mode × normalization × sigma_prior 全组合
# ===========================================================================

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
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
    fit_stopping: bool = False,
    update_modes: Iterable[str] = ("single", "init_sigma", "separate"),
    normalizations: Iterable[str] = ("raw", "global_scaling", "stepwise_zscore"),
) -> list[FitTask]:
    # 外层只负责展开网格，真正的计算交给子进程执行。
    tasks: list[FitTask] = []
    logs_dir = Path(output_dir) / "logs"
    update_mode_list = list(update_modes)
    normalization_list = list(normalizations)

    # 三重循环展开：数据集 × (update_mode × normalization) × sigma_prior
    for dataset in datasets:
        dataset_name = _normalize_dataset_name(dataset)
        joblib_path = resolve_joblib_path(dataset_name, data_dir)
        for update_mode in update_mode_list:
            for normalization in normalization_list:
                base_spec = {
                    "update_mode": update_mode,
                    "normalization": normalization,
                    "enabled_biases": parse_biases(biases),
                    "observation_mode": observation_mode,
                    "observation_samples": observation_samples,
                    "observation_seed": observation_seed,
                }
                # sigma_prior 通过 expand_sigma_prior_model_specs 展开
                # （both 模式会同时生成 learn 和 fixed 两个子规格）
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
                        _safe_log_stem(
                            dataset_name,
                            update_mode,
                            normalization,
                            sigma_mode,
                            sigma_value,
                            observation_mode,
                            observation_samples,
                            observation_seed,
                        )
                        + ".log"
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
                        observation_mode,
                        observation_samples,
                        observation_seed,
                    )
                    stopping_path = (
                        expected_stopping_output_path(
                            joblib_path,
                            output_dir,
                            optimizer,
                            update_mode,
                            normalization,
                            biases,
                            sigma_mode,
                            sigma_value,
                            observation_mode,
                            observation_samples,
                            observation_seed,
                        )
                        if fit_stopping
                        else None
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
                        observation_mode=observation_mode,
                        observation_samples=observation_samples,
                        observation_seed=observation_seed,
                        fit_stopping=bool(fit_stopping),
                    )
                    tasks.append(
                        FitTask(
                            dataset=dataset_name,
                            joblib_path=joblib_path,
                            update_mode=update_mode,
                            normalization=normalization,
                            sigma_prior_mode=sigma_mode,
                            sigma_prior_value=sigma_value,
                            observation_mode=observation_mode,
                            observation_samples=int(observation_samples),
                            observation_seed=int(observation_seed),
                            fit_stopping=bool(fit_stopping),
                            command=command,
                            log_path=log_path,
                            expected_exploration_path=exploration_path,
                            expected_stopping_path=stopping_path,
                            expected_choice_path=choice_path,
                        )
                    )
    return tasks


# ===========================================================================
# 网格执行：任务检查、运行、汇总
# ===========================================================================

def task_outputs_exist(task: FitTask) -> bool:
    # 检查 exploration 和 choice 的结果文件是否均存在
    required = [
        task.expected_exploration_path,
        task.expected_choice_path,
    ]
    if task.fit_stopping:
        if task.expected_stopping_path is None:
            raise ValueError("fit_stopping=True requires expected_stopping_path.")
        required.append(task.expected_stopping_path)
    return all(path.exists() for path in required)


def default_max_workers(n_tasks: int) -> int:
    # 默认最大并行数：任务数与 CPU 核数之半取较小值，且至少为 1
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _limited_env() -> dict[str, str]:
    # 构造限制底层线程数的子进程环境变量
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def run_task(task: FitTask) -> TaskResult:
    # 通过子进程执行单个拟合任务，stdout/stderr 合并写入日志文件
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _print_task_start(
        "fit-grid",
        dataset=task.dataset,
        update_mode=task.update_mode,
        normalization=task.normalization,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
        fit_stopping=task.fit_stopping,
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
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
        fit_stopping=task.fit_stopping,
        returncode=int(completed.returncode),
        elapsed_seconds=elapsed,
        log_path=task.log_path,
        status=status,
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    # 将所有任务的执行结果写入 CSV 汇总文件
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
                "observation_mode",
                "observation_samples",
                "observation_seed",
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
                    "observation_mode": result.observation_mode,
                    "observation_samples": result.observation_samples,
                    "observation_seed": result.observation_seed,
                    "status": result.status,
                    "returncode": result.returncode,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "log_path": str(result.log_path),
                }
            )
    return path


def _print_summary(results: list[TaskResult]) -> None:
    # 在终端打印所有任务结果的制表符分隔汇总表
    print(
        "dataset\tupdate_mode\tnormalization\tsigma_prior_mode\tsigma_prior_value\t"
        "observation_mode\tobservation_samples\tobservation_seed\tfit_stopping\t"
        "status\treturncode\telapsed_seconds\tlog_path"
    )
    for result in results:
        print(
            f"{result.dataset}\t{result.update_mode}\t{result.normalization}\t"
            f"{result.sigma_prior_mode}\t{result.sigma_prior_value:.6f}\t"
            f"{result.observation_mode}\t{result.observation_samples}\t{result.observation_seed}\t"
            f"{int(bool(result.fit_stopping))}\t{result.status}\t"
            f"{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )


# ===========================================================================
# 网格执行主流程
# ===========================================================================

def run_grid(
    tasks: list[FitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    # 网格执行主函数：
    #   - dry_run：只打印每个任务的命令行，不实际执行
    #   - skip_existing：跳过输出文件已存在的任务
    #   - 正常模式：通过线程池并行提交子进程
    results: list[TaskResult] = []
    runnable: list[FitTask] = []

    for task in tasks:
        # 跳过已有结果的任务
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    observation_mode=task.observation_mode,
                    observation_samples=task.observation_samples,
                    observation_seed=task.observation_seed,
                    fit_stopping=task.fit_stopping,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="skipped",
                )
            )
            continue
        # dry-run 模式：只打印命令，不执行
        if dry_run:
            print(" ".join(shlex.quote(part) for part in task.command))
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    observation_mode=task.observation_mode,
                    observation_samples=task.observation_samples,
                    observation_seed=task.observation_seed,
                    fit_stopping=task.fit_stopping,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)

    # 并行执行需要运行的任务
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_task = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(future_to_task):
                results.append(future.result())

    # 按数据集、模型规格排序
    results.sort(
        key=lambda item: (
            item.dataset,
            item.update_mode,
            item.normalization,
            item.sigma_prior_mode,
            item.sigma_prior_value,
            item.observation_mode,
            item.observation_samples,
            item.observation_seed,
            item.fit_stopping,
        )
    )
    write_summary(results, summary_path)
    _print_summary(results)

    # 输出失败任务列表
    failed = [result for result in results if result.returncode != 0]
    if failed:
        print("\nFailed tasks:")
        for result in failed:
            print(
                f"{result.dataset} {result.update_mode} {result.normalization} "
                f"observation={result.observation_mode}:n{result.observation_samples}:seed{result.observation_seed} "
                f"log={result.log_path}"
            )
        return 1
    return 0


# ===========================================================================
# 命令行参数解析与主入口
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    # 默认一次跑完整个数据集网格，也允许用参数裁剪到子集。
    parser = argparse.ArgumentParser(description="Run model-family fit grid across datasets.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated dataset prefixes.Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
    )
    parser.add_argument(
        "--update-modes",
        "--update-mode",
        dest="update_modes",
        type=str,
        default="separate",
        help="Comma-separated simulation update modes: single, init_sigma, or separate.",
    )
    parser.add_argument(
        "--normalizations",
        "--normalization",
        dest="normalizations",
        type=str,
        default="raw",
        help="Comma-separated normalization modes.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--fit-script", type=Path, default=PROJECT_ROOT / "scripts" / "descriptive" / "fit_subject_stages.py")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "subject_fit")
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--optimizer", choices=("lbfgsb", "de", "de_lbfgsb", "cmaes"), default="de_lbfgsb")
    parser.add_argument("--backend", choices=("numba",), default="numba")
    parser.add_argument("--n-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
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
        default=5,
        help="Fixed sigma_prior value used when sigma_prior_mode includes fixed.",
    )
    parser.add_argument(
        "--observation-mode",
        choices=("expected", "sampled_mean"),
        default="sampled_mean",
        help=(
            "Belief-update observation replay mode. expected keeps obs=r; "
            "sampled_mean averages noisy observations per fixation."
        ),
    )
    parser.add_argument(
        "--observation-samples",
        type=int,
        default=50,
        help="Number of noisy observations averaged per fixation when observation-mode=sampled_mean.",
    )
    parser.add_argument(
        "--observation-seed",
        type=int,
        default=1234,
        help="Seed for sampled_mean common random numbers; defaults to --seed.",
    )
    parser.add_argument(
        "--fit-stopping",
        action="store_true",
        help="Also fit stopping params in each model-grid task.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    # 主入口：解析参数 → 展开任务网格 → 执行或预览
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
        observation_samples = int(args.observation_samples)
        if observation_samples < 1:
            parser.error("--observation-samples must be >= 1.")
        observation_seed = int(args.seed if args.observation_seed is None else args.observation_seed)
        if observation_seed < 0:
            parser.error("--observation-seed must be non-negative.")
    except ValueError as exc:
        parser.error(str(exc))

    # 展开所有参数组合的任务网格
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
        observation_mode=args.observation_mode,
        observation_samples=observation_samples,
        observation_seed=observation_seed,
        fit_stopping=bool(args.fit_stopping),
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
