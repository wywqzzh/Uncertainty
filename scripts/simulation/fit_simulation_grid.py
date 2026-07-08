# 仿真数据拟合网格脚本
# 功能：对按不同模型规格（update_mode / normalization / biases）生成的仿真数据，
#       按网格化方式批量调用 fit_subject_stages.py 进行模型拟合，支持多种 sigma_prior 策略。
# 工作方式：从仿真数据的 metadata 中自动读取其真实模型规格（model_spec），
#          根据命令行指定的 sigma_prior_mode 展开拟合任务网格，并行执行拟合子进程，
#          最终输出每个任务的拟合参数文件及汇总 CSV。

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


# 将 src-layout 包目录加入 sys.path，确保可以导入 uncertainty.model。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.model.descriptive.params import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


# 仿真数据与拟合输出的默认目录
SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
SIMULATION_FIT_DIR = PROJECT_ROOT / "outputs" / "simulation_fit"

# 限制底层数值库的线程数，避免并行子进程之间的线程竞争
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


# ---------------------------------------------------------------------------
# 数据类定义
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SimulationFitTask:
    """单个仿真拟合任务：记录仿真数据来源、仿真与拟合的模型规格、子进程命令及输出路径。"""
    dataset: str                           # 数据集名称
    simulation_update_mode: str            # 仿真时使用的更新模式
    simulation_normalization: str          # 仿真时使用的归一化方式
    simulation_biases: str                 # 仿真时启用的偏差项
    fit_update_mode: str                   # 拟合时使用的更新模式
    fit_normalization: str                 # 拟合时使用的归一化方式
    fit_biases: str                        # 拟合时启用的偏差项
    sigma_prior_mode: str                  # sigma 先验模式：learn / fixed
    sigma_prior_value: float               # sigma 先验固定值（仅 fixed 模式有效）
    joblib_path: Path                      # 仿真数据 joblib 文件路径
    command: tuple[str, ...]               # 子进程命令行
    log_path: Path                         # 子进程日志输出路径
    expected_exploration_path: Path        # 预期 exploration 拟合结果路径
    expected_choice_path: Path             # 预期 choice 拟合结果路径


@dataclass(frozen=True)
class TaskResult:
    """单个仿真拟合任务的执行结果。"""
    dataset: str
    simulation_update_mode: str
    simulation_normalization: str
    simulation_biases: str
    fit_update_mode: str
    fit_normalization: str
    fit_biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    returncode: int                        # 子进程返回码（0 表示成功）
    elapsed_seconds: float                 # 执行耗时（秒）
    log_path: Path
    status: str                            # 状态：ok / failed / skipped / dry_run


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务开始时打印 simulation spec 与 fit spec，避免日志过于稀疏。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_dataset_name(dataset: str) -> str:
    """规范化数据集名称：去除文件名后缀（如 _sim_clean.joblib），返回纯数据集名。"""
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    # 依次尝试去除常见后缀
    for suffix in ("_sim_clean.joblib", "_clean.joblib", ".joblib", "_sim_clean", "_clean"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    """将逗号分隔的字符串解析为去空格后的非空值列表。"""
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    """解析 datasets 参数：将逗号分隔的字符串转换为规范化后的数据集名列表。"""
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    """解析有限选项列表参数，确保所有值均处于合法集合内。"""
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


def parse_biases(biases_text: str) -> tuple[str, ...]:
    """将 biases 字符串解析为元组：空或 "none" 返回空元组，否则按逗号拆分。"""
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    return tuple(part.strip() for part in text.split(",") if part.strip())


def _safe_log_stem_for_spec(joblib_path: str | Path, model_spec: dict) -> str:
    """根据 joblib 文件名和 model_spec 生成安全的日志文件前缀（替换路径分隔符）。"""
    dataset = _normalize_dataset_name(Path(joblib_path).name)
    return f"{dataset}__{model_spec_suffix(model_spec)}".replace("/", "_").replace("\\", "_")


def _metadata_path_from_simulation_path(joblib_path: str | Path) -> Path:
    """从仿真数据文件名推导其 metadata 文件路径。
    约定：仿真数据文件名为 <name>_sim_clean.joblib，metadata 文件名为 <name>_sim_metadata.joblib。"""
    path = Path(joblib_path)
    name = path.name
    if not name.endswith("_sim_clean.joblib"):
        raise ValueError(f"Simulation joblib must end with '_sim_clean.joblib': {path}")
    return path.with_name(name[: -len("_sim_clean.joblib")] + "_sim_metadata.joblib")


def _load_simulation_model_spec(joblib_path: str | Path) -> dict:
    """从仿真数据对应的 metadata 文件中加载模型规格（model_spec）。"""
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
    """在指定目录下递归搜索匹配数据集的仿真 joblib 文件，去重后返回。"""
    root = Path(simulation_data_dir)
    paths: list[Path] = []
    for dataset in datasets:
        name = _normalize_dataset_name(dataset)
        # 按 glob 模式匹配：任意子目录下 / <name>_sim_clean.joblib
        paths.extend(sorted(root.glob(f"**/{name}_sim_clean.joblib")))
    # 去重（保留首次出现的顺序）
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
    """生成输出文件名的前缀（去除 _clean 后缀并附加优化器名）。"""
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
    """根据任务参数计算预期的 exploration 和 choice 拟合结果文件路径。"""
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
    """构造用于调用拟合脚本的子进程命令行（以元组形式返回，适合 subprocess.run）。"""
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
        "1",                                  # 子进程中固定为单线程，避免嵌套并行
        "--sigma-prior-mode",
        str(sigma_prior_mode),
    )
    if sigma_prior_value is not None:
        command += ("--sigma-prior", str(float(sigma_prior_value)))
    return command


# ---------------------------------------------------------------------------
# 任务展开
# ---------------------------------------------------------------------------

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
    # 1. 发现所有匹配的仿真数据文件
    simulation_paths = discover_simulation_joblib_paths(datasets, simulation_data_dir)
    for joblib_path in simulation_paths:
        # 2. 读取仿真数据背后的真实 model_spec
        spec = _load_simulation_model_spec(joblib_path)
        # 3. 按命令行过滤仿真规格
        if spec["update_mode"] not in simulation_update_modes:
            continue
        if spec["normalization"] not in simulation_normalizations:
            continue
        # 4. 将仿真 biases 列表拼接为字符串
        sim_biases_text = ",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none"
        # 5. 对每种 sigma_prior_mode 展开拟合规格（支持 learn / fixed / both）
        for fit_spec in [
            fit_spec
            for sigma_mode in sigma_prior_modes
            for fit_spec in expand_sigma_prior_model_specs(
                spec,
                sigma_prior_mode=sigma_mode,
                sigma_prior_value=sigma_prior_value,
            )
        ]:
            # 6. 拼接拟合 biases 字符串
            fit_biases_text = (
                ",".join(fit_spec["enabled_biases"]) if fit_spec["enabled_biases"] else "none"
            )
            task_output_dir = Path(output_dir)
            # 7. 计算预期输出路径（用于检查任务是否已完成）
            exploration_path, choice_path = expected_output_paths(
                joblib_path,
                task_output_dir,
                optimizer,
                fit_spec,
            )
            # 8. 构造子进程命令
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
            # 9. 组装任务对象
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


# ---------------------------------------------------------------------------
# 任务执行
# ---------------------------------------------------------------------------

def task_outputs_exist(task: SimulationFitTask) -> bool:
    """检查任务的两个预期输出文件是否均已存在（用于 skip_existing 模式）。"""
    return task.expected_exploration_path.exists() and task.expected_choice_path.exists()


def default_max_workers(n_tasks: int) -> int:
    """计算默认的最大并行工作线程数：取 CPU 核数的一半，但不超过任务总数。"""
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _limited_env() -> dict[str, str]:
    """返回限制了底层库线程数的环境变量副本（避免子进程内线程竞争）。"""
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def run_task(task: SimulationFitTask) -> TaskResult:
    """执行单个拟合任务：创建日志目录 -> 打印启动信息 -> 启动子进程 -> 收集结果。"""
    # 确保日志目录存在
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # 打印任务启动信息，便于追踪并行执行进度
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
    # 打开日志文件，先写入命令行，然后启动子进程，stdout/stderr 合并写入日志
    with task.log_path.open("w", encoding="utf-8") as log_file:
        log_file.write("$ " + " ".join(shlex.quote(part) for part in task.command) + "\n\n")
        log_file.flush()
        completed = subprocess.run(
            task.command,
            cwd=PROJECT_ROOT,
            env=_limited_env(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,  # 不抛出异常，由调用方根据 returncode 判断失败
        )
    # 封装执行结果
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


# ---------------------------------------------------------------------------
# 结果汇总
# ---------------------------------------------------------------------------

def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    """将所有任务结果写入 CSV 汇总文件。"""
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
    """将汇总结果以制表符分隔的形式打印到 stdout。"""
    # 打印表头
    print(
        "dataset\tsim_update\tsim_norm\tsim_biases\tfit_update\tfit_norm\tfit_biases\t"
        "sigma_prior_mode\tsigma_prior_value\t"
        "status\treturncode\telapsed_seconds\tlog_path"
    )
    # 逐行打印每条结果
    for result in results:
        print(
            f"{result.dataset}\t{result.simulation_update_mode}\t{result.simulation_normalization}\t"
            f"{result.simulation_biases}\t{result.fit_update_mode}\t{result.fit_normalization}\t"
            f"{result.fit_biases}\t{result.sigma_prior_mode}\t{result.sigma_prior_value:.6f}\t{result.status}\t"
            f"{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )


# ---------------------------------------------------------------------------
# 网格执行主流程
# ---------------------------------------------------------------------------

def run_grid(
    tasks: list[SimulationFitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    """运行拟合网格：支持跳过已完成任务、dry-run 预览、并行执行，最后输出汇总。"""
    results: list[TaskResult] = []
    runnable: list[SimulationFitTask] = []

    # 遍历所有任务，根据 skip_existing / dry_run 分流
    for task in tasks:
        # 跳过已有输出文件的任务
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
        # dry-run 模式：仅打印命令，不实际执行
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
        # 正常执行：加入待运行队列
        runnable.append(task)

    # 并行执行所有待运行任务
    if runnable:
        # 确定工作线程数
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        # 使用线程池并发启动子进程，按完成顺序收集结果
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())

    # 按多级键排序，使输出结果有序且便于人工对比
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
    # 写入并打印汇总
    write_summary(results, summary_path)
    _print_summary(results)

    # 如果存在失败任务，打印失败详情并返回非零退出码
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


# ---------------------------------------------------------------------------
# 命令行参数解析
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    # 批处理只需要知道哪些 simulation 数据要处理，spec 从 metadata 自动读取。
    parser = argparse.ArgumentParser(description="Fit simulated datasets across model-family grids.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_DIR)
    # --simulation-update-modes / --update-modes / --update-mode 三者等效，统一存入 simulation_update_modes
    parser.add_argument(
        "--simulation-update-modes",
        "--update-modes",
        "--update-mode",
        dest="simulation_update_modes",
        type=str,
        default="single,init_sigma,separate",
        help="Comma-separated simulation update modes: single, init_sigma, or separate."
    )
    # --simulation-normalizations / --normalizations / --normalization 三者等效，统一存入 simulation_normalizations
    parser.add_argument(
        "--simulation-normalizations",
        "--normalizations",
        "--normalization",
        dest="simulation_normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
    )
    parser.add_argument("--fit-script", type=Path, default=PROJECT_ROOT / "scripts" / "descriptive" / "fit_subject_stages.py")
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
        default="fixed",
        help="Comma-separated fit sigma_prior modes: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=10,
        help="Fixed fit sigma_prior value used when sigma_prior_mode includes fixed.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    """主入口：解析参数 -> 展开任务 -> 运行网格 -> 返回退出码。"""
    parser = _build_parser()
    args = parser.parse_args()
    # 解析并校验命令行参数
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
        # 如果包含 fixed 或 both 模式但未提供 --sigma-prior，则报错
        if args.sigma_prior is None and any(mode in {"fixed", "both"} for mode in sigma_prior_modes):
            parser.error("--sigma-prior is required when sigma_prior_mode includes fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))

    # 展开拟合任务网格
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

    # 确定汇总 CSV 路径并运行网格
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
