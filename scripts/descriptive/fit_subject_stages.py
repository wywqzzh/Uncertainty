# ===========================================================================
# fit_subject_stages.py —— 单数据集分阶段拟合入口脚本
# ===========================================================================
# 功能概述：
#   1. 从预处理后的 .joblib 文件加载单个 subject 的 trial 数据，
#      按 exploration → (stopping) → choice 的顺序进行分阶段参数拟合。
#   2. 同时内置一个"网格批处理"模式：当传入多个 joblib 路径时，
#      会自动展开 update_mode × normalization × biases × sigma_prior 的组合网格，
#      并通过子进程并行执行每个组合的拟合任务。
#   3. 每个阶段的拟合结果（最优参数、对数似然值、中间 belief 轨迹等）
#      会以 joblib 格式保存到 outputs/ 下按模型规格命名的子目录中。
#
# 使用方式：
#   单数据集拟合（核心用法）：
#     python scripts/descriptive/fit_subject_stages.py --joblib-path data/xxx_clean.joblib ...
#   网格批处理（多数据集接入）：
#     python scripts/descriptive/fit_subject_stages.py --joblib-paths data/a.joblib,data/b.joblib ...
# ===========================================================================

from __future__ import annotations

import argparse
import csv
import shlex
import subprocess
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import types

import joblib
import numpy as np
import pandas as pd

# 让 scripts/ 下的脚本可以直接导入同级工作区中的 uncertainty 包。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from uncertainty.model.descriptive.fitting import (  # noqa: E402
    CHOICE_KEYS,
    OPTIMIZER_CHOICES,
    STOP_KEYS,
    compute_belief_trajectories,
    fit_choice,
    fit_exploration,
    fit_stopping,
    get_default_explore_params,
    get_explore_keys,
)
from uncertainty.model.primitives import extract_final_beliefs  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.model.descriptive.params import (  # noqa: E402
    expand_sigma_prior_model_specs,
    normalize_model_spec,
)
from uncertainty.outputs import fit_result_path, fit_result_stem  # noqa: E402
from uncertainty.data.trials import (  # noqa: E402
    counts_to_dict as _counts_to_dict,
    ensure_trial_uid_column as _ensure_trial_uid_column,
    fingerprint_trials,
    filter_dataframe as _filter_dataframe,
    load_subject_trials,
)

# ---------------------------------------------------------------------------
# 各阶段的默认参数：在用户未显式指定时作为拟合的初始猜测值（starting point）。
# ---------------------------------------------------------------------------

SCRIPT_DEFAULT_MODEL_SPEC = {
    "update_mode": "separate",
    "normalization": "stepwise_zscore",
    "enabled_biases": ("side", "switch", "class"),
    "sigma_prior_mode": "learn",
    "sigma_prior_value": 10.0,
}

# exploration 阶段的默认参数从 model_spec 推导得到
DEFAULT_EXPLORE_PARAMS = get_default_explore_params(SCRIPT_DEFAULT_MODEL_SPEC)
# stopping 阶段：theta_stop（终止阈值）、beta_s（温度/灵敏度）
DEFAULT_STOP_PARAMS = {
    "theta_stop": 1.5,
    "beta_s": 3.0,
}
# choice 阶段：beta_choice_v（价值权重）、beta_choice_u（不确定性权重）
DEFAULT_CHOICE_PARAMS = {
    "beta_choice_v": 1.0,
    "beta_choice_u": -0.5,
}
# 限制底层数值库的线程数，防止子进程并行时产生线程爆炸
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


# ===========================================================================
# 数据结构：用于网格批处理模式下的任务描述与结果记录
# ===========================================================================

# FitTask：描述一个待执行的拟合任务组合（joblib路径 + 模型规格）
@dataclass(frozen=True)
class FitTask:
    joblib_path: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    observation_mode: str
    observation_samples: int
    observation_seed: int
    fit_stopping: bool
    command: tuple[str, ...]
    expected_exploration_path: Path
    expected_stopping_path: Path | None
    expected_choice_path: Path


# TaskResult：记录单个拟合任务的执行结果（成功/失败、耗时等）
@dataclass(frozen=True)
class TaskResult:
    joblib_path: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    observation_mode: str
    observation_samples: int
    observation_seed: int
    fit_stopping: bool
    returncode: int
    elapsed_seconds: float
    status: str


# ===========================================================================
# 工具函数：路径处理、数据校验、元数据构建等
# ===========================================================================

def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务启动时先输出上下文，避免日志里只看到子进程结果。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _default_parallel_jobs() -> int:
    """Return a conservative default worker count for batch-parallel objectives."""
    cpu_total = os.cpu_count() or 1
    if cpu_total <= 1:
        return 1
    return 1


def _summarize_optimizer_runs(
    optimizer_runs: list[dict[str, object]],
    likelihood_count: int,
) -> dict[str, object]:
    """Summarize whether independent global runs rediscovered the best basin."""
    valid_runs = [row for row in optimizer_runs if bool(row.get("valid", False))]
    if not valid_runs:
        return {
            "n_valid": 0,
            "best_repeat_count": 0,
            "per_observation_tolerance": 1e-6,
            "stable": False,
        }
    best_negll = min(float(row["negll"]) for row in valid_runs)
    count = max(1, int(likelihood_count))
    absolute_tolerance = max(1e-3, count * 1e-6)
    best_repeat_count = sum(
        abs(float(row["negll"]) - best_negll) <= absolute_tolerance
        for row in valid_runs
    )
    selected = next((row for row in valid_runs if bool(row.get("selected", False))), None)
    return {
        "n_valid": len(valid_runs),
        "best_negll": best_negll,
        "selected_seed": None if selected is None else int(selected["seed"]),
        "best_repeat_count": int(best_repeat_count),
        "absolute_tolerance": float(absolute_tolerance),
        "per_observation_tolerance": 1e-6,
        "stable": bool(len(valid_runs) >= 3 and best_repeat_count >= 3),
    }


def _ensure_output_dir(output_dir: str | Path) -> Path:
    # 确保输出目录存在，不存在则递归创建
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _derive_pipeline_prefix(path: str | Path) -> str:
    # 从文件名中剥离 _clean 或 _merged 后缀，得到数据集前缀
    stem = Path(path).stem
    for suffix in ("_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _result_prefix(path: str | Path, optimizer: str) -> str:
    # 生成结果文件统一前缀，如 "Xixi_de_lbfgsb"
    return f"{_derive_pipeline_prefix(path)}_{str(optimizer).lower()}"


def _result_dir(base_output_dir: str | Path, model_spec: dict) -> Path:
    # 扁平输出结构下，模型规格写入文件名，不再创建模型规格子目录。
    return _ensure_output_dir(base_output_dir)


def _build_metadata(
    df: pd.DataFrame,
    trials: list[dict],
    joblib_path: str | Path,
    trial_filter: str,
    seed: int,
    n_restarts: int,
    l: float,
    model_spec: dict,
) -> dict[str, Any]:
    # 构建拟合任务的元数据字典，记录数据来源、trial数量、随机种子等关键信息
    return {
        "source_path": str(Path(joblib_path).resolve()),
        "n_trials": int(len(df)),
        "trial_filter": trial_filter,
        "seed": int(seed),
        "n_restarts": int(n_restarts),
        "l": float(l),
        "n_fixations": int(df["fixation_seq"].map(len).sum()),
        "trial_id_column": "trial_uid",
        "trial_fingerprint": fingerprint_trials(trials),
        "trial_error_counts": _counts_to_dict(df["trial_error"]),
        "condition_counts": _counts_to_dict(df["condition"]),
        "model_spec": normalize_model_spec(model_spec),
    }


def _validate_and_align_belief_payload(
    belief_payload: object,
    trials: list[dict],
    joblib_path: str | Path,
    trial_filter: str,
    model_spec: dict,
) -> list[dict]:
    """Validate belief provenance and align trajectories to current trial order."""
    if not isinstance(belief_payload, dict):
        raise TypeError("exploration belief 文件必须包含 dict payload。")
    belief_trajs = belief_payload.get("belief_trajs")
    saved_trial_ids = belief_payload.get("trial_ids")
    metadata = belief_payload.get("metadata")
    if not isinstance(belief_trajs, list):
        raise ValueError("exploration belief 中缺少合法的 belief_trajs 列表。")
    if not isinstance(saved_trial_ids, list):
        raise ValueError("exploration belief 中缺少合法的 trial_ids 列表。")
    if not isinstance(metadata, dict):
        raise ValueError("exploration belief 中缺少合法的 metadata。")
    if len(belief_trajs) != len(saved_trial_ids):
        raise ValueError("belief_trajs 与 trial_ids 长度不一致。")

    current_trial_ids = [int(trial["trial_id"]) for trial in trials]
    normalized_saved_ids = [int(trial_id) for trial_id in saved_trial_ids]
    if len(set(current_trial_ids)) != len(current_trial_ids):
        raise ValueError("当前数据中的 trial_id 必须唯一。")
    if len(set(normalized_saved_ids)) != len(normalized_saved_ids):
        raise ValueError("exploration belief 中的 trial_id 必须唯一。")
    if set(current_trial_ids) != set(normalized_saved_ids):
        missing = sorted(set(current_trial_ids).difference(normalized_saved_ids))
        extra = sorted(set(normalized_saved_ids).difference(current_trial_ids))
        raise ValueError(
            f"exploration belief 的 trial_id 集合不匹配；missing={missing}, extra={extra}。"
        )

    expected_source = str(Path(joblib_path).resolve())
    if metadata.get("source_path") != expected_source:
        raise ValueError("exploration belief 与当前数据文件来源不一致。")
    if metadata.get("trial_filter") != trial_filter:
        raise ValueError("exploration belief 与当前 trial_filter 不一致。")
    if int(metadata.get("n_trials", -1)) != len(trials):
        raise ValueError("exploration belief 与当前 trial 数量不一致。")
    if (
        metadata.get("model_spec") is None
        or normalize_model_spec(metadata["model_spec"]) != normalize_model_spec(model_spec)
    ):
        raise ValueError("exploration belief 与当前 model_spec 不一致。")
    expected_fingerprint = fingerprint_trials(trials)
    if metadata.get("trial_fingerprint") != expected_fingerprint:
        raise ValueError("exploration belief 的 trial 内容指纹与当前数据不一致。")

    belief_by_id: dict[int, dict] = {}
    for saved_trial_id, traj in zip(normalized_saved_ids, belief_trajs, strict=True):
        if not isinstance(traj, dict):
            raise ValueError("belief_trajs 中的每个轨迹都必须是 dict。")
        if int(traj.get("trial_id", -1)) != saved_trial_id:
            raise ValueError("belief trajectory 的 trial_id 与 payload trial_ids 不一致。")
        belief_by_id[saved_trial_id] = traj
    return [belief_by_id[trial_id] for trial_id in current_trial_ids]


def _extract_final_beliefs(trials: list[dict], belief_trajs: list[dict]) -> list[dict]:
    # 保留脚本内旧入口；实现迁移到 model.belief 以便规划层复用。
    return extract_final_beliefs(trials, belief_trajs)


def _mean_ll_per_fixation(stage_result: dict[str, Any]) -> float:
    """Return average log-likelihood per exploration fixation."""
    n_fixations = int(stage_result["metadata"]["n_fixations"])
    if n_fixations <= 0:
        raise ValueError(f"n_fixations must be positive, got {n_fixations}.")
    return float(stage_result["ll"]) / float(n_fixations)


# ===========================================================================
# 命令行参数解析辅助函数
# ===========================================================================

def parse_biases(biases_text: str) -> tuple[str, ...]:
    """Parse comma-separated side/switch/class specification."""
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def parse_csv_values(value: str, label: str) -> list[str]:
    # 将逗号分隔的字符串解析为列表，并确保至少有一个有效值
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    # 解析并验证逗号分隔的选项列表，确保所有值都在合法范围内
    values = parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def parse_bias_specs(value: str) -> list[str]:
    # 用分号 ";" 分隔多组 bias 组合（网格模式中每种 bias 组合作为一行）
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_joblib_paths(value: str | Path) -> list[Path]:
    # 解析逗号分隔的 joblib 路径列表，支持 ~ 展开
    raw = str(value)
    return [Path(item).expanduser() for item in parse_csv_values(raw, "joblib_path")]


def _safe_joblib_stem(path: str | Path) -> str:
    # 将文件路径中的斜杠替换为下划线，作为安全的文件名前缀
    return Path(path).stem.replace("/", "_").replace("\\", "_")


# ===========================================================================
# 输出路径与子进程命令构造（网格批处理模式）
# ===========================================================================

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
    # 根据模型规格生成期望的 exploration 和 choice 结果输出路径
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
    return (
        fit_result_path(output_dir, joblib_path, optimizer, spec, "exploration_params"),
        fit_result_path(output_dir, joblib_path, optimizer, spec, "choice_params"),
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
    # stopping 结果与 exploration/choice 使用同一模型规格目录。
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
    return fit_result_path(output_dir, joblib_path, optimizer, spec, "stopping_params")


def build_fit_command(
    script_path: str | Path,
    joblib_path: str | Path,
    output_dir: str | Path,
    trial_filter: str,
    n_restarts: int,
    seed: int,
    l: float,
    backend: str,
    optimizer: str,
    biases: str,
    update_mode: str,
    normalization: str,
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
    verbose: bool,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
    fit_stopping: bool = False,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
) -> tuple[str, ...]:
    # 构造对本脚本自身的子进程调用命令（网格模式下每个任务启动一个子进程）
    command = [
        sys.executable,
        str(Path(script_path)),
        "--joblib-path",
        str(Path(joblib_path)),
        "--output-dir",
        str(Path(output_dir)),
        "--trial-filter",
        str(trial_filter),
        "--n-restarts",
        str(int(n_restarts)),
        "--n-global-restarts",
        str(int(n_global_restarts)),
        "--global-restart-workers",
        str(int(global_restart_workers)),
        "--seed",
        str(int(seed)),
        "--l",
        str(float(l)),
        "--backend",
        str(backend),
        "--optimizer",
        str(optimizer),
        "--n-jobs",
        "1",
        "--update-mode",
        str(update_mode),
        "--normalization",
        str(normalization),
        "--biases",
        str(biases),
        "--sigma-prior-mode",
        str(sigma_prior_mode),
        "--observation-mode",
        str(observation_mode),
        "--observation-samples",
        str(int(observation_samples)),
        "--observation-seed",
        str(int(observation_seed)),
    ]
    if sigma_prior_value is not None:
        command.extend(["--sigma-prior", str(float(sigma_prior_value))])
    if fit_stopping:
        command.append("--fit-stopping")
    if verbose:
        command.append("--verbose")
    return tuple(command)


def _limited_env() -> dict[str, str]:
    # 构造限制了底层线程数的环境变量，避免子进程并行时线程爆炸
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


def default_max_workers(n_tasks: int) -> int:
    # 默认并行 worker 数：任务数与 CPU 核数之半取较小值，且至少为 1
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


# ===========================================================================
# 网格展开：将模型族参数（update_mode × normalization × biases × sigma_prior）
# 所有组合展开为 FitTask 列表
# ===========================================================================

def expand_tasks(
    joblib_paths: list[Path],
    output_dir: str | Path,
    trial_filter: str,
    n_restarts: int,
    seed: int,
    l: float,
    backend: str,
    optimizer: str,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    sigma_prior_modes: list[str],
    sigma_prior_value: float | None,
    verbose: bool,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
    fit_stopping: bool = False,
    script_path: str | Path | None = None,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
) -> list[FitTask]:
    # 对每个 joblib 路径，展开 update_mode × normalization × biases × sigma_prior 的全部组合
    script = Path(script_path) if script_path is not None else Path(__file__)
    tasks: list[FitTask] = []
    for path in joblib_paths:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": parse_biases(biases),
                        "observation_mode": observation_mode,
                        "observation_samples": observation_samples,
                        "observation_seed": observation_seed,
                    }
                    # sigma_prior 的展开由 expand_sigma_prior_model_specs 负责
                    # （当 mode=both 时会生成 learn 和 fixed 两个子规格）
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
                        exploration_path, choice_path = expected_output_paths(
                            path,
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
                                path,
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
                        tasks.append(
                            FitTask(
                                joblib_path=Path(path),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
                                observation_mode=observation_mode,
                                observation_samples=int(observation_samples),
                                observation_seed=int(observation_seed),
                                fit_stopping=bool(fit_stopping),
                                command=build_fit_command(
                                    script,
                                    path,
                                    output_dir,
                                    trial_filter,
                                    n_restarts,
                                    seed,
                                    l,
                                    backend,
                                    optimizer,
                                    biases,
                                    update_mode,
                                    normalization,
                                    sigma_mode,
                                    sigma_value,
                                    verbose,
                                    observation_mode,
                                    observation_samples,
                                    observation_seed,
                                    fit_stopping=bool(fit_stopping),
                                    n_global_restarts=n_global_restarts,
                                    global_restart_workers=global_restart_workers,
                                ),
                                expected_exploration_path=exploration_path,
                                expected_stopping_path=stopping_path,
                                expected_choice_path=choice_path,
                            )
                        )
    return tasks


# ===========================================================================
# 网格执行：任务检查、单任务运行、结果汇总
# ===========================================================================

def task_outputs_exist(task: FitTask) -> bool:
    # 检查 exploration 和 choice 的结果文件是否均已存在（用于 skip_existing 模式）
    required = [
        task.expected_exploration_path,
        task.expected_choice_path,
    ]
    if task.fit_stopping:
        if task.expected_stopping_path is None:
            raise ValueError("fit_stopping=True requires expected_stopping_path.")
        required.append(task.expected_stopping_path)
    return all(path.exists() for path in required)


def run_task(task: FitTask) -> TaskResult:
    # 通过子进程执行单个拟合任务，stdout/stderr 直接输出到终端。
    start = time.perf_counter()
    _print_task_start(
        "fit-grid",
        joblib_path=task.joblib_path,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
        fit_stopping=task.fit_stopping,
    )
    completed = subprocess.run(
        task.command,
        cwd=PROJECT_ROOT,
        env=_limited_env(),
        check=False,
    )
    return TaskResult(
        joblib_path=task.joblib_path,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
        fit_stopping=task.fit_stopping,
        returncode=int(completed.returncode),
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok" if completed.returncode == 0 else "failed",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    # 将全部拟合任务的执行结果写入 CSV 汇总文件
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "joblib_path",
                "update_mode",
                "normalization",
                "biases",
                "sigma_prior_mode",
                "sigma_prior_value",
                "observation_mode",
                "observation_samples",
                "observation_seed",
                "status",
                "returncode",
                "elapsed_seconds",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "joblib_path": str(result.joblib_path),
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
                    "biases": result.biases,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "observation_mode": result.observation_mode,
                    "observation_samples": result.observation_samples,
                    "observation_seed": result.observation_seed,
                    "status": result.status,
                    "returncode": result.returncode,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                }
            )
    return path


def run_grid(
    tasks: list[FitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path | None,
) -> int:
    # 网格批处理主函数：
    #   - dry_run 模式只打印命令不执行
    #   - skip_existing 跳过已有结果的任务
    #   - 其余任务通过线程池并行执行
    results: list[TaskResult] = []
    runnable: list[FitTask] = []
    for task in tasks:
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    joblib_path=task.joblib_path,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    observation_mode=task.observation_mode,
                    observation_samples=task.observation_samples,
                    observation_seed=task.observation_seed,
                    fit_stopping=task.fit_stopping,
                    returncode=0,
                    elapsed_seconds=0.0,
                    status="skipped",
                )
            )
            continue
        if dry_run:
            print(" ".join(shlex.quote(part) for part in task.command))
            results.append(
                TaskResult(
                    joblib_path=task.joblib_path,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    observation_mode=task.observation_mode,
                    observation_samples=task.observation_samples,
                    observation_seed=task.observation_seed,
                    fit_stopping=task.fit_stopping,
                    returncode=0,
                    elapsed_seconds=0.0,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)

    if runnable:
        # 确定并行 worker 数并启动线程池执行
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())

    # 按数据集、模型规格排序后输出汇总
    results.sort(
        key=lambda item: (
            str(item.joblib_path),
            item.update_mode,
            item.normalization,
            item.biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
            item.observation_mode,
            item.observation_samples,
            item.observation_seed,
            item.fit_stopping,
        )
    )
    if summary_path is not None:
        write_summary(results, summary_path)
    print(
        "joblib_path\tupdate_mode\tnormalization\tbiases\t"
        "sigma_prior_mode\tsigma_prior_value\tobservation_mode\tobservation_samples\t"
        "observation_seed\tfit_stopping\tstatus\treturncode\telapsed_seconds"
    )
    for result in results:
        print(
            f"{result.joblib_path}\t{result.update_mode}\t{result.normalization}\t"
            f"{result.biases}\t"
            f"{result.sigma_prior_mode}\t{result.sigma_prior_value:.6f}\t"
            f"{result.observation_mode}\t{result.observation_samples}\t{result.observation_seed}\t"
            f"{int(bool(result.fit_stopping))}\t"
            f"{result.status}\t{result.returncode}\t{result.elapsed_seconds:.3f}"
        )
    failed = [result for result in results if result.returncode != 0]
    if failed:
        print("\nFailed tasks:")
        for result in failed:
            print(
                f"{result.joblib_path} {result.update_mode} {result.normalization} "
                f"biases={result.biases} sigma_prior={result.sigma_prior_mode}:{result.sigma_prior_value} "
                f"observation={result.observation_mode}:n{result.observation_samples}:seed{result.observation_seed}"
            )
        return 1
    return 0


# ===========================================================================
# 分阶段拟合：exploration / stopping / choice
# ===========================================================================

def fit_exploration_stage(
    joblib_path: str | Path,
    output_dir: str | Path,
    init_explore_params: dict[str, float],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    l: float = 1.0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
) -> dict[str, Any]:
    """拟合 exploration 阶段，并保存参数与完整/最终 belief。"""
    if float(l) != 1.0:
        raise ValueError(f"Exploration geometry scale is fixed at l=1.0, got {l}.")
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()

    # 加载数据、构建几何、准备参数
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
    metadata = _build_metadata(df, trials, joblib_path, trial_filter, seed, n_restarts, l, spec)
    geom = build_geometry(l=l)
    explore_keys = get_explore_keys(spec)
    params = {key: float(init_explore_params[key]) for key in explore_keys}
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)
    metadata["n_global_restarts"] = int(n_global_restarts)
    metadata["global_restart_workers"] = int(global_restart_workers)

    print(
        f"[exploration] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts} "
        f"n_global_restarts={n_global_restarts} "
        f"global_restart_workers={global_restart_workers} model_spec={spec}"
    )

    # 执行 exploration 拟合（多次重启取最优）
    optimizer_runs: list[dict[str, object]] = []
    best_params, best_ll = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=params,
        model_spec=spec,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        n_global_restarts=n_global_restarts,
        global_restart_workers=global_restart_workers,
        optimizer_diagnostics=optimizer_runs,
    )
    # 用最优参数重新计算所有 trial 的 belief 轨迹
    belief_trajs = compute_belief_trajectories(
        best_params,
        trials,
        geom,
        model_spec=spec,
    )
    final_beliefs = _extract_final_beliefs(trials, belief_trajs)
    elapsed_seconds = float(time.perf_counter() - stage_start)

    output_path = _result_dir(output_dir, spec)
    output_prefix = fit_result_stem(joblib_path, optimizer, spec)
    param_payload = {
        "stage": "exploration",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "optimizer_runs": optimizer_runs,
        "optimizer_param_keys": explore_keys,
        "optimizer_summary": _summarize_optimizer_runs(
            optimizer_runs,
            metadata["n_fixations"],
        ),
    }
    belief_payload = {
        "belief_trajs": belief_trajs,
        "final_beliefs": final_beliefs,
        "trial_ids": [int(trial["trial_id"]) for trial in trials],
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
    }

    # 保存拟合参数和 belief 轨迹到 .joblib 文件
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(param_payload, output_path / f"{output_prefix}__exploration_params.joblib", compress=3)
    joblib.dump(belief_payload, output_path / f"{output_prefix}__exploration_belief.joblib", compress=3)
    print(f"[exploration] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return param_payload


def fit_stopping_stage(
    joblib_path: str | Path,
    output_dir: str | Path,
    init_stop_params: dict[str, float],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    belief_path: str | Path | None = None,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
) -> dict[str, Any]:
    """在 exploration 保存的 belief 上拟合 stopping 阶段。"""
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)

    output_path = _result_dir(output_dir, spec)
    output_prefix = fit_result_stem(joblib_path, optimizer, spec)

    # 加载 exploration 阶段保存的 belief 轨迹
    belief_file = (
        Path(belief_path)
        if belief_path is not None
        else output_path / f"{output_prefix}__exploration_belief.joblib"
    )
    if not belief_file.exists():
        raise FileNotFoundError(f"找不到 exploration belief 文件: {belief_file}")

    belief_payload = joblib.load(belief_file)
    belief_trajs = _validate_and_align_belief_payload(
        belief_payload,
        trials,
        joblib_path,
        trial_filter,
        spec,
    )

    metadata = _build_metadata(
        df,
        trials,
        joblib_path,
        trial_filter,
        seed,
        n_restarts,
        l=1.0,
        model_spec=spec,
    )
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)
    metadata["n_global_restarts"] = int(n_global_restarts)
    metadata["global_restart_workers"] = int(global_restart_workers)

    print(
        f"[stopping] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts} "
        f"n_global_restarts={n_global_restarts} "
        f"global_restart_workers={global_restart_workers} model_spec={spec}"
    )

    # 执行 stopping 阶段拟合
    params = {key: float(init_stop_params[key]) for key in STOP_KEYS}
    optimizer_runs: list[dict[str, object]] = []
    best_params, best_ll = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=params,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        n_global_restarts=n_global_restarts,
        global_restart_workers=global_restart_workers,
        optimizer_diagnostics=optimizer_runs,
    )
    elapsed_seconds = float(time.perf_counter() - stage_start)

    payload = {
        "stage": "stopping",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "optimizer_runs": optimizer_runs,
        "optimizer_param_keys": list(STOP_KEYS),
        "optimizer_summary": _summarize_optimizer_runs(
            optimizer_runs,
            metadata["n_trials"],
        ),
    }
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_path / f"{output_prefix}__stopping_params.joblib", compress=3)
    print(f"[stopping] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return payload


def fit_choice_stage(
    joblib_path: str | Path,
    output_dir: str | Path,
    init_choice_params: dict[str, float],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    belief_path: str | Path | None = None,
    l: float = 1.0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
) -> dict[str, Any]:
    """在 exploration 保存的终止 belief 上拟合 choice 阶段。"""
    if float(l) != 1.0:
        raise ValueError(f"Geometry scale is fixed at l=1.0, got {l}.")
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()

    # 加载原始 trial 数据和几何
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
    metadata = _build_metadata(df, trials, joblib_path, trial_filter, seed, n_restarts, l, spec)
    geom = build_geometry(l=l)
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)
    metadata["n_global_restarts"] = int(n_global_restarts)
    metadata["global_restart_workers"] = int(global_restart_workers)

    print(
        f"[choice] start optimizer={optimizer} backend={backend} n_jobs={n_jobs} "
        f"n_trials={metadata['n_trials']} n_restarts={n_restarts} "
        f"n_global_restarts={n_global_restarts} "
        f"global_restart_workers={global_restart_workers} model_spec={spec}"
    )

    # 加载 exploration 阶段保存的 belief 轨迹
    output_path = _result_dir(output_dir, spec)
    output_prefix = fit_result_stem(joblib_path, optimizer, spec)
    belief_file = (
        Path(belief_path)
        if belief_path is not None
        else output_path / f"{output_prefix}__exploration_belief.joblib"
    )
    if not belief_file.exists():
        raise FileNotFoundError(f"找不到 exploration belief 文件: {belief_file}")

    belief_payload = joblib.load(belief_file)
    belief_trajs = _validate_and_align_belief_payload(
        belief_payload,
        trials,
        joblib_path,
        trial_filter,
        spec,
    )

    # 执行 choice 阶段拟合
    params = {key: float(init_choice_params[key]) for key in CHOICE_KEYS}
    optimizer_runs: list[dict[str, object]] = []
    best_params, best_ll = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=params,
        model_spec=spec,
        n_restarts=n_restarts,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        n_global_restarts=n_global_restarts,
        global_restart_workers=global_restart_workers,
        optimizer_diagnostics=optimizer_runs,
    )
    elapsed_seconds = float(time.perf_counter() - stage_start)
    payload = {
        "stage": "choice",
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "optimizer_runs": optimizer_runs,
        "optimizer_param_keys": list(CHOICE_KEYS),
        "optimizer_summary": _summarize_optimizer_runs(
            optimizer_runs,
            metadata["n_trials"],
        ),
    }
    output_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, output_path / f"{output_prefix}__choice_params.joblib", compress=3)
    print(f"[choice] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return payload


# ===========================================================================
# 命令行参数解析与主入口
# ===========================================================================

def _build_parser() -> argparse.ArgumentParser:
    # 构建命令行参数解析器，同时兼容单 subject 直跑和多 joblib 网格批处理
    default_n_jobs = _default_parallel_jobs()
    parser = argparse.ArgumentParser(description="Single-subject staged fitting entry point.")
    parser.add_argument(
        "--joblib-path",
        "--joblib-paths",
        dest="joblib_paths",
        type=str,
        default=str(PROJECT_ROOT / "data" / "Xixi_clean.joblib"),
        help=(
            "One joblib path, or comma-separated joblib paths for grid execution."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "descriptive_fit",
        help="Directory for fitted parameter and belief outputs.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        # 当前默认保留 trial_error=0/6；correct_only 仅用于显式的 error=0 子集分析。
        help="all keeps all trial_error codes (current default); correct_only keeps trial_error=0.",
    )
    parser.add_argument(
        "--n-restarts",
        type=int,
        default=3,
        help="Number of random restarts for optimizer='lbfgsb'.",
    )
    parser.add_argument(
        "--n-global-restarts",
        type=int,
        default=10,
        help="Independent DE or DE+L-BFGS-B global runs; the best valid NLL is retained.",
    )
    parser.add_argument(
        "--global-restart-workers",
        type=int,
        default=10,
        help="Parallel workers used across independent global optimizer runs.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--l",
        type=float,
        default=1.0,
        help="Geometry scale; fixed to 1.0 in the current model.",
    )
    parser.add_argument(
        "--backend",
        choices=("numba",),
        default="numba",
        help="Objective backend.",
    )
    parser.add_argument(
        "--optimizer",
        choices=OPTIMIZER_CHOICES,
        default="de_lbfgsb",
        help="Optimizer used by the fitting stages.(lbfgsb, de, de_lbfgsb, cmaes)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=default_n_jobs,
        help=f"Parallel worker count for batched objectives; default {default_n_jobs}.",
    )
    parser.add_argument(
        "--update-mode",
        type=str,
        default="single",
        help="Exploration update parameterization.",
    )
    parser.add_argument(
        "--normalization",
        type=str,
        default="raw",
        help="Normalization used for continuous regressors.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="side,switch,class",
        help="Comma-separated subset of side,switch,class, or 'none'.",
    )
    parser.add_argument(
        "--sigma-prior-mode",
        choices=("learn", "fixed", "both"),
        default="learn",
        help="Whether to learn sigma_prior, fix it, or run both settings.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=None,
        help="Fixed sigma_prior value used when sigma_prior_mode includes 'fixed'.",
    )
    parser.add_argument(
        "--observation-mode",
        choices=("expected", "sampled_mean"),
        default="expected",
        help=(
            "Belief-update observation replay mode. expected keeps the historical "
            "obs=r deterministic update; sampled_mean uses the mean of noisy "
            "observations for each fixation."
        ),
    )
    parser.add_argument(
        "--observation-samples",
        type=int,
        default=1,
        help="Number of noisy observations averaged per fixation when observation-mode=sampled_mean.",
    )
    parser.add_argument(
        "--observation-seed",
        type=int,
        default=None,
        help="Seed for sampled_mean common random numbers; defaults to --seed.",
    )
    parser.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to print optimizer progress.",
    )
    parser.add_argument(
        "--fit-stopping",
        action="store_true",
        help="Also fit the stopping stage between exploration and choice.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    # 主入口：解析参数后判断是单任务直跑还是进入网格批处理模式
    parser = _build_parser()
    args = parser.parse_args()
    try:
        joblib_paths = parse_joblib_paths(args.joblib_paths)
        update_modes = parse_choice_values(
            args.update_mode,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = parse_choice_values(
            args.normalization,
            ("raw", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = parse_bias_specs(args.biases)
        sigma_prior_modes = parse_choice_values(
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
        if int(args.n_global_restarts) < 1:
            parser.error("--n-global-restarts must be >= 1.")
        if int(args.global_restart_workers) < 1:
            parser.error("--global-restart-workers must be >= 1.")
        observation_seed = int(args.seed if args.observation_seed is None else args.observation_seed)
        if observation_seed < 0:
            parser.error("--observation-seed must be non-negative.")
    except ValueError as exc:
        parser.error(str(exc))

    # 展开所有任务的参数组合网格
    tasks = expand_tasks(
        joblib_paths=joblib_paths,
        output_dir=args.output_dir,
        trial_filter=args.trial_filter,
        n_restarts=args.n_restarts,
        seed=args.seed,
        l=args.l,
        backend=args.backend,
        optimizer=args.optimizer,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        sigma_prior_modes=sigma_prior_modes,
        sigma_prior_value=sigma_prior_value,
        verbose=bool(args.verbose),
        observation_mode=args.observation_mode,
        observation_samples=observation_samples,
        observation_seed=observation_seed,
        fit_stopping=bool(args.fit_stopping),
        n_global_restarts=int(args.n_global_restarts),
        global_restart_workers=int(args.global_restart_workers),
    )
    summary_path = args.summary_path

    # 如果任务数 > 1 或启用了 dry_run，进入网格批处理模式
    if len(tasks) != 1 or args.dry_run:
        return run_grid(
            tasks=tasks,
            max_workers=args.max_workers,
            dry_run=bool(args.dry_run),
            skip_existing=False,
            summary_path=summary_path,
        )

    # ---------- 以下是单任务直跑路径 ----------
    task = tasks[0]
    total_start = time.perf_counter()

    # 生成当前任务的模型规格
    model_spec = normalize_model_spec(
        {
            "update_mode": task.update_mode,
            "normalization": task.normalization,
            "enabled_biases": parse_biases(task.biases),
            "sigma_prior_mode": task.sigma_prior_mode,
            "sigma_prior_value": task.sigma_prior_value,
            "observation_mode": task.observation_mode,
            "observation_samples": task.observation_samples,
            "observation_seed": task.observation_seed,
        }
    )

    print(
        f"[config] optimizer={args.optimizer} backend={args.backend} "
        f"n_jobs={args.n_jobs} verbose={args.verbose} "
        f"trial_filter={args.trial_filter} n_restarts={args.n_restarts} "
        f"n_global_restarts={args.n_global_restarts} "
        f"global_restart_workers={args.global_restart_workers} "
        f"seed={args.seed} l={args.l} model_spec={model_spec}"
    )

    # 阶段一：exploration 拟合
    default_explore_params = get_default_explore_params(model_spec)
    exploration_result = fit_exploration_stage(
        joblib_path=task.joblib_path,
        output_dir=args.output_dir,
        init_explore_params=default_explore_params,
        n_restarts=args.n_restarts,
        seed=args.seed,
        trial_filter=args.trial_filter,
        l=args.l,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
        model_spec=model_spec,
        n_global_restarts=args.n_global_restarts,
        global_restart_workers=args.global_restart_workers,
    )
    print("Exploration total LL:", exploration_result["ll"])
    print("Exploration mean LL per fixation:", _mean_ll_per_fixation(exploration_result))
    print("Exploration elapsed_seconds:", exploration_result["elapsed_seconds"])

    # 可选阶段：stopping 拟合（基于 exploration 产生的 belief）
    if args.fit_stopping:
        stopping_result = fit_stopping_stage(
            joblib_path=task.joblib_path,
            output_dir=args.output_dir,
            init_stop_params=DEFAULT_STOP_PARAMS,
            n_restarts=args.n_restarts,
            seed=args.seed,
            trial_filter=args.trial_filter,
            belief_path=None,
            verbose=args.verbose,
            optimizer=args.optimizer,
            backend=args.backend,
            n_jobs=args.n_jobs,
            model_spec=model_spec,
            n_global_restarts=args.n_global_restarts,
            global_restart_workers=args.global_restart_workers,
        )
        print("Stopping total LL:", stopping_result["ll"])
        print("Stopping elapsed_seconds:", stopping_result["elapsed_seconds"])

    # 阶段二/三：choice 拟合（基于 exploration 产生的 belief）
    choice_result = fit_choice_stage(
        joblib_path=task.joblib_path,
        output_dir=args.output_dir,
        init_choice_params=DEFAULT_CHOICE_PARAMS,
        n_restarts=args.n_restarts,
        seed=args.seed,
        trial_filter=args.trial_filter,
        belief_path=None,
        l=args.l,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
        model_spec=model_spec,
        n_global_restarts=args.n_global_restarts,
        global_restart_workers=args.global_restart_workers,
    )
    print("Choice total LL:", choice_result["ll"])
    total_elapsed = float(time.perf_counter() - total_start)
    print("Total elapsed_seconds:", total_elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
