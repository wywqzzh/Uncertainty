# ===========================================================================
# fit_subject_stages.py —— 单数据集分阶段拟合入口脚本
# ===========================================================================
# 功能概述：
#   1. 从预处理后的 .joblib 文件加载单个 subject 的 trial 数据，
#      按 exploration → (stopping) → choice 的顺序进行分阶段参数拟合。
#   2. 同时内置一个"网格批处理"模式：当传入多个 joblib 路径时，
#      会自动展开 update_mode × normalization × biases × sigma_prior 的组合网格，
#      并通过子进程并行执行每个组合的拟合任务。
#   3. 每个独立拟合任务只写一个 joblib，包含全部阶段参数与 belief。
#
# 使用方式：
#   单数据集拟合（核心用法）：
#     python scripts/descriptive/fit_subject_stages.py --joblib-path data/processed/xxx_clean.joblib ...
#   网格批处理（多数据集接入）：
#     python scripts/descriptive/fit_subject_stages.py --joblib-paths data/processed/a.joblib,data/processed/b.joblib ...
# ===========================================================================

from __future__ import annotations

import argparse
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
    CONFIDENCE_KERNEL_NAME,
    CONFIDENCE_TRIAL_BATCH_SIZE,
    MVN_CONFIDENCE_KERNEL_NAME,
    OPTIMIZER_CHOICES,
    PAIRWISE_CONFIDENCE_KERNEL_NAME,
    QMC_DIFF_CONFIDENCE_KERNEL_NAME,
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
    exploration_optimizer_bounds,
    normalize_model_spec,
)
from uncertainty.outputs import (  # noqa: E402
    DESCRIPTIVE_FIT_SCHEMA_VERSION,
    atomic_dump_fit_result,
    fit_result_is_complete,
    fit_result_path,
    load_fit_result,
)
from uncertainty.paths import DESCRIPTIVE_OUTPUT_DIR, processed_data_path  # noqa: E402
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
    "normalization": "raw",
    "enabled_biases": ("side", "switch", "class"),
    "sigma_prior_mode": "fixed",
    "sigma_prior_value": 5.0,
    "observation_mode": "sampled_mean",
    "observation_samples": 1,
    "observation_seed": 1234,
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
    forgetting: bool
    fixed_beta_u: float | None
    exploration_policy: str
    lookahead_objective: str
    lookahead_confidence_method: str
    lookahead_confidence_samples: int
    lookahead_confidence_seed: int
    lookahead_quadrature_order: int
    command: tuple[str, ...]
    expected_result_path: Path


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
    normalized_spec = normalize_model_spec(model_spec)
    prediction_offset = 1 if normalized_spec["first_fixation_mode"] == "condition" else 0
    fixation_lengths = df["fixation_seq"].map(len)
    return {
        "source_path": str(Path(joblib_path).resolve()),
        "n_trials": int(len(df)),
        "trial_filter": trial_filter,
        "seed": int(seed),
        "n_restarts": int(n_restarts),
        "l": float(l),
        "n_fixations": int(df["fixation_seq"].map(len).sum()),
        "n_exploration_predictions": int(
            fixation_lengths.map(lambda length: max(int(length) - prediction_offset, 0)).sum()
        ),
        "trial_id_column": "trial_uid",
        "trial_fingerprint": fingerprint_trials(trials),
        "trial_error_counts": _counts_to_dict(df["trial_error"]),
        "condition_counts": _counts_to_dict(df["condition"]),
        "model_spec": normalized_spec,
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
    metadata = stage_result["metadata"]
    n_predictions = int(
        metadata.get("n_exploration_predictions", metadata["n_fixations"])
    )
    if n_predictions <= 0:
        raise ValueError(f"n_exploration_predictions must be positive, got {n_predictions}.")
    return float(stage_result["ll"]) / float(n_predictions)


def build_fit_result(
    exploration_result: dict[str, Any],
    *,
    optimizer: str,
    backend: str,
    n_jobs: int,
    n_restarts: int,
    n_global_restarts: int,
    global_restart_workers: int,
    seed: int,
    l: float,
    stopping_result: dict[str, Any] | None = None,
    choice_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine all fit stages into the one persistent result schema."""
    metadata = dict(exploration_result["metadata"])
    metadata.setdefault("n_exploration_predictions", int(metadata["n_fixations"]))
    exploration = {
        key: value
        for key, value in exploration_result.items()
        if key != "metadata"
    }
    dataset_keys = (
        "source_path",
        "n_trials",
        "trial_filter",
        "n_fixations",
        "n_exploration_predictions",
        "trial_id_column",
        "trial_fingerprint",
        "trial_error_counts",
        "condition_counts",
    )
    run = {
        "model_spec": normalize_model_spec(metadata["model_spec"]),
        "optimizer": str(optimizer),
        "backend": str(backend),
        "seed": int(seed),
        "n_jobs": int(n_jobs),
        "n_restarts": int(n_restarts),
        "n_global_restarts": int(n_global_restarts),
        "global_restart_workers": int(global_restart_workers),
        "l": float(l),
    }
    for key in ("confidence_kernel", "confidence_trial_batch_size"):
        if key in metadata:
            run[key] = metadata[key]
    return {
        "schema_version": DESCRIPTIVE_FIT_SCHEMA_VERSION,
        "status": "complete" if choice_result is not None else "exploration_complete",
        "dataset": {key: metadata[key] for key in dataset_keys},
        "run": run,
        "exploration": exploration,
        "stopping": stopping_result,
        "choice": choice_result,
    }


# ===========================================================================
# 命令行参数解析辅助函数
# ===========================================================================

def parse_biases(biases_text: str) -> tuple[str, ...]:
    """Parse comma-separated side/switch/class/tree specification."""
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

def expected_output_path(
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
    fit_seed: int = 0,
    forgetting: bool = False,
    fixed_beta_u: float | None = None,
    exploration_policy: str = "direct",
    lookahead_objective: str = "expected_reward",
    lookahead_confidence_method: str = "sobol",
    lookahead_confidence_samples: int = 64,
    lookahead_confidence_seed: int = 20260719,
    lookahead_quadrature_order: int = 5,
) -> Path:
    """Return the one expected result path for a fitting task."""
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
            "forgetting": bool(forgetting),
            "fixed_beta_u": fixed_beta_u,
            "exploration_policy": exploration_policy,
            "lookahead_objective": lookahead_objective,
            "lookahead_confidence_method": lookahead_confidence_method,
            "lookahead_confidence_samples": lookahead_confidence_samples,
            "lookahead_confidence_seed": lookahead_confidence_seed,
            "lookahead_quadrature_order": lookahead_quadrature_order,
        }
    )
    return fit_result_path(output_dir, joblib_path, optimizer, spec, fit_seed)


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
    forgetting: bool = False,
    fixed_beta_u: float | None = None,
    exploration_policy: str = "direct",
    lookahead_objective: str = "expected_reward",
    lookahead_confidence_method: str = "sobol",
    lookahead_confidence_samples: int = 64,
    lookahead_confidence_seed: int = 20260719,
    lookahead_quadrature_order: int = 5,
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
    command.append("--forgetting" if forgetting else "--no-forgetting")
    if fixed_beta_u is not None:
        command.extend(["--fixed-beta-u", str(float(fixed_beta_u))])
    command.extend(["--exploration-policy", str(exploration_policy)])
    if lookahead_objective == "path_confidence":
        command.extend(
            [
                "--lookahead-objective",
                lookahead_objective,
                "--lookahead-confidence-method",
                lookahead_confidence_method,
                "--lookahead-confidence-samples",
                str(int(lookahead_confidence_samples)),
                "--lookahead-confidence-seed",
                str(int(lookahead_confidence_seed)),
                "--lookahead-quadrature-order",
                str(int(lookahead_quadrature_order)),
            ]
        )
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
    forgetting: bool = False,
    fixed_beta_u: float | None = None,
    exploration_policy: str = "direct",
    lookahead_objective: str = "expected_reward",
    lookahead_confidence_method: str = "sobol",
    lookahead_confidence_samples: int = 64,
    lookahead_confidence_seed: int = 20260719,
    lookahead_quadrature_order: int = 5,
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
                        "forgetting": bool(forgetting),
                        "fixed_beta_u": fixed_beta_u,
                        "exploration_policy": exploration_policy,
                        "lookahead_objective": lookahead_objective,
                        "lookahead_confidence_method": lookahead_confidence_method,
                        "lookahead_confidence_samples": lookahead_confidence_samples,
                        "lookahead_confidence_seed": lookahead_confidence_seed,
                        "lookahead_quadrature_order": lookahead_quadrature_order,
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
                        result_path = expected_output_path(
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
                            seed,
                            forgetting,
                            fixed_beta_u,
                            exploration_policy,
                            lookahead_objective,
                            lookahead_confidence_method,
                            lookahead_confidence_samples,
                            lookahead_confidence_seed,
                            lookahead_quadrature_order,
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
                                forgetting=bool(forgetting),
                                fixed_beta_u=fixed_beta_u,
                                exploration_policy=str(exploration_policy),
                                lookahead_objective=str(lookahead_objective),
                                lookahead_confidence_method=str(lookahead_confidence_method),
                                lookahead_confidence_samples=int(lookahead_confidence_samples),
                                lookahead_confidence_seed=int(lookahead_confidence_seed),
                                lookahead_quadrature_order=int(lookahead_quadrature_order),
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
                                    forgetting=bool(forgetting),
                                    fixed_beta_u=fixed_beta_u,
                                    exploration_policy=str(exploration_policy),
                                    lookahead_objective=str(lookahead_objective),
                                    lookahead_confidence_method=str(lookahead_confidence_method),
                                    lookahead_confidence_samples=int(lookahead_confidence_samples),
                                    lookahead_confidence_seed=int(lookahead_confidence_seed),
                                    lookahead_quadrature_order=int(lookahead_quadrature_order),
                                ),
                                expected_result_path=result_path,
                            )
                        )
    return tasks


# ===========================================================================
# 网格执行：任务检查、单任务运行、结果汇总
# ===========================================================================

def task_outputs_exist(task: FitTask) -> bool:
    """Return whether the one consolidated task result is complete."""
    if not fit_result_is_complete(task.expected_result_path):
        return False
    if not task.fit_stopping:
        return True
    return isinstance(load_fit_result(task.expected_result_path).get("stopping"), dict)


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


def run_grid(
    tasks: list[FitTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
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
    optimizer_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Fit exploration and return parameters plus replayed beliefs in memory."""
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
    effective_optimizer_bounds = (
        exploration_optimizer_bounds(spec)
        if optimizer_bounds is None
        else {key: tuple(value) for key, value in optimizer_bounds.items()}
    )
    params = {key: float(init_explore_params[key]) for key in explore_keys}
    metadata["backend"] = backend
    metadata["n_jobs"] = int(n_jobs)
    metadata["optimizer"] = str(optimizer)
    metadata["n_global_restarts"] = int(n_global_restarts)
    metadata["global_restart_workers"] = int(global_restart_workers)
    if spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        confidence_method = spec.get("lookahead_confidence_method", "sobol")
        if confidence_method == "mvn_cdf":
            metadata["confidence_kernel"] = MVN_CONFIDENCE_KERNEL_NAME
        elif confidence_method == "pairwise_closed":
            metadata["confidence_kernel"] = PAIRWISE_CONFIDENCE_KERNEL_NAME
        elif confidence_method == "qmc_diff":
            metadata["confidence_kernel"] = QMC_DIFF_CONFIDENCE_KERNEL_NAME
        else:
            metadata["confidence_kernel"] = CONFIDENCE_KERNEL_NAME
        metadata["confidence_trial_batch_size"] = CONFIDENCE_TRIAL_BATCH_SIZE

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
        optimizer_bounds=effective_optimizer_bounds,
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

    stage_result = {
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "metadata": metadata,
        "optimizer_runs": optimizer_runs,
        "optimizer_param_keys": explore_keys,
        "optimizer_bounds": {
            key: tuple(effective_optimizer_bounds[key]) for key in explore_keys
        },
        "belief": {
            "belief_trajs": belief_trajs,
            "final_beliefs": final_beliefs,
            "trial_ids": [int(trial["trial_id"]) for trial in trials],
        },
    }
    print(f"[exploration] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return stage_result


def fit_stopping_stage(
    joblib_path: str | Path,
    init_stop_params: dict[str, float],
    exploration_result: dict[str, Any],
    n_restarts: int = 10,
    seed: int = 0,
    trial_filter: str = "all",
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int = 1,
    model_spec: dict | None = None,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
) -> dict[str, Any]:
    """Fit stopping from the in-memory exploration result."""
    spec = normalize_model_spec(model_spec)
    stage_start = time.perf_counter()
    trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
    df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)

    belief_payload = {
        **exploration_result["belief"],
        "metadata": exploration_result["metadata"],
    }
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
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "optimizer_runs": optimizer_runs,
        "optimizer_param_keys": list(STOP_KEYS),
    }
    print(f"[stopping] done ll={best_ll:.6f} elapsed_seconds={elapsed_seconds:.3f}")
    return payload


def fit_choice_stage(
    joblib_path: str | Path,
    init_choice_params: dict[str, float],
    exploration_result: dict[str, Any],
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
    """Fit choice from the in-memory exploration result."""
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

    belief_payload = {
        **exploration_result["belief"],
        "metadata": exploration_result["metadata"],
    }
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
        "params": best_params,
        "ll": float(best_ll),
        "elapsed_seconds": elapsed_seconds,
        "optimizer_runs": optimizer_runs,
        "optimizer_param_keys": list(CHOICE_KEYS),
    }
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
        default=str(processed_data_path("Xixi")),
        help=(
            "One joblib path, or comma-separated joblib paths for grid execution."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DESCRIPTIVE_OUTPUT_DIR,
        help="Directory for one consolidated joblib per fitting task.",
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
    parser.add_argument("--seed", type=int, default=1234, help="Random seed.")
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
        default="separate",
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
        help="Comma-separated subset of side,switch,class,tree, or 'none'.",
    )
    parser.add_argument(
        "--sigma-prior-mode",
        choices=("learn", "fixed", "both"),
        default="fixed",
        help="Whether to learn sigma_prior, fix it, or run both settings.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=5.0,
        help="Fixed sigma_prior value used when sigma_prior_mode includes 'fixed'.",
    )
    parser.add_argument(
        "--observation-mode",
        choices=("expected", "sampled_mean"),
        default="sampled_mean",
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
        default=1234,
        help="Seed for sampled_mean common random numbers; defaults to --seed.",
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
        forgetting=bool(args.forgetting),
        fixed_beta_u=args.fixed_beta_u,
        exploration_policy=args.exploration_policy,
        lookahead_objective=args.lookahead_objective,
        lookahead_confidence_method=args.lookahead_confidence_method,
        lookahead_confidence_samples=args.lookahead_confidence_samples,
        lookahead_confidence_seed=args.lookahead_confidence_seed,
        lookahead_quadrature_order=args.lookahead_quadrature_order,
    )
    # 如果任务数 > 1 或启用了 dry_run，进入网格批处理模式
    if len(tasks) != 1 or args.dry_run:
        return run_grid(
            tasks=tasks,
            max_workers=args.max_workers,
            dry_run=bool(args.dry_run),
            skip_existing=False,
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
            "forgetting": task.forgetting,
            "fixed_beta_u": task.fixed_beta_u,
            "exploration_policy": task.exploration_policy,
            "lookahead_objective": task.lookahead_objective,
            "lookahead_confidence_method": task.lookahead_confidence_method,
            "lookahead_confidence_samples": task.lookahead_confidence_samples,
            "lookahead_confidence_seed": task.lookahead_confidence_seed,
            "lookahead_quadrature_order": task.lookahead_quadrature_order,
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

    partial_result = build_fit_result(
        exploration_result,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
        n_restarts=args.n_restarts,
        n_global_restarts=args.n_global_restarts,
        global_restart_workers=args.global_restart_workers,
        seed=args.seed,
        l=args.l,
    )
    atomic_dump_fit_result(partial_result, task.expected_result_path)

    # 可选阶段：stopping 拟合（基于 exploration 产生的 belief）
    stopping_result = None
    if args.fit_stopping:
        stopping_result = fit_stopping_stage(
            joblib_path=task.joblib_path,
            init_stop_params=DEFAULT_STOP_PARAMS,
            exploration_result=exploration_result,
            n_restarts=args.n_restarts,
            seed=args.seed,
            trial_filter=args.trial_filter,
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
        init_choice_params=DEFAULT_CHOICE_PARAMS,
        exploration_result=exploration_result,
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
    print("Choice total LL:", choice_result["ll"])
    complete_result = build_fit_result(
        exploration_result,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
        n_restarts=args.n_restarts,
        n_global_restarts=args.n_global_restarts,
        global_restart_workers=args.global_restart_workers,
        seed=args.seed,
        l=args.l,
        stopping_result=stopping_result,
        choice_result=choice_result,
    )
    atomic_dump_fit_result(complete_result, task.expected_result_path)
    print("Saved fit result:", task.expected_result_path)
    total_elapsed = float(time.perf_counter() - total_start)
    print("Total elapsed_seconds:", total_elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
