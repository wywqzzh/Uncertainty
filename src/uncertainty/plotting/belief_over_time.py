# 信念随时间变化可视化脚本
# 生成 2 行 × 3 列子图面板，按三层树结构展示价值估计和不确定性的时间演化：
#   第一行：每层节点的"价值差异"随时间变化（当前时刻的 μ_t 减去最终信念 μ_final）
#   第二行：每层节点的"不确定性" (sigma) 随时间变化
#   三列分别对应：Layer 1 (节点 1,2)、Layer 2 (节点 3-6)、Layer 3 (节点 7-14)
# 时间步骤包括初始化状态 (t=-1) 到探索结束，所有 trial 平均，含 SEM 误差条。
# 支持批量网格扫描多种模型规格组合，通过并行进程加速出图。

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import types

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from uncertainty.model.descriptive.params import expand_sigma_prior_model_specs, normalize_model_spec
from uncertainty.outputs import (
    exploration_belief_payload,
    exploration_params_payload,
    fit_result_path,
    fit_result_stem,
    load_fit_result,
)
from uncertainty.paths import DESCRIPTIVE_FIGURES_DIR, DESCRIPTIVE_OUTPUT_DIR

# 输出目录
FIGS_DIR = DESCRIPTIVE_FIGURES_DIR
SUBJECT_FIT_DIR = DESCRIPTIVE_OUTPUT_DIR
_NODE_COUNT = 14

# 三层树结构的节点分组：每层包含的节点编号
_LAYER_GROUPS = (
    ("Layer 1", (1, 2)),
    ("Layer 2", (3, 4, 5, 6)),
    ("Layer 3", (7, 8, 9, 10, 11, 12, 13, 14)),
)

# 各层节点的颜色映射，确保同一层内每个节点有唯一颜色
_LAYER_COLORS = (
    ("#1f77b4", "#4c9ed9"),
    ("#ff7f0e", "#f2a65a", "#d95f02", "#8c510a"),
    ("#2ca02c", "#66bd63", "#1b9e77", "#7570b3", "#e7298a", "#e6ab02", "#a6761d", "#666666"),
)


@dataclass(frozen=True)
class BeliefTask:
    """单个信念时序绘图任务的参数封装，包含数据前缀、优化器、模型规格等。"""
    file_prefix: str
    optimizer: str
    fit_seed: int
    output_dir: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    title: str
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    """单个任务执行完毕后返回的结果记录。"""
    file_prefix: str
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    output_path: Path
    elapsed_seconds: float
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行生成 belief 图时先打印参数组合，方便定位慢任务。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    """去除文件前缀中 `_clean` 或 `_merged` 等流水线后缀，得到统一的数据标识名。"""
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _result_prefix(file_prefix: str, optimizer: str) -> str:
    """拼接拟合结果文件的前缀，格式为 `<数据标识>_<优化器名>`。"""
    return f"{_normalize_pipeline_prefix(file_prefix)}_{str(optimizer).lower()}"


def _model_spec(
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> dict:
    """Build the normalized descriptive model spec used by flat filenames."""

    return normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
        }
    )


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    """将逗号分隔的偏置字符串解析为去重后的元组，空字符串或 "none" 返回空元组。"""
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _parse_csv_values(value: str, label: str) -> list[str]:
    """解析逗号分隔的字符串值列表。"""
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def _parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    """解析逗号分隔值，并校验每个值必须在合法集合中。"""
    values = _parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def _parse_bias_specs(value: str) -> list[str]:
    """解析分号分隔的多组偏置规格，每组是一个逗号分隔的偏置列表。"""
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def _result_dir(
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """返回扁平拟合结果目录；模型规格写入文件名。"""
    _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(output_dir)


def _figure_dir(
    figs_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """返回扁平图片输出目录；模型规格写入文件名。"""
    _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(figs_dir)


def default_max_workers(n_tasks: int) -> int:
    """根据任务数和 CPU 核心数自动确定并行工作进程数。"""
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _fit_result_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fit_seed: int,
) -> Path:
    """根据模型参数定位包含所有拟合阶段的统一结果文件。"""
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    candidate = fit_result_path(output_dir, file_prefix, optimizer, model_spec, fit_seed)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find descriptive fit result: {candidate}")


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    """加载信念轨迹文件，校验必须包含 belief_trajs 键。"""
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration belief file must contain a dict, got {type(payload).__name__}."
        )

    if "belief_trajs" not in payload:
        raise ValueError("Exploration belief file is missing key 'belief_trajs'.")
    return payload


def _model_spec_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    """从 payload 的 metadata 中提取并规范化模型规格。"""
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or "model_spec" not in metadata:
        return None
    return normalize_model_spec(metadata["model_spec"])


def load_params_payload(params_path: str | Path) -> dict[str, Any]:
    """加载探索阶段参数文件，校验包含 params 字典。"""
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration params file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration params file must contain a dict, got {type(payload).__name__}."
        )
    if "params" not in payload or not isinstance(payload["params"], dict):
        raise ValueError("Exploration params payload must contain dict key 'params'.")
    return payload


def _sem_over_trials(values: np.ndarray) -> np.ndarray:
    """计算跨 trial 的标准误差 (SEM = std / sqrt(n))，用于误差条绘制。
    输入 shape 应为 (n_trials, 14)，沿第 0 轴计算。
    """
    if values.ndim != 2 or values.shape[1] != _NODE_COUNT:
        raise ValueError(f"values must have shape (n_trials, 14), got {values.shape}.")
    if values.shape[0] <= 1:
        return np.zeros(_NODE_COUNT, dtype=np.float64)
    return values.std(axis=0, ddof=1) / np.sqrt(float(values.shape[0]))


def compute_belief_over_time(
    belief_payload: dict[str, Any],
    params_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从信念轨迹数据中计算价值差异 (μ_t - μ_final) 和不确定性 (σ) 随时间变化的均值与 SEM。

    计算逻辑：
      1. 遍历所有 trial，收集 mu_traj 和 sigma_traj
      2. 对每个时间步，汇聚所有 trial 的 μ_t - μ_final 和 σ_t 值
      3. 计算跨 trial 的均值与标准误差 (SEM)
      4. 如果提供了 params_payload，在 t=-1 位置插入先验值 μ_prior 和 σ_prior
    """
    belief_trajs = belief_payload["belief_trajs"]
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_trajs must be a non-empty list.")

    # 收集所有 trial 的 mu 和 sigma 轨迹，同时记录最大时间步数
    mu_trajs: list[np.ndarray] = []
    sigma_trajs: list[np.ndarray] = []
    max_time = 0
    for belief_traj in belief_trajs:
        mu_traj = np.asarray(belief_traj["mu_traj"], dtype=np.float64)
        sigma_traj = np.asarray(belief_traj["sigma_traj"], dtype=np.float64)
        if mu_traj.ndim != 2 or mu_traj.shape[1] != _NODE_COUNT:
            raise ValueError(f"mu_traj must have shape (T, 14), got {mu_traj.shape}.")
        if sigma_traj.ndim != 2 or sigma_traj.shape[1] != _NODE_COUNT:
            raise ValueError(f"sigma_traj must have shape (T, 14), got {sigma_traj.shape}.")
        if sigma_traj.shape != mu_traj.shape:
            raise ValueError(
                f"sigma_traj must match mu_traj shape, got {sigma_traj.shape} vs {mu_traj.shape}."
            )
        mu_trajs.append(mu_traj)
        sigma_trajs.append(sigma_traj)
        max_time = max(max_time, int(sigma_traj.shape[0]))

    # 初始化存储数组，用 NaN 填充表示该时间步无数据
    mean_mu_diff = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    sem_mu_diff = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    mean_sigma = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    sem_sigma = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    counts_by_time = np.zeros(max_time, dtype=np.int64)

    # 按时间步汇聚：仅包含该时间步存在数据的 trial
    for time_idx in range(max_time):
        mu_rows = [
            mu_traj[time_idx] - mu_traj[-1]       # μ_t 减去各 trial 自己的最终信念
            for mu_traj in mu_trajs
            if mu_traj.shape[0] > time_idx
        ]
        sigma_rows = [
            sigma_traj[time_idx] for sigma_traj in sigma_trajs if sigma_traj.shape[0] > time_idx
        ]
        if not mu_rows or not sigma_rows:
            continue
        mu_stack = np.vstack(mu_rows)
        sigma_stack = np.vstack(sigma_rows)
        counts_by_time[time_idx] = mu_stack.shape[0]
        mean_mu_diff[time_idx] = mu_stack.mean(axis=0)
        sem_mu_diff[time_idx] = _sem_over_trials(mu_stack)
        mean_sigma[time_idx] = sigma_stack.mean(axis=0)
        sem_sigma[time_idx] = _sem_over_trials(sigma_stack)

    time_index = np.arange(max_time, dtype=np.int64)
    n_trials = len(mu_trajs)

    # 如果提供了参数文件，在时间轴上插入 t=-1 先验状态
    if params_payload is not None:
        params = params_payload["params"]
        if "mu_prior" not in params or "sigma_prior" not in params:
            raise KeyError("Exploration params must contain 'mu_prior' and 'sigma_prior'.")
        mu_prior = float(params["mu_prior"])
        sigma_prior = float(params["sigma_prior"])
        # 先验价值差异 = μ_prior - μ_final（每个 trial 的最终信念）
        prior_mu_rows = np.vstack(
            [np.full(_NODE_COUNT, mu_prior, dtype=np.float64) - mu_traj[-1] for mu_traj in mu_trajs]
        )
        time_index = np.concatenate([np.array([-1], dtype=np.int64), time_index])
        mean_mu_diff = np.vstack([prior_mu_rows.mean(axis=0, keepdims=True), mean_mu_diff])
        sem_mu_diff = np.vstack([_sem_over_trials(prior_mu_rows)[None, :], sem_mu_diff])
        mean_sigma = np.vstack([np.full((1, _NODE_COUNT), sigma_prior, dtype=np.float64), mean_sigma])
        sem_sigma = np.vstack([np.zeros((1, _NODE_COUNT), dtype=np.float64), sem_sigma])
        counts_by_time = np.concatenate([np.array([n_trials], dtype=np.int64), counts_by_time])

    return {
        "time_index": time_index,
        "mean_mu_diff": mean_mu_diff,
        "sem_mu_diff": sem_mu_diff,
        "mean_sigma": mean_sigma,
        "sem_sigma": sem_sigma,
        "counts_by_time": counts_by_time,
        "n_trials": n_trials,
    }


def compute_uncertainty_over_time(belief_payload: dict[str, Any]) -> dict[str, Any]:
    """计算仅包含不确定性 (sigma) 的简化版时序数据，用于仅绘制不确定性面板的场景。"""
    metrics = compute_belief_over_time(belief_payload)
    return {
        "time_index": metrics["time_index"],
        "mean_sigma": metrics["mean_sigma"],
        "sem_sigma": metrics["sem_sigma"],
        "counts_by_time": metrics["counts_by_time"],
        "n_trials": metrics["n_trials"],
    }


def compute_chosen_path_uncertainty_over_time(
    belief_payload: dict[str, Any],
    chosen_paths_by_trial_id: dict[int, tuple[int, int, int]],
    *,
    sigma_prior: float | None = None,
) -> dict[str, Any]:
    """Aggregate uncertainty by position in each trial's observed chosen path."""

    belief_trajs = belief_payload.get("belief_trajs")
    trial_ids = belief_payload.get("trial_ids")
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_payload must contain a non-empty belief_trajs list.")
    if not isinstance(trial_ids, list) or len(trial_ids) != len(belief_trajs):
        raise ValueError("belief_payload trial_ids must align with belief_trajs.")
    if len({int(trial_id) for trial_id in trial_ids}) != len(trial_ids):
        raise ValueError("belief_payload trial_ids must be unique.")

    sigma_trajs: list[np.ndarray] = []
    chosen_indices: list[np.ndarray] = []
    max_time = 0
    for trial_id_value, belief_traj in zip(trial_ids, belief_trajs, strict=True):
        trial_id = int(trial_id_value)
        if trial_id not in chosen_paths_by_trial_id:
            raise KeyError(f"Chosen path is missing for trial_id={trial_id}.")
        chosen_path = tuple(
            int(node) for node in chosen_paths_by_trial_id[trial_id]
        )
        if (
            len(chosen_path) != 3
            or len(set(chosen_path)) != 3
            or any(node < 1 or node > _NODE_COUNT for node in chosen_path)
        ):
            raise ValueError(
                f"chosen_path for trial_id={trial_id} must contain three distinct "
                f"nodes in 1..{_NODE_COUNT}, got {chosen_path}."
            )
        if not isinstance(belief_traj, dict):
            raise TypeError("Each belief trajectory must be a dict.")
        trajectory_trial_id = belief_traj.get("trial_id")
        if trajectory_trial_id is not None and int(trajectory_trial_id) != trial_id:
            raise ValueError(
                f"Belief trajectory trial_id={trajectory_trial_id} does not match "
                f"payload trial_id={trial_id}."
            )
        sigma_traj = np.asarray(belief_traj.get("sigma_traj"), dtype=np.float64)
        if sigma_traj.ndim != 2 or sigma_traj.shape[1] != _NODE_COUNT:
            raise ValueError(
                f"sigma_traj must have shape (T, {_NODE_COUNT}), got "
                f"{sigma_traj.shape}."
            )
        if not np.all(np.isfinite(sigma_traj)) or np.any(sigma_traj <= 0.0):
            raise ValueError("sigma_traj must contain finite positive values.")
        sigma_trajs.append(sigma_traj)
        chosen_indices.append(np.asarray(chosen_path, dtype=np.int64) - 1)
        max_time = max(max_time, int(sigma_traj.shape[0]))

    mean_sigma = np.full((max_time, 3), np.nan, dtype=np.float64)
    sem_sigma = np.full((max_time, 3), np.nan, dtype=np.float64)
    counts_by_time = np.zeros(max_time, dtype=np.int64)
    for time_idx in range(max_time):
        rows = [
            sigma_traj[time_idx, path_indices]
            for sigma_traj, path_indices in zip(
                sigma_trajs, chosen_indices, strict=True
            )
            if sigma_traj.shape[0] > time_idx
        ]
        if not rows:
            continue
        values = np.vstack(rows)
        counts_by_time[time_idx] = values.shape[0]
        mean_sigma[time_idx] = values.mean(axis=0)
        if values.shape[0] > 1:
            sem_sigma[time_idx] = (
                values.std(axis=0, ddof=1) / np.sqrt(float(values.shape[0]))
            )
        else:
            sem_sigma[time_idx] = 0.0

    time_index = np.arange(max_time, dtype=np.int64)
    if sigma_prior is not None:
        prior = float(sigma_prior)
        if not np.isfinite(prior) or prior <= 0.0:
            raise ValueError("sigma_prior must be finite and positive.")
        time_index = np.concatenate(
            [np.asarray([-1], dtype=np.int64), time_index]
        )
        mean_sigma = np.vstack(
            [np.full((1, 3), prior, dtype=np.float64), mean_sigma]
        )
        sem_sigma = np.vstack(
            [np.zeros((1, 3), dtype=np.float64), sem_sigma]
        )
        counts_by_time = np.concatenate(
            [
                np.asarray([len(sigma_trajs)], dtype=np.int64),
                counts_by_time,
            ]
        )

    return {
        "time_index": time_index,
        "mean_sigma": mean_sigma,
        "sem_sigma": sem_sigma,
        "counts_by_time": counts_by_time,
        "n_trials": len(sigma_trajs),
        "path_positions": np.asarray([1, 2, 3], dtype=np.int64),
    }


def plot_chosen_path_uncertainty_panel(
    ax: plt.Axes,
    metrics: dict[str, Any],
) -> None:
    """Draw uncertainty trajectories for the three chosen-path positions."""

    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    mean_sigma = np.asarray(metrics["mean_sigma"], dtype=np.float64)
    sem_sigma = np.asarray(metrics["sem_sigma"], dtype=np.float64)
    if mean_sigma.shape != (time_index.size, 3):
        raise ValueError(
            f"mean_sigma must have shape ({time_index.size}, 3), got "
            f"{mean_sigma.shape}."
        )
    if sem_sigma.shape != mean_sigma.shape:
        raise ValueError("sem_sigma must match mean_sigma.")
    colors = ("#2166ac", "#d6604d", "#4d9221")
    errorevery = max(1, int(np.ceil(time_index.size / 10.0)))
    for position, color in enumerate(colors, start=1):
        ax.errorbar(
            time_index,
            mean_sigma[:, position - 1],
            yerr=sem_sigma[:, position - 1],
            color=color,
            linewidth=2.0,
            elinewidth=0.9,
            capsize=2,
            errorevery=errorevery,
            label=f"Chosen path position {position}",
        )
    ax.set_title("Uncertainty by final chosen-path position")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Uncertainty (sigma)")
    ax.set_xticks(_sparse_time_ticks(time_index))
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    counts = np.asarray(metrics.get("counts_by_time", []), dtype=np.int64)
    if counts.shape == time_index.shape and counts.size:
        positive = counts[counts > 0]
        if positive.size:
            ax.text(
                0.01,
                0.03,
                f"Trials averaged: first={int(positive[0]):,}, "
                f"final={int(positive[-1]):,}",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8.5,
                color="#555555",
            )


def _sparse_time_ticks(
    time_index: np.ndarray,
    max_ticks: int = 14,
) -> np.ndarray:
    values = np.asarray(time_index, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("time_index must be one-dimensional.")
    if values.size <= max_ticks:
        return values
    indices = np.unique(
        np.rint(np.linspace(0, values.size - 1, max_ticks)).astype(np.int64)
    )
    return values[indices]


def _plot_layer_panel(
    ax: plt.Axes,
    time_index: np.ndarray,
    mean_values: np.ndarray,
    sem_values: np.ndarray,
    node_ids: tuple[int, ...],
    colors: tuple[str, ...],
    ylabel: str,
    title: str,
    errorevery: int,
    show_xlabel: bool,
) -> None:
    """在指定轴上绘制单层、单指标（价值差异或不确定性）的时间演变曲线。

    参数:
      ax: matplotlib 轴对象
      time_index: 时间步索引数组
      mean_values: shape (T, 14) 的均值数组
      sem_values: shape (T, 14) 的标准误差数组
      node_ids: 该层包含的节点编号元组
      colors: 各节点对应的颜色元组
      ylabel: Y 轴标签
      title: 子图标题
      errorevery: 每隔多少点绘制误差条（避免图标过于密集）
      show_xlabel: 是否显示 X 轴标签（仅最下行显示）
    """
    for color, node_id in zip(colors, node_ids, strict=True):
        node_idx = node_id - 1      # 将 1..14 节点编号转换为 0..13 数组索引
        ax.errorbar(
            time_index,
            mean_values[:, node_idx],
            yerr=sem_values[:, node_idx],
            color=color,
            linewidth=1.6,
            elinewidth=0.8,
            capsize=2,
            errorevery=errorevery,
            alpha=0.95,
            label=f"Node {node_id}",
        )

    if show_xlabel:
        ax.set_xlabel("Time step")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.25)
    ax.set_xticks(_sparse_time_ticks(time_index))
    # 自动调整图例列数：节点多于 4 时用两列
    ax.legend(
        frameon=False,
        fontsize=8.5,
        ncol=2 if len(node_ids) > 4 else 1,
        loc="upper right",
    )


def plot_belief_over_time(
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    """绘制信念时序的总图（2 行 × 3 列面板）。

    布局：
      第一行：各层节点的价值差异 (μ_t - μ_final) 随时间变化
      第二行：各层节点的不确定性 (σ_t) 随时间变化
      列：Layer 1 (节点 1,2)、Layer 2 (节点 3-6)、Layer 3 (节点 7-14)
    误差条表示跨 trial 的 SEM，同时在图底部标注使用 trial 数量。
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # 准备绘图数据
    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    mean_mu_diff = np.asarray(metrics["mean_mu_diff"], dtype=np.float64)
    sem_mu_diff = np.asarray(metrics["sem_mu_diff"], dtype=np.float64)
    mean_sigma = np.asarray(metrics["mean_sigma"], dtype=np.float64)
    sem_sigma = np.asarray(metrics["sem_sigma"], dtype=np.float64)
    counts_by_time = np.asarray(metrics["counts_by_time"], dtype=np.int64)
    # 错误条密度：避免在大量数据点时拥挤，每隔 N 个点绘制一次
    errorevery = max(1, int(np.ceil(len(time_index) / 10.0)))

    # 创建 2 行 × 3 列子图网格，共享 X 轴
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.8), sharex=True)
    fig.suptitle(f"{title} (Trials used at t=0 = {metrics['n_trials']})", fontsize=14)

    # 逐列绘制每层的价值差异行和不确定性行
    for col_idx, ((layer_name, node_ids), colors) in enumerate(zip(_LAYER_GROUPS, _LAYER_COLORS, strict=True)):
        _plot_layer_panel(
            axes[0, col_idx],
            time_index,
            mean_mu_diff,
            sem_mu_diff,
            node_ids,
            colors,
            ylabel=r"Mean value diff ($\mu_t - \mu_{final}$)",
            title=f"{layer_name}: value diff",
            errorevery=errorevery,
            show_xlabel=False,
        )
        _plot_layer_panel(
            axes[1, col_idx],
            time_index,
            mean_sigma,
            sem_sigma,
            node_ids,
            colors,
            ylabel="Mean uncertainty (sigma)",
            title=f"{layer_name}: uncertainty",
            errorevery=errorevery,
            show_xlabel=True,
        )

    # 显示最后有效时间步使用的 trial 数
    final_counts = counts_by_time[counts_by_time > 0]
    if final_counts.size > 0:
        fig.text(
            0.99,
            0.01,
            f"Trials used at final step = {int(final_counts[-1])}",
            ha="right",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.07, hspace=0.32, wspace=0.22)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


def plot_uncertainty_over_time(
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    """仅绘制不确定性 (sigma) 随时间变化的简化面板图。
    将价值差异数据填充为 NaN，复用 plot_belief_over_time 的布局逻辑。
    """
    belief_like_metrics = {
        "time_index": metrics["time_index"],
        "mean_mu_diff": np.full_like(metrics["mean_sigma"], np.nan),
        "sem_mu_diff": np.full_like(metrics["sem_sigma"], np.nan),
        "mean_sigma": metrics["mean_sigma"],
        "sem_sigma": metrics["sem_sigma"],
        "counts_by_time": metrics["counts_by_time"],
        "n_trials": metrics["n_trials"],
    }
    return plot_belief_over_time(belief_like_metrics, output_path, title)


def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fit_seed: int,
) -> Path:
    """根据任务参数构建输出 PNG 文件的完整路径。"""
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(figs_dir) / (
        f"{fit_result_stem(file_prefix, optimizer, model_spec, fit_seed)}__belief_over_time.png"
    )


def run_single_belief_task(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    title: str,
    output_path: str | Path,
    fit_seed: int = 1234,
    fit_result_file: str | Path | None = None,
) -> Path:
    """执行单个信念时序图任务：加载数据，计算指标，生成图片。

    流程：
      1. 加载信念轨迹文件和拟合参数文件
      2. 计算所有 trial 平均的价值差异和不确定性时间序列
      3. 绘制 2×3 面板图并保存
    """
    result_path = (
        Path(fit_result_file)
        if fit_result_file is not None
        else _fit_result_path_from_prefix(
            file_prefix,
            optimizer,
            output_dir,
            update_mode,
            normalization,
            biases,
            sigma_prior_mode,
            sigma_prior_value,
            fit_seed,
        )
    )
    fit_result = load_fit_result(result_path)
    belief_payload = exploration_belief_payload(fit_result)
    params_payload = exploration_params_payload(fit_result)
    metrics = compute_belief_over_time(belief_payload, params_payload=params_payload)
    return plot_belief_over_time(metrics, output_path, title)


def expand_tasks(
    file_prefixes: list[str],
    optimizer: str,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
    title: str,
    figs_dir: str | Path = FIGS_DIR,
    fit_seed: int = 1234,
) -> list[BeliefTask]:
    # belief 图与 fit 输出一一对应，因此这里直接按同样的网格展开。
    """根据参数网格展开生成所有 BeliefTask 对象列表。每个任务对应一组 (数据前缀, 模型规格, 偏置)。"""
    tasks: list[BeliefTask] = []
    for file_prefix in file_prefixes:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": _parse_biases_text(biases),
                    }
                    for sigma_spec in expand_sigma_prior_model_specs(
                        base_spec,
                        sigma_prior_mode=sigma_prior_mode,
                        sigma_prior_value=sigma_prior_value,
                    ):
                        sigma_mode = str(sigma_spec["sigma_prior_mode"])
                        sigma_value = float(sigma_spec["sigma_prior_value"])
                        tasks.append(
                            BeliefTask(
                                file_prefix=file_prefix,
                                optimizer=optimizer,
                                fit_seed=int(fit_seed),
                                output_dir=Path(output_dir),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
                                title=title,
                                output_path=_output_path_for_task(
                                    figs_dir,
                                    file_prefix,
                                    optimizer,
                                    update_mode,
                                    normalization,
                                    biases,
                                    sigma_mode,
                                    sigma_value,
                                    fit_seed,
                                ),
                            )
                        )
    return tasks


def task_output_exists(task: BeliefTask) -> bool:
    """检查任务输出图片是否已存在，用于跳过已有结果的增量生成。"""
    return task.output_path.exists()


def run_task(task: BeliefTask) -> TaskResult:
    """在并行进程中执行单个 BeliefTask，记录耗时并返回 TaskResult。"""
    start = time.perf_counter()
    _print_task_start(
        "plot-belief",
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output=task.output_path,
    )
    run_single_belief_task(
        file_prefix=task.file_prefix,
        optimizer=task.optimizer,
        output_dir=task.output_dir,
        fit_seed=task.fit_seed,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        title=task.title,
        output_path=task.output_path,
    )
    return TaskResult(
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def run_grid(
    tasks: list[BeliefTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
) -> int:
    """并行或顺序执行一组信念时序绘图任务，支持 dry-run、跳过已有输出和并行 worker 控制。

    执行流程：
      1. 遍历任务，已有输出则标记 skipped，dry-run 时仅打印路径
      2. 剩余任务通过 ProcessPoolExecutor 并行执行
      3. 结果排序后写入 CSV 汇总
    """
    results: list[TaskResult] = []
    runnable: list[BeliefTask] = []
    for task in tasks:
        if skip_existing and task_output_exists(task):
            results.append(
                TaskResult(
                    task.file_prefix,
                    task.update_mode,
                    task.normalization,
                    task.biases,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "skipped",
                )
            )
            continue
        if dry_run:
            print(task.output_path)
            results.append(
                TaskResult(
                    task.file_prefix,
                    task.update_mode,
                    task.normalization,
                    task.biases,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "dry_run",
                )
            )
            continue
        runnable.append(task)
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        # 多进程并行执行
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(
        key=lambda item: (
            item.file_prefix,
            item.update_mode,
            item.normalization,
            item.biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 仍然沿用"前缀 + model spec"的批量输入方式，输出按 task 分离。
    """构建命令行参数解析器。支持多数据前缀、多模型规格、多偏置组合的批量扫描。"""
    parser = argparse.ArgumentParser(
        description="Plot value and uncertainty trajectories over time by tree layer."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated file prefixes, e.g. Xixi,eyeMovement_Yaya_20sessions.",
    )
    parser.add_argument(
        "--fit-result-path",
        type=Path,
        default=None,
        help="Path to one consolidated descriptive fit joblib. If omitted, resolved from the model spec.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to figures/descriptive/.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de_lbfgsb",
        help="Optimizer suffix used to resolve fitted result files.(lbfgsb, de, de_lbfgsb, cmaes)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUBJECT_FIT_DIR,
        help="Flat directory that contains descriptive fit result joblib files.",
    )
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        default="single,init_sigma,separate",
        help="Comma-separated update modes.",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        default="raw,stepwise_zscore",
        help="Comma-separated normalization modes.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="side,switch,class",
        help="Bias spec. Use ';' to run multiple specs, e.g. 'side,switch,class;side;none'.",
    )
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="learn",
        help="Exploration sigma_prior handling: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=None,
        help="Fixed sigma_prior value used when --sigma-prior-mode includes fixed.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Value and Uncertainty Over Time",
        help="Figure title.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--fit-seed", type=int, default=1234)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main() -> int:
    """主入口：解析参数，展开任务网格，执行单任务或并行批处理。"""
    parser = _build_parser()
    args = parser.parse_args()
    # 解析并校验所有参数
    try:
        file_prefixes = [_normalize_pipeline_prefix(item) for item in _parse_csv_values(args.file_prefixes, "file_prefix")]
        update_modes = _parse_choice_values(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = _parse_choice_values(
            args.normalizations,
            ("raw", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = _parse_bias_specs(args.biases)
        sigma_prior_mode = str(args.sigma_prior_mode).lower()
        if sigma_prior_mode not in {"learn", "fixed", "both"}:
            raise ValueError(
                "sigma_prior_mode must be one of ['learn', 'fixed', 'both'], "
                f"got {sigma_prior_mode!r}."
            )
        sigma_prior_value = None if args.sigma_prior is None else float(args.sigma_prior)
        if sigma_prior_mode in {"fixed", "both"} and sigma_prior_value is None:
            raise ValueError("--sigma-prior is required when sigma_prior_mode is fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))

    sigma_task_count = 2 if sigma_prior_mode == "both" else 1
    n_tasks = len(file_prefixes) * len(update_modes) * len(normalizations) * len(bias_specs) * sigma_task_count
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    if args.fit_result_path is not None and n_tasks != 1:
        parser.error("--fit-result-path can only be used when exactly one plot is requested.")
    tasks = expand_tasks(
        file_prefixes=file_prefixes,
        optimizer=args.optimizer,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        sigma_prior_mode=sigma_prior_mode,
        sigma_prior_value=sigma_prior_value,
        title=args.title,
        fit_seed=args.fit_seed,
    )
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_belief_task(
            file_prefix=task.file_prefix,
            optimizer=task.optimizer,
            output_dir=task.output_dir,
            update_mode=task.update_mode,
            normalization=task.normalization,
            biases=task.biases,
            sigma_prior_mode=task.sigma_prior_mode,
            sigma_prior_value=task.sigma_prior_value,
            title=task.title,
            output_path=output_path,
            fit_seed=task.fit_seed,
            fit_result_file=args.fit_result_path,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
    )


if __name__ == "__main__":
    raise SystemExit(main())
