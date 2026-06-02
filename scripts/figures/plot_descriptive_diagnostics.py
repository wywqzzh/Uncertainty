# =============================================================================
# 综合诊断图绘制脚本（多面板合成）
# =============================================================================
# 用途：将探索准确率、选择准确率、策略参数、观测噪声随距离变化、以及
#       belief 随时间演化五类面板合并为一张综合诊断大图。
# 依赖：直接导入合法模块名的单面板实现模块。
#       数字开头的 3.1 / 3.2 / 3.3 文件只保留 CLI 兼容包装。
# 输入：subject_fit 目录下的拟合结果（exploration_params、choice_params、
#       exploration_belief）及预处理数据。
# 输出：单张 PNG 综合诊断图，支持批量并行生成多个 model spec 组合。
# =============================================================================

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any
import types

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 将项目根目录加入 sys.path，确保 model 包可被 import
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
# 将当前模块名注册到 sys.modules，以便被 importlib 加载的子脚本通过 __name__ 引用本模块
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from uncertainty.model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec
from uncertainty.plotting import belief_over_time as belief_script  # noqa: E402
from uncertainty.plotting import descriptive_summary as summary_script  # noqa: E402
from uncertainty.plotting import observation_noise as obs_sigma_script  # noqa: E402


# ---------------------------------------------------------------------------
# 全局路径与颜色常量
# ---------------------------------------------------------------------------
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
BASELINE_COLOR = "#8a8f98"         # 基线/随机水平的颜色（灰色调）
EXPLORE_COLOR = "#1f77b4"          # 探索阶段相关指标的颜色（蓝色调）
CHOICE_COLOR = "#ff7f0e"           # 选择阶段相关指标的颜色（橙色调）


# =============================================================================
# 任务数据结构定义
# =============================================================================

@dataclass(frozen=True)
class CombinedTask:
    """单个综合诊断图任务的所有参数封装。

    每个任务对应一个 (file_prefix, model_spec) 组合，最终产出一张 PNG。
    """
    file_prefix: str
    optimizer: str
    output_dir: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    observation_mode: str
    observation_samples: int
    observation_seed: int
    fixation_node: int
    title: str
    trim_largest: int
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    """单个任务完成后的结果记录，用于写入 CSV 汇总。"""
    file_prefix: str
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    observation_mode: str
    observation_samples: int
    observation_seed: int
    output_path: Path
    elapsed_seconds: float
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行合并诊断图时先打印上下文，避免多任务日志互相覆盖。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


# =============================================================================
# 路径与参数解析工具函数
# =============================================================================

def _normalize_pipeline_prefix(file_prefix: str) -> str:
    """去除文件前缀的 '_clean' / '_merged' 后缀并校验非空。"""
    normalized = str(file_prefix).strip()
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    if not normalized:
        raise ValueError("file_prefix must not be empty.")
    return normalized


def _result_prefix(file_prefix: str, optimizer: str) -> str:
    """生成拟合结果文件名的公共前缀，例如 'Xixi_de_lbfgsb'。"""
    return f"{_normalize_pipeline_prefix(file_prefix)}_{str(optimizer).lower()}"


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    """将 biases 文本（如 'side,switch,class'）解析为去重后的 tuple。"""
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
    """将逗号分隔的字符串解析为列表，并确保非空。"""
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def _parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    """解析逗号分隔值并校验其有效性。"""
    values = _parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def _parse_bias_specs(value: str) -> list[str]:
    """解析多组 biases 规格（用分号 ';' 分隔不同的 bias 组合）。"""
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


# =============================================================================
# 结果目录与图片目录路径构建
# =============================================================================

def _result_dir(
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    """根据 model spec 参数构建拟合结果存储目录路径。

    例如：outputs/subject_fit/update_mode=separate__normalization=stepwise_zscore__...
    """
    model_spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
            "observation_mode": observation_mode,
            "observation_samples": observation_samples,
            "observation_seed": observation_seed,
        }
    )
    return Path(output_dir) / model_spec_suffix(model_spec)


def _figure_dir(
    figs_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    """根据 model spec 参数构建图片输出目录路径。"""
    return _result_dir(
        figs_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    )


# =============================================================================
# 默认并发数与数据文件路径
# =============================================================================

def default_max_workers(n_tasks: int) -> int:
    """根据任务数动态设定并发线程数（CPU 核心数的一半，至少为 1）。"""
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _data_path_from_prefix(file_prefix: str) -> Path:
    """根据文件前缀定位预处理后的 *_clean.joblib 文件。"""
    candidate = PROJECT_ROOT / "data" / f"{_normalize_pipeline_prefix(file_prefix)}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}: {candidate}")


# =============================================================================
# 拟合结果文件的路径查找
# =============================================================================

def _belief_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    """定位探索阶段的 belief 数据文件。"""
    candidate = _result_dir(
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    ) / (
        f"{_result_prefix(file_prefix, optimizer)}_exploration_belief.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration belief file: {candidate}")


def _exploration_params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    """定位探索阶段的拟合参数文件。"""
    candidate = _result_dir(
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    ) / (
        f"{_result_prefix(file_prefix, optimizer)}_exploration_params.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration params file: {candidate}")


def _choice_params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    """定位选择阶段的拟合参数文件。"""
    candidate = _result_dir(
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    ) / (
        f"{_result_prefix(file_prefix, optimizer)}_choice_params.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find choice params file: {candidate}")


# =============================================================================
# 加载全部数据并计算诊断指标
# =============================================================================
# 本函数聚合了来自 3.1 / 3.2 / 3.3 三个脚本的计算逻辑，
# 一次加载原始数据、拟合参数、belief 数据，计算探索准确率、
# 选择准确率、策略参数、belief 演化曲线和观测噪声曲线。

def load_combined_inputs(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fixation_node: int = 3,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> dict[str, Any]:
    """加载一个 (file_prefix, model_spec) 组合所需的全部数据与指标。

    参数
    ----
    fixation_node : int
        当前注视节点编号（用于观测噪声面板），默认为节点 3。
        取 0 代表中心点 O，1..14 代表任务节点。

    返回
    ----
    dict
        包含 data_path、belief_path、exploration_path、choice_path、
        exploration_metrics、choice_metrics、behavioral_params、
        belief_metrics、obs_profiles。
    """
    # 定位各组数据文件
    data_path = _data_path_from_prefix(file_prefix)
    belief_path = _belief_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    )
    exploration_path = _exploration_params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    )
    choice_path = _choice_params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    )

    # 加载原始数据与各阶段拟合 payload
    df = summary_script.load_trial_dataframe(data_path)
    belief_payload = summary_script.load_belief_payload(belief_path)
    exploration_payload = summary_script._load_params_payload(exploration_path, "exploration")
    choice_payload = summary_script._load_params_payload(choice_path, "choice")

    # 计算探索阶段逐步 top-1 准确率（来自 3.1）
    exploration_metrics = summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    # 计算选择阶段准确率指标（来自 3.1）
    choice_metrics = summary_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    # 提取行为参数（来自 3.1）
    behavioral_params = summary_script.extract_behavioral_params(exploration_payload, choice_payload)
    # 计算 belief 随时间演化指标（来自 3.3）
    belief_metrics = belief_script.compute_belief_over_time(
        belief_script.load_belief_payload(belief_path),
        params_payload=belief_script.load_params_payload(exploration_path),
    )
    # 计算各阶段的观测噪声随距离变化曲线（来自 3.2）
    obs_profiles = [
        obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        for stage in obs_sigma_script._stages_for_update_mode(update_mode)
    ]

    return {
        "data_path": data_path,
        "belief_path": belief_path,
        "exploration_path": exploration_path,
        "choice_path": choice_path,
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": behavioral_params,
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


# =============================================================================
# 各子面板的绘制函数
# =============================================================================

def _plot_accuracy_panel(ax: plt.Axes, exploration_metrics: dict[str, Any]) -> None:
    """绘制探索阶段逐步 top-1 准确率面板。

    左纵轴：模型 top-1 准确率（折线）；右纵轴：每个注视步的试次数（柱状图）。
    水平虚线：随机基线准确率。
    """
    step_index = np.asarray(exploration_metrics["step_index"], dtype=np.int64)
    accuracy = np.asarray(exploration_metrics["accuracy"], dtype=np.float64)
    counts = np.asarray(exploration_metrics.get("total_counts", []), dtype=np.int64)
    # 主折线：模型准确率
    ax.plot(step_index, accuracy, color=EXPLORE_COLOR, marker="o", linewidth=2.0, label="Model")
    # 水平虚线：随机水平作为基线参照
    ax.axhline(
        float(exploration_metrics["random_accuracy"]),
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1.2,
        label="Random",
    )
    # 若存在每个注视步的试次数量，则以半透明柱状图显示在右轴
    if counts.shape == step_index.shape:
        ax_counts = ax.twinx()
        ax_counts.bar(step_index, counts, color=BASELINE_COLOR, alpha=0.18, width=0.55)
        ax_counts.set_ylabel("Trials", color=BASELINE_COLOR)
        ax_counts.tick_params(axis="y", colors=BASELINE_COLOR)
        ax_counts.spines["top"].set_visible(False)
    ax.set_title("Exploration Top-1 Accuracy")
    ax.set_xlabel("Fixation step")
    ax.set_ylabel("Accuracy")
    ax.text(
        0.03,
        0.88,
        f"Overall = {float(exploration_metrics['overall_accuracy']) * 100:.2f}%",
        transform=ax.transAxes,
        fontsize=9.5,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)


def _plot_choice_panel(ax: plt.Axes, choice_metrics: dict[str, Any]) -> None:
    """绘制选择阶段准确率对比柱状图（随机基线 vs 模型）。"""
    random_choice = float(choice_metrics["random_accuracy"])
    choice_accuracy = float(choice_metrics["overall_accuracy"])
    bars = ax.bar(["Random", "Model"], [random_choice, choice_accuracy], color=[BASELINE_COLOR, CHOICE_COLOR], width=0.62)
    ax.set_title("Choice Accuracy")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, max(0.2, choice_accuracy * 1.25))
    ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # 在柱顶标注百分比
    for bar, value in zip(bars, [random_choice, choice_accuracy], strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _plot_params_panel(
    ax: plt.Axes,
    behavioral_params: dict[str, list[tuple[str, float]]],
    true_behavioral_params: dict[str, list[tuple[str, float]]] | None = None,
) -> None:
    """绘制策略参数的水平条形图（棒棒糖图）。

    每个参数用一个水平线段 + 圆点表示其值；若提供了 true_behavioral_params，
    则叠加星号标记真实值（用于仿真恢复分析）。

    参数按阶段着色：探索阶段参数为蓝色，选择阶段参数为橙色。
    """
    ordered_params = summary_script._ordered_behavioral_params(behavioral_params)
    names = [summary_script._format_param_label(name) for name, _, _ in ordered_params]
    values = np.asarray([value for _, value, _ in ordered_params], dtype=np.float64)
    stages = [stage for _, _, stage in ordered_params]
    # 根据阶段分配颜色
    colors = [EXPLORE_COLOR if stage == "exploration" else CHOICE_COLOR for stage in stages]
    y_pos = np.arange(len(names), dtype=np.int64)
    # 如果提供了真实参数，建立查找表
    true_lookup: dict[str, float] = {}
    if true_behavioral_params is not None:
        true_lookup = {
            name: value
            for name, value, _ in summary_script._ordered_behavioral_params(true_behavioral_params)
        }
    ax.axvline(0.0, color=BASELINE_COLOR, linestyle="--", linewidth=1.1)
    # 依次绘制每个参数的水平线段和圆点
    true_values: list[float] = []
    for y_value, (param_name, x_value, _stage), color in zip(y_pos, ordered_params, colors, strict=True):
        ax.hlines(y_value, 0.0, x_value, color=color, linewidth=2.0)
        ax.scatter(x_value, y_value, color=color, s=42, zorder=3)
        if param_name in true_lookup:
            true_value = float(true_lookup[param_name])
            true_values.append(true_value)
            ax.scatter(
                true_value,
                y_value,
                marker="*",
                s=135,
                color="#111111",
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
    # 根据参数值的范围动态调整 x 轴显示范围
    x_min = float(np.min(values)) if values.size else 0.0
    x_max = float(np.max(values)) if values.size else 0.0
    if true_values:
        true_array = np.asarray(true_values, dtype=np.float64)
        x_min = min(x_min, float(np.min(true_array)))
        x_max = max(x_max, float(np.max(true_array)))
    x_span = max(x_max - x_min, 1.0)
    ax.set_xlim(x_min - 0.25 * x_span - 0.2, x_max + 0.18 * x_span + 0.2)
    ax.set_yticks(y_pos, labels=names)
    ax.invert_yaxis()
    ax.set_title("Policy Parameters")
    ax.set_xlabel("Value")
    ax.grid(axis="x", linestyle="--", linewidth=0.7, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # 绘制图例（空散点用于表示每个阶段和真实值）
    ax.scatter([], [], color=EXPLORE_COLOR, label="Exploration")
    ax.scatter([], [], color=CHOICE_COLOR, label="Choice")
    if true_values:
        ax.scatter([], [], marker="*", s=100, color="#111111", label="True")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)


def _plot_belief_panels(fig: plt.Figure, spec, metrics: dict[str, Any]) -> None:
    """绘制 belief 随时间演化面板（2 行 x 3 列子面板）。

    第一行：各层节点的均值差异 (μ_t - μ_final)，第二行：各层节点的不确定性 (σ)。
    三层节点分组 (Layer 1 / Layer 2 / Layer 3) 对应不同的几何深度。
    """
    # 2 行 x 3 列的子网格布局
    subgrid = spec.subgridspec(2, 3, wspace=0.24, hspace=0.34)
    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    mean_mu_diff = np.asarray(metrics["mean_mu_diff"], dtype=np.float64)
    sem_mu_diff = np.asarray(metrics["sem_mu_diff"], dtype=np.float64)
    mean_sigma = np.asarray(metrics["mean_sigma"], dtype=np.float64)
    sem_sigma = np.asarray(metrics["sem_sigma"], dtype=np.float64)
    errorevery = max(1, int(np.ceil(len(time_index) / 10.0)))
    for col_idx, ((layer_name, node_ids), colors) in enumerate(
        zip(belief_script._LAYER_GROUPS, belief_script._LAYER_COLORS, strict=True)
    ):
        # 第一行：值差异
        ax_mu = fig.add_subplot(subgrid[0, col_idx])
        belief_script._plot_layer_panel(
            ax_mu,
            time_index,
            mean_mu_diff,
            sem_mu_diff,
            node_ids,
            colors,
            ylabel=r"$\mu_t - \mu_{final}$",
            title=f"{layer_name}: value diff",
            errorevery=errorevery,
            show_xlabel=False,
        )
        # 第二行：不确定性
        ax_sigma = fig.add_subplot(subgrid[1, col_idx])
        belief_script._plot_layer_panel(
            ax_sigma,
            time_index,
            mean_sigma,
            sem_sigma,
            node_ids,
            colors,
            ylabel="Uncertainty (sigma)",
            title=f"{layer_name}: uncertainty",
            errorevery=errorevery,
            show_xlabel=True,
        )


# =============================================================================
# 主绘制函数：综合诊断图
# =============================================================================

def plot_combined_diagnostics(
    diagnostics: dict[str, Any],
    output_path: str | Path,
    title: str,
    trim_largest: int = 9,
) -> Path:
    """将五类面板合成一张综合诊断图并保存为 PNG。

    布局说明：
    - 第 0 行 (h=0): 探索准确率(左宽) + 选择准确率(中窄) + 策略参数(右宽)
    - 第 1 行 (h=1): 观测噪声随距离变化（按阶段数分配子列）
    - 第 2-3 行 (h=2-3): belief 随时间演化面板 (2 行 x 3 列)
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # 创建 4 行 x 6 列的大网格布局
    fig = plt.figure(figsize=(22.0, 19.0), constrained_layout=False)
    gs = fig.add_gridspec(
        4,
        6,
        height_ratios=[1.15, 1.05, 1.25, 1.25],
        hspace=0.55,
        wspace=0.55,
    )

    # 面板 1：探索准确率（占第 0 行的前 2 列）
    _plot_accuracy_panel(fig.add_subplot(gs[0, 0:2]), diagnostics["exploration_metrics"])
    # 面板 2：选择准确率（占第 0 行的第 3 列）
    _plot_choice_panel(fig.add_subplot(gs[0, 2]), diagnostics["choice_metrics"])
    # 面板 3：策略参数（占第 0 行的后 3 列），支持显示真实参数值
    _plot_params_panel(
        fig.add_subplot(gs[0, 3:6]),
        diagnostics["behavioral_params"],
        diagnostics.get("true_behavioral_params"),
    )

    # 面板 4：观测噪声随距离变化（第 1 行，按阶段数量动态划分为子列）
    obs_profiles = diagnostics["obs_profiles"]
    obs_grid = gs[1, :].subgridspec(1, len(obs_profiles), wspace=0.28)
    for idx, profile in enumerate(obs_profiles):
        ax = fig.add_subplot(obs_grid[0, idx])
        obs_sigma_script._plot_obs_sigma_profile_on_axis(ax, profile, "Observation Sigma", trim_largest)

    # 面板 5：belief 演化（第 2-3 行，占全部列）
    _plot_belief_panels(fig, gs[2:4, :], diagnostics["belief_metrics"])

    fig.suptitle(title, fontsize=16, y=0.985)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


# =============================================================================
# 批量任务管理与并行执行
# =============================================================================

def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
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
    """为给定任务构建 PNG 输出路径。"""
    return _figure_dir(
        figs_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        observation_mode,
        observation_samples,
        observation_seed,
    ) / (
        f"{file_prefix}_{str(optimizer).lower()}_combined_diagnostics.png"
    )


def run_single_combined_task(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fixation_node: int,
    title: str,
    trim_largest: int,
    output_path: str | Path,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
) -> Path:
    """执行单个综合诊断图任务：加载数据 -> 计算指标 -> 绘制并保存。"""
    diagnostics = load_combined_inputs(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
        fixation_node=fixation_node,
        observation_mode=observation_mode,
        observation_samples=observation_samples,
        observation_seed=observation_seed,
    )
    return plot_combined_diagnostics(
        diagnostics,
        output_path,
        title,
        trim_largest=trim_largest,
    )


def expand_tasks(
    file_prefixes: list[str],
    optimizer: str,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
    fixation_node: int,
    title: str,
    trim_largest: int,
    observation_mode: str = "expected",
    observation_samples: int = 1,
    observation_seed: int = 0,
    figs_dir: str | Path = FIGS_DIR,
) -> list[CombinedTask]:
    """展开所有 (file_prefix x model_spec) 组合为 CombinedTask 列表。

    model_spec 的笛卡尔积维度包括：update_mode, normalization, biases,
    以及由 expand_sigma_prior_model_specs 展开的 sigma_prior 变体。
    组合图是三类面板的合成，因此任务划分跟基础图保持一致。
    """
    tasks: list[CombinedTask] = []
    for file_prefix in file_prefixes:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": _parse_biases_text(biases),
                        "observation_mode": observation_mode,
                        "observation_samples": observation_samples,
                        "observation_seed": observation_seed,
                    }
                    for sigma_spec in expand_sigma_prior_model_specs(
                        base_spec,
                        sigma_prior_mode=sigma_prior_mode,
                        sigma_prior_value=sigma_prior_value,
                    ):
                        sigma_mode = str(sigma_spec["sigma_prior_mode"])
                        sigma_value = float(sigma_spec["sigma_prior_value"])
                        tasks.append(
                            CombinedTask(
                                file_prefix=file_prefix,
                                optimizer=optimizer,
                                output_dir=Path(output_dir),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
                                observation_mode=observation_mode,
                                observation_samples=int(observation_samples),
                                observation_seed=int(observation_seed),
                                fixation_node=int(fixation_node),
                                title=title,
                                trim_largest=int(trim_largest),
                                output_path=_output_path_for_task(
                                    figs_dir,
                                    file_prefix,
                                    optimizer,
                                    update_mode,
                                    normalization,
                                    biases,
                                    sigma_mode,
                                    sigma_value,
                                    observation_mode,
                                    observation_samples,
                                    observation_seed,
                                ),
                            )
                        )
    return tasks


def task_output_exists(task: CombinedTask) -> bool:
    """检查任务对应的输出文件是否已存在（用于跳过已完成的图）。"""
    return task.output_path.exists()


def run_task(task: CombinedTask) -> TaskResult:
    """执行单个 CombinedTask 并返回 TaskResult 记录。

    包含计时，用于汇总 CSV 中的性能统计。
    """
    start = time.perf_counter()
    _print_task_start(
        "plot-combined",
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
        output=task.output_path,
    )
    run_single_combined_task(
        file_prefix=task.file_prefix,
        optimizer=task.optimizer,
        output_dir=task.output_dir,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fixation_node=task.fixation_node,
        title=task.title,
        trim_largest=task.trim_largest,
        output_path=task.output_path,
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
    )
    return TaskResult(
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        observation_mode=task.observation_mode,
        observation_samples=task.observation_samples,
        observation_seed=task.observation_seed,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    """将所有任务结果写入 CSV 汇总文件。"""
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file_prefix",
                "update_mode",
                "normalization",
                "biases",
                "sigma_prior_mode",
                "sigma_prior_value",
                "observation_mode",
                "observation_samples",
                "observation_seed",
                "status",
                "elapsed_seconds",
                "output_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "file_prefix": result.file_prefix,
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
                    "biases": result.biases,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "observation_mode": result.observation_mode,
                    "observation_samples": result.observation_samples,
                    "observation_seed": result.observation_seed,
                    "status": result.status,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "output_path": str(result.output_path),
                }
            )
    return path


def run_grid(
    tasks: list[CombinedTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    """批量调度任务列表，支持并行执行、dry_run（仅预览）和 skip_existing（跳过已存在输出）。

    使用 ProcessPoolExecutor 进行多进程并行，每个进程独立完成一张图的加载与绘制。
    """
    results: list[TaskResult] = []
    runnable: list[CombinedTask] = []
    for task in tasks:
        # 若跳过已存在的输出文件，则标记为 "skipped"
        if skip_existing and task_output_exists(task):
            results.append(
                TaskResult(
                    file_prefix=task.file_prefix,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    observation_mode=task.observation_mode,
                    observation_samples=task.observation_samples,
                    observation_seed=task.observation_seed,
                    output_path=task.output_path,
                    elapsed_seconds=0.0,
                    status="skipped",
                )
            )
            continue
        # dry_run 模式仅打印输出路径，不实际执行
        if dry_run:
            print(task.output_path)
            results.append(
                TaskResult(
                    file_prefix=task.file_prefix,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    observation_mode=task.observation_mode,
                    observation_samples=task.observation_samples,
                    observation_seed=task.observation_seed,
                    output_path=task.output_path,
                    elapsed_seconds=0.0,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        # 多进程并行调度任务
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())
    # 按 (file_prefix, update_mode, normalization, biases, sigma_prior) 排序
    results.sort(
        key=lambda item: (
            item.file_prefix,
            item.update_mode,
            item.normalization,
            item.biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
            item.observation_mode,
            item.observation_samples,
            item.observation_seed,
        )
    )
    write_summary(results, summary_path)
    return 0


# =============================================================================
# 命令行入口
# =============================================================================

def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。

    支持批量输入多个数据前缀（逗号分隔）和多个 model spec 组合。
    组合图会按 task 独立输出。
    批量输入多个前缀和多个 model spec 时，组合图会按 task 独立输出。
    """
    parser = argparse.ArgumentParser(
        description="Plot a combined model diagnostics figure from summary, obs-sigma, and belief-over-time panels."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="eyeMovement_Yaya_20sessions,Xixi,Yaya_mask",
        help="Comma-separated file prefixes.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Only valid when exactly one plot is requested.",
    )
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument(
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node for obs-sigma panels. Use 0 for O, or 1..14 for task nodes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUBJECT_FIT_DIR,
        help="Root directory that contains per-model result subdirectories.",
    )
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        default="separate",
        help="Comma-separated update modes. single,init_sigma,separate are supported.",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        default="raw",
        help="Comma-separated normalization modes. raw,global_scaling,stepwise_zscore are supported.",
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
        default="fixed",
        help="Exploration sigma_prior handling: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=5,
        help="Fixed sigma_prior value used when --sigma-prior-mode includes fixed.",
    )
    parser.add_argument(
        "--observation-mode",
        choices=("expected", "sampled_mean"),
        default="sampled_mean",
        help=(
            "Observation replay mode used by the fitted descriptive results. "
            "Use sampled_mean to read directories with _obs-sampled_mean-nN-seedS suffix."
        ),
    )
    parser.add_argument(
        "--observation-samples",
        type=int,
        default=50,
        help="Number of noisy observations averaged per fixation for sampled_mean result directories.",
    )
    parser.add_argument(
        "--observation-seed",
        type=int,
        default=1236,
        help="Common-random-number seed used by sampled_mean result directories.",
    )
    parser.add_argument("--title", type=str, default="Combined Model Diagnostics")
    parser.add_argument(
        "--trim-largest",
        type=int,
        default=7,
        help="Hide the largest N unique distance values in obs-sigma panels.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    """主入口：解析参数 -> 展开任务 -> 执行（单任务或批量并行）。"""
    parser = _build_parser()
    args = parser.parse_args()
    try:
        file_prefixes = [_normalize_pipeline_prefix(item) for item in _parse_csv_values(args.file_prefixes, "file_prefix")]
        update_modes = _parse_choice_values(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = _parse_choice_values(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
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
        observation_samples = int(args.observation_samples)
        if observation_samples < 1:
            raise ValueError("--observation-samples must be >= 1.")
        observation_seed = int(args.observation_seed)
        if observation_seed < 0:
            raise ValueError("--observation-seed must be non-negative.")
    except ValueError as exc:
        parser.error(str(exc))

    # 预估任务总数（用于校验单任务模式与 --output-path 的兼容性）
    sigma_task_count = 2 if sigma_prior_mode == "both" else 1
    n_tasks = len(file_prefixes) * len(update_modes) * len(normalizations) * len(bias_specs) * sigma_task_count
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    tasks = expand_tasks(
        file_prefixes=file_prefixes,
        optimizer=args.optimizer,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        sigma_prior_mode=sigma_prior_mode,
        sigma_prior_value=sigma_prior_value,
        fixation_node=args.fixation_node,
        title=args.title,
        trim_largest=args.trim_largest,
        observation_mode=args.observation_mode,
        observation_samples=observation_samples,
        observation_seed=observation_seed,
    )
    # 单任务模式：直接执行并返回
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_combined_task(
            file_prefix=task.file_prefix,
            optimizer=task.optimizer,
            output_dir=task.output_dir,
            update_mode=task.update_mode,
            normalization=task.normalization,
            biases=task.biases,
            sigma_prior_mode=task.sigma_prior_mode,
            sigma_prior_value=task.sigma_prior_value,
            fixation_node=task.fixation_node,
            title=f"{args.title}: {task.file_prefix} | {task.update_mode}, {task.normalization}, biases={task.biases}",
            trim_largest=task.trim_largest,
            output_path=output_path,
            observation_mode=task.observation_mode,
            observation_samples=task.observation_samples,
            observation_seed=task.observation_seed,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    # 批量模式：通过 run_grid 并行调度
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=args.summary_path or FIGS_DIR / "combined_diagnostics_parallel_summary.csv",
    )


if __name__ == "__main__":
    raise SystemExit(main())
