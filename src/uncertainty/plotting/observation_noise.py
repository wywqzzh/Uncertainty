# 观测噪声 sigma 可视化脚本
# 绘制观测噪声标准差 σ_obs 随注视点到各目标节点的欧氏距离变化的曲线。
# 使用 additive-power 公式 σ(d)=σ_min+(σ_max-σ_min)(d/dmax)^γ。
# 对于 init_sigma / separate 模式，同时绘制初始化和探索两个阶段的 sigma 曲线；
# 对于 single 模式，仅绘制探索阶段曲线。
# 支持指定注视点节点（0=中心点O，1..14=任务节点）来观察不同视角下的噪声分布。

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any
import types

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from uncertainty.model.primitives import (
    additive_power_obs_noise_sq,
    endpoint_lambda,
    endpoint_sigma0_sigma_max,
    obs_noise_sq,
    sigma_min_max_from_log_fraction,
)
from uncertainty.task import build_geometry
from uncertainty.model.descriptive.params import (
    DESCRIPTIVE_SIGMA_MAX_CAP,
    expand_sigma_prior_model_specs,
    get_update_params,
    normalize_model_spec,
)
from uncertainty.outputs import (
    exploration_params_payload,
    fit_result_path,
    fit_result_stem,
    load_fit_result,
)
from uncertainty.paths import DESCRIPTIVE_FIGURES_DIR, DESCRIPTIVE_OUTPUT_DIR

# 输出目录与绘图常量
FIGS_DIR = DESCRIPTIVE_FIGURES_DIR
SUBJECT_FIT_DIR = DESCRIPTIVE_OUTPUT_DIR
FIX_COLOR = "#d62728"       # 注视点标记颜色


@dataclass(frozen=True)
class ObsSigmaTask:
    """单个观测噪声绘图任务的参数封装，包含注视节点、模型规格、trim 参数等。"""
    file_prefix: str
    optimizer: str
    fit_seed: int
    output_dir: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    fixation_node: int
    title: str
    trim_largest: int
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
    """并行任务开始时输出当前组合，方便追踪每张子图的生成进度。"""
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


def load_exploration_result(params_path: str | Path) -> dict[str, Any]:
    """加载探索阶段拟合参数 payload，校验包含 params 字典。"""
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration result file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration result file must contain a dict, got {type(payload).__name__}."
        )
    if "params" not in payload:
        raise ValueError("Exploration result payload must contain 'params'.")
    params = payload["params"]
    if not isinstance(params, dict):
        raise TypeError("payload['params'] must be a dict.")
    return payload


def _model_spec_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    """从 payload 的 metadata 中提取并规范化模型规格。"""
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or "model_spec" not in metadata:
        return None
    return normalize_model_spec(metadata["model_spec"])


def compute_obs_sigma_profile(
    payload: dict[str, Any],
    fixation_node: int,
    stage: str,
    l: float = 1.0,
) -> dict[str, Any]:
    """根据拟合参数计算给定注视点下各目标节点的观测噪声 sigma。

    参数:
      payload: 探索阶段拟合结果，包含 additive-power 优化参数
      fixation_node: 当前注视节点编号（0 表示中心点 O，1..14 表示任务节点）
      stage: 阶段标识 ("init" 或 "explore")，决定使用哪组噪声端点参数
      l: 几何缩放因子

    返回字典包含：拟合参数、节点坐标、距离、观测噪声 sigma 值等。
    """
    if stage not in {"init", "explore"}:
        raise ValueError(f"stage must be 'init' or 'explore', got {stage!r}.")
    if fixation_node < 0 or fixation_node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {fixation_node}.")

    params = payload["params"]
    metadata = payload.get("metadata", {})
    spec = normalize_model_spec(metadata.get("model_spec"))
    sigma_max_cap = float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP))
    try:
        log_sigma_min, sigma_max_frac, gamma = get_update_params(params, stage, spec)
    except KeyError as exc:
        raise KeyError(
            "Observation-noise plotting requires additive-power parameters "
            "(log_sigma_min_obs/sigma_max_frac_obs/gamma_obs). "
            "This payload was produced by an incompatible older model."
        ) from exc
    sigma_min_obs, sigma_max_obs = sigma_min_max_from_log_fraction(
        log_sigma_min,
        sigma_max_frac,
        sigma_max_cap,
    )
    sigma_prior = float(params.get("sigma_prior", spec["sigma_prior_value"]))

    # 构建任务几何，获取注视节点到各目标节点的距离矩阵
    geom = build_geometry(l=l)

    # 调用核心函数计算观测噪声方差，再开方得 sigma
    noise_sq = additive_power_obs_noise_sq(
        fixation_node=fixation_node,
        dist_matrix=geom["dist_matrix"],
        log_sigma_min=log_sigma_min,
        sigma_max_frac=sigma_max_frac,
        gamma=gamma,
        sigma_max_cap=sigma_max_cap,
    )
    obs_sigma = np.sqrt(noise_sq, dtype=np.float64)
    # 提取注视节点到 14 个任务节点 (索引 1..14) 的距离
    distances = np.asarray(geom["dist_matrix"][fixation_node, 1:15], dtype=np.float64)
    node_ids = np.arange(1, 15, dtype=np.int64)
    coords = np.asarray(geom["node_coords"], dtype=np.float64)

    return {
        "params": params,
        "curve_form": "additive_power",
        "stage": stage,
        "fixation_node": int(fixation_node),
        "log_sigma_min_obs": float(log_sigma_min),
        "sigma_max_frac_obs": float(sigma_max_frac),
        "gamma_obs": float(gamma),
        "sigma_min_obs": float(sigma_min_obs),
        "sigma_max_obs": float(sigma_max_obs),
        "sigma_prior": sigma_prior,
        "node_ids": node_ids,
        "coords": coords,
        "distances": distances,
        "obs_sigma": obs_sigma,
        "dmax": float(np.max(np.asarray(geom["dist_matrix"], dtype=np.float64))),
        "all_coords": np.asarray(geom["all_coords"], dtype=np.float64),
    }


def compute_geometric_endpoint_obs_sigma_profile(
    payload: dict[str, Any],
    fixation_node: int,
    stage: str,
    l: float = 1.0,
) -> dict[str, Any]:
    """Compute the geometric endpoint profile used by the optimal agent."""
    if stage not in {"init", "explore"}:
        raise ValueError(f"stage must be 'init' or 'explore', got {stage!r}.")
    if fixation_node < 0 or fixation_node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {fixation_node}.")
    params = payload["params"]
    eta_obs = float(params[f"eta_obs_{stage}"])
    lambda_frac_obs = float(params[f"lambda_frac_obs_{stage}"])
    lambda_obs = endpoint_lambda(eta_obs, lambda_frac_obs)
    sigma0_obs, sigma_max_obs = endpoint_sigma0_sigma_max(
        eta_obs,
        lambda_frac_obs,
    )
    geom = build_geometry(l=l)
    noise_sq = obs_noise_sq(
        fixation_node,
        geom["dist_matrix"],
        eta_obs,
        lambda_frac_obs,
    )
    return {
        "params": params,
        "curve_form": "geometric_endpoint",
        "stage": stage,
        "fixation_node": int(fixation_node),
        "eta_obs": eta_obs,
        "lambda_frac_obs": lambda_frac_obs,
        "lambda_obs": lambda_obs,
        "sigma0_obs": sigma0_obs,
        "sigma_max_obs": sigma_max_obs,
        "sigma_prior": float(params["sigma_prior"]),
        "node_ids": np.arange(1, 15, dtype=np.int64),
        "coords": np.asarray(geom["node_coords"], dtype=np.float64),
        "distances": np.asarray(
            geom["dist_matrix"][fixation_node, 1:15],
            dtype=np.float64,
        ),
        "obs_sigma": np.sqrt(noise_sq, dtype=np.float64),
        "dmax": float(np.max(np.asarray(geom["dist_matrix"], dtype=np.float64))),
        "all_coords": np.asarray(geom["all_coords"], dtype=np.float64),
    }


def plot_obs_sigma_profile(
    profile: dict[str, Any],
    output_path: str | Path,
    title: str,
    trim_largest: int = 3,
) -> Path:
    """绘制单个观测噪声 profile 的便捷包装函数。内部调用 plot_obs_sigma_profiles。"""
    return plot_obs_sigma_profiles([profile], output_path, title, trim_largest=trim_largest)


def _plot_obs_sigma_profile_on_axis(
    ax: plt.Axes,
    profile: dict[str, Any],
    title: str,
    trim_largest: int,
) -> None:
    """在给定的 matplotlib 轴上绘制单个观测噪声 profile。

    绘制逻辑：
      1. 提取注视节点、距离和 additive-power 参数
      2. 对距离去重并排序，可选项去除最大的 trim_largest 个距离值
      3. 按 additive-power 公式计算并绘制曲线
      4. 标注参数值和阶段信息
    """
    fixation_node = int(profile["fixation_node"])
    distances = np.asarray(profile["distances"], dtype=np.float64)
    sigma_max_obs = float(profile["sigma_max_obs"])
    dmax = float(profile["dmax"])
    sigma_prior = profile.get("sigma_prior")
    stage = str(profile["stage"])
    curve_form = str(profile.get("curve_form", "additive_power"))

    # 对距离去重排序（12 位小数精度），可选去除最大的 N 个以缩短 x 轴
    unique_distances = np.unique(np.round(distances, decimals=12))
    if trim_largest > 0 and unique_distances.size > trim_largest:
        unique_distances = unique_distances[: unique_distances.size - trim_largest]

    if curve_form == "additive_power":
        gamma_obs = float(profile["gamma_obs"])
        sigma_min_obs = float(profile["sigma_min_obs"])
        sigma_values = sigma_min_obs + (sigma_max_obs - sigma_min_obs) * (
            unique_distances / dmax
        ) ** gamma_obs
        parameter_text = (
            rf"$\sigma_{{min}}={sigma_min_obs:.3f}$, "
            rf"$\sigma_{{max}}={sigma_max_obs:.3f}$, $\gamma={gamma_obs:.3f}$"
        )
    elif curve_form == "geometric_endpoint":
        eta_obs = float(profile["eta_obs"])
        lambda_obs = float(profile["lambda_obs"])
        sigma0_obs = float(profile["sigma0_obs"])
        sigma_values = np.exp(eta_obs + lambda_obs * (unique_distances / dmax))
        parameter_text = (
            rf"$\sigma_0={sigma0_obs:.3f}$, $\sigma_{{max}}={sigma_max_obs:.3f}$"
        )
    else:
        raise ValueError(f"Unknown observation-noise curve_form {curve_form!r}.")
    true_profile = profile.get("true_profile")

    # 绘制 sigma 曲线
    ax.plot(
        unique_distances,
        sigma_values,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=5.5,
    )
    if true_profile is not None:
        if curve_form == "additive_power":
            true_parameter_text = (
                rf"true: $\sigma_{{min}}={float(true_profile['sigma_min_obs']):.3f}$, "
                rf"$\sigma_{{max}}={float(true_profile['sigma_max_obs']):.3f}$, "
                rf"$\gamma={float(true_profile['gamma_obs']):.3f}$"
            )
        else:
            true_parameter_text = (
                rf"true: $\sigma_0={float(true_profile['sigma0_obs']):.3f}$, "
                rf"$\sigma_{{max}}={float(true_profile['sigma_max_obs']):.3f}$"
            )
        ax.text(
            0.03,
            0.83 if stage == "init" else 0.97,
            true_parameter_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.92),
        )

    # 轴标签与样式
    ax.set_xlabel("Euclidean distance from current fixation")
    ax.set_ylabel(r"$\sigma_{obs}$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.3)

    # 标题包含注视点、阶段、参数值
    fixation_label = "O" if fixation_node == 0 else str(fixation_node)
    ax.set_title(
        f"{title} ({stage}, fix={fixation_label})\n"
        + parameter_text,
        fontsize=12.5,
    )
    ax.set_xticks(unique_distances)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.tick_params(axis="x", labelsize=8.5, pad=4)
    ax.set_xlim(left=max(0.0, float(unique_distances.min()) - 0.05), right=float(unique_distances.max()) + 0.05)

    # init 阶段额外显示 sigma_prior 参数
    if stage == "init":
        if sigma_prior is None:
            raise KeyError("init stage profile must contain 'sigma_prior'.")
        ax.text(
            0.03,
            0.97,
            rf"exploration parameter: $\sigma_{{prior}}={float(sigma_prior):.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.92),
        )


def plot_obs_sigma_profiles(
    profiles: list[dict[str, Any]],
    output_path: str | Path,
    title: str,
    trim_largest: int = 3,
) -> Path:
    """绘制一个或多个观测噪声 profile 并排显示（例如 init 和 explore 阶段并列）。"""
    if not profiles:
        raise ValueError("profiles must be non-empty.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    n_profiles = len(profiles)
    # 水平并排子图，每个 profile 一个轴
    fig, axes = plt.subplots(
        1,
        n_profiles,
        figsize=(7.6 * n_profiles, 5.2),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, profile in zip(axes[0], profiles, strict=True):
        _plot_obs_sigma_profile_on_axis(ax, profile, title, trim_largest)

    if n_profiles > 1:
        fig.suptitle(title, fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _stages_for_update_mode(update_mode: str) -> tuple[str, ...]:
    """根据 update_mode 返回需要绘制的阶段列表。
    single 模式仅绘制 explore 阶段；init_sigma 和 separate 模式绘制 init + explore 两个阶段。
    """
    if update_mode == "single":
        return ("explore",)
    if update_mode in {"init_sigma", "separate"}:
        return ("init", "explore")
    raise ValueError(f"Unknown update_mode {update_mode!r}.")


def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    fixation_node: int,
    fit_seed: int,
) -> Path:
    """根据任务参数构建输出 PNG 文件的完整路径。注视点 0 显示为 O，其余为数字。"""
    fixation_label = "O" if fixation_node == 0 else str(fixation_node)
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(figs_dir) / (
        f"{fit_result_stem(file_prefix, optimizer, model_spec, fit_seed)}__obs_sigma_fix{fixation_label}.png"
    )


def run_single_obs_sigma_task(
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
    fit_seed: int = 1234,
) -> Path:
    """执行单个观测噪声图任务：加载参数，计算 profile 并生成图片。

    流程：
      1. 加载探索阶段拟合参数
      2. 读取 payload 中的模型规格以确定实际的 update_mode
      3. 为每个阶段计算观测噪声 profile
      4. 并排绘制各阶段的 sigma 曲线
    """
    result_path = _fit_result_path_from_prefix(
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
    payload = exploration_params_payload(load_fit_result(result_path))
    payload_model_spec = _model_spec_from_payload(payload)
    # 以 payload 中存储的实际 update_mode 为准
    effective_update_mode = update_mode
    if payload_model_spec is not None:
        effective_update_mode = str(payload_model_spec["update_mode"])
    profiles = [
        compute_obs_sigma_profile(
            payload=payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        for stage in _stages_for_update_mode(effective_update_mode)
    ]
    return plot_obs_sigma_profiles(
        profiles,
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
    figs_dir: str | Path = FIGS_DIR,
    fit_seed: int = 1234,
) -> list[ObsSigmaTask]:
    # 每个 task 对应一张 obs_sigma 图，按数据前缀和 model spec 展开。
    """根据参数网格展开生成所有 ObsSigmaTask 对象列表。"""
    tasks: list[ObsSigmaTask] = []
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
                            ObsSigmaTask(
                                file_prefix=file_prefix,
                                optimizer=optimizer,
                                fit_seed=int(fit_seed),
                                output_dir=Path(output_dir),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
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
                                    fixation_node,
                                    fit_seed,
                                ),
                            )
                        )
    return tasks


def task_output_exists(task: ObsSigmaTask) -> bool:
    """检查任务输出图片是否已存在，用于跳过已有结果的增量生成。"""
    return task.output_path.exists()


def run_task(task: ObsSigmaTask) -> TaskResult:
    """在并行进程中执行单个 ObsSigmaTask，记录耗时并返回 TaskResult。"""
    start = time.perf_counter()
    _print_task_start(
        "plot-obs-sigma",
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fixation_node=task.fixation_node,
        output=task.output_path,
    )
    run_single_obs_sigma_task(
        file_prefix=task.file_prefix,
        optimizer=task.optimizer,
        output_dir=task.output_dir,
        fit_seed=task.fit_seed,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fixation_node=task.fixation_node,
        title=task.title,
        trim_largest=task.trim_largest,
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
    tasks: list[ObsSigmaTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
) -> int:
    """并行或顺序执行一组观测噪声绘图任务，支持 dry-run、跳过已有输出和并行 worker 控制。

    执行流程：
      1. 遍历任务，已有输出则标记 skipped，dry-run 时仅打印路径
      2. 剩余任务通过 ProcessPoolExecutor 并行执行
      3. 结果排序后写入 CSV 汇总
    """
    results: list[TaskResult] = []
    runnable: list[ObsSigmaTask] = []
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
    # 允许一次输入多个前缀和多个 model spec，输出文件按 task 单独保存。
    """构建命令行参数解析器。支持多数据前缀、多模型规格、多注视节点的批量扫描。"""
    parser = argparse.ArgumentParser(
        description="Plot observation sigma as a function of fixation position and distance."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated file prefixes.",
    )
    parser.add_argument(
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node in geometry index space. Use 0 for the center point O, or 1..14 for task nodes.",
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
        help="Optimizer suffix used to resolve fitted result files.",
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
        default="Observation Sigma Profile",
        help="Figure title.",
    )
    parser.add_argument(
        "--trim-largest",
        type=int,
        default=9,
        help="Hide the largest N unique distance values on the x-axis. Defaults to 3.",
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

    # 计算任务总数，单任务时走快速路径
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
        fit_seed=args.fit_seed,
    )
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_obs_sigma_task(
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
            output_path=output_path,
            fit_seed=task.fit_seed,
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
