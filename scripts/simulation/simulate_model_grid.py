# ============================================================================
# 仿真数据集生成脚本 —— 网格化参数扫描
#
# 功能：
#   1. 读取清洗后的真实实验数据（joblib 格式），获取每 trial 的 node_rewards
#      作为仿真输入
#   2. 用给定的模型参数（exploration 参数 + choice 参数）在固定探索长度下
#      重新生成注视序列（fixation_seq）和最终选择路径（chosen_path）
#   3. 对 update_mode × normalization × bias 组合的完整笛卡尔积网格，
#      批量生成多套仿真数据集
#   4. 支持多数据集 + 多子进程并行执行 + 跳过已存在结果 + dry-run 预览
#
# 输出：
#   data/simulation/<model_spec_suffix>/<dataset>_sim_clean.joblib  —— 仿真 DataFrame
#   data/simulation/<model_spec_suffix>/<dataset>_sim_metadata.joblib —— 仿真元信息
#   data/simulation/simulation_summary.csv                             —— 汇总表
#
# 使用方法：
#   # 单任务模式（仅一个参数组合时直接调用子进程）
#   python scripts/simulation/simulate_model_grid.py \\
#       --datasets Yaya_mask --update-mode separate \\
#       --normalization stepwise_zscore --biases side,switch
#
#   # 网格扫描模式（默认展开全部组合，多进程并行）
#   python scripts/simulation/simulate_model_grid.py
#
#   # 仅预览将要执行的命令（dry-run）
#   python scripts/simulation/simulate_model_grid.py --dry-run
# ============================================================================

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import sys
import types
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


# 项目根目录：支持在任意工作目录下运行此脚本
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

# 从 uncertainty.model 层导入核心计算函数
from uncertainty.model.primitives import (  # noqa: E402
    bayesian_update,           # 贝叶斯更新 mu/sigma
    compute_path_stats,        # 计算各路径的 mu/sigma 汇总统计量
)
from uncertainty.model.descriptive.generative import (  # noqa: E402
    build_choice_continuous_regressors,    # 构建 choice 阶段连续回归量
    build_exploration_continuous_regressors,  # 构建 exploration 阶段连续回归量
    choice_prob,               # 计算各路径的选择概率
    fixation_prob,             # 计算各节点的注视概率
)
from uncertainty.model.descriptive.generative import _get_update_params, init_belief  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.model.descriptive.params import (  # noqa: E402
    model_spec_suffix,         # 将 model_spec 转为目录后缀字符串
    normalize_model_spec,      # 标准化 model_spec 字典
)
from uncertainty.model.descriptive.generative import zscore_matrix_columns  # noqa: E402


# 输入/输出目录约定
DATA_DIR = PROJECT_ROOT / "data"
SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"

# Choice 阶段默认参数（β_choice_v：价值权重，β_choice_u：不确定性权重）
DEFAULT_CHOICE_PARAMS = {"beta_choice_v": 4.0, "beta_choice_u": -2}

# 限制 BLAS/NumPy 线程数，避免多进程并行时线程过度竞争导致性能下降
THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


# ============================================================================
# 函数：default_simulation_explore_params
# 输入：model_spec 字典（未经标准化）
# 输出：exploration 参数的完整字典
# 功能：定义仿真时使用的 exploration"真实参数"。
#
# 说明：
#   - 这个函数是仿真参数的唯一真实来源，与 fit.py 中的拟合初值完全解耦
#   - 根据 update_mode 使用不同的参数集合（sigma_min / alpha_obs 前缀不同）
#   - 根据 enabled_biases 添加相应的 bias 参数（beta_side, beta_switch, beta_class*）
# ============================================================================
def default_simulation_explore_params(model_spec: dict) -> dict[str, float]:
    """仿真专用 exploration 参数；用户需要改生成模型时只改这里。

    这些数值不再从 `model.fit` 读取，避免"拟合默认初值"和"仿真真实参数"
    被隐式绑定。返回键必须覆盖当前 model_spec 下前向计算会用到的参数。
    """
    spec = normalize_model_spec(model_spec)
    # 基础参数：先验均值、先验标准差、价值/不确定性/距离权重
    params: dict[str, float] = {
        "mu_prior": 3.5,    # matches model.batch.EXPLORE_FIXED_MU_PRIOR
        "sigma_prior": 10.0,
        "beta_v": 2.0,
        "beta_u": 4,
        "beta_d": 0.5,
    }

    # 根据 update_mode 添加相应前缀的 sigma_min 和 alpha_obs 参数
    if spec["update_mode"] == "single":
        # 单阶段模式：探索和初始化共用同一组超参数
        params.update(
            {
                "sigma_min": 2,
                "alpha_obs": 2,
            }
        )
    elif spec["update_mode"] == "init_sigma":
        # init_sigma 模式：sigma_min 分 init/explore 两组，alpha_obs 共用
        params.update(
            {
                "sigma_min_init": 1,
                "sigma_min_explore": 2,
                "alpha_obs": 2.0,
            }
        )
    else:
        # separate 模式（默认）：sigma_min 和 alpha_obs 都分 init/explore 两组
        params.update(
            {
                "sigma_min_init": 1,
                "alpha_obs_init": 2,
                "sigma_min_explore": 2,
                "alpha_obs_explore": 2.5,
            }
        )

    # 根据 enabled_biases 添加额外的 bias 参数
    enabled_biases = set(spec["enabled_biases"])
    if "side" in enabled_biases:
        params["beta_side"] = 0.3
    if "switch" in enabled_biases:
        params["beta_switch"] = -0.8
    if "class" in enabled_biases:
        params["beta_class1"] = 2.1
        params["beta_class2"] = 1.4
        params["beta_class3"] = 1.0
    return params


# ============================================================================
# 数据类：SimulationTask
# 描述：网格扫描中的一个独立仿真任务
#
# 字段说明：
#   dataset           - 数据集名称（已标准化，如 "Yaya_mask"）
#   update_mode       - 更新模式（single / init_sigma / separate）
#   normalization     - 标准化模式（raw / global_scaling / stepwise_zscore）
#   biases            - bias 组合字符串（如 "side,switch,class"）
#   exploration_length - 仿真中每 trial 的固定探索步数
#   seed              - 随机种子（数据集索引偏移后的种子）
#   command           - 子进程命令行（用于并行执行）
#   log_path          - 日志文件路径
#   data_path         - 仿真数据文件路径（.joblib）
#   metadata_path     - 仿真元信息文件路径（.joblib）
# ============================================================================
@dataclass(frozen=True)
class SimulationTask:
    dataset: str
    update_mode: str
    normalization: str
    biases: str
    exploration_length: int
    seed: int
    command: tuple[str, ...]
    log_path: Path
    data_path: Path
    metadata_path: Path


# ============================================================================
# 数据类：TaskResult
# 描述：单个仿真任务的执行结果
#
# 字段说明：
#   returncode       - 子进程退出码（0 = 成功）
#   elapsed_seconds  - 执行耗时
#   status           - 状态（ok / failed / skipped / dry_run）
# ============================================================================
@dataclass(frozen=True)
class TaskResult:
    dataset: str
    update_mode: str
    normalization: str
    biases: str
    returncode: int
    elapsed_seconds: float
    log_path: Path
    status: str


# ---------------------------------------------------------------------------
# 函数：_print_task_start
# 功能：并行任务启动时打印上下文信息，便于排查卡住的是哪一组参数
# ---------------------------------------------------------------------------
def _print_task_start(prefix: str, **items: object) -> None:
    """并行任务启动时打印上下文，便于排查卡住的是哪一组参数。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


# ---------------------------------------------------------------------------
# 函数：_normalize_dataset_name
# 输入：数据集名称字符串
# 输出：标准化后的简洁名称（去除 _clean.joblib / .joblib / _clean 后缀）
# 功能：统一数据集命名，避免因文件后缀导致同一数据集被识别为不同数据集
# ---------------------------------------------------------------------------
def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    if name.endswith("_clean.joblib"):
        name = name[: -len("_clean.joblib")]
    elif name.endswith(".joblib"):
        name = name[: -len(".joblib")]
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    return name


# ---------------------------------------------------------------------------
# 函数：parse_csv_values
# 输入：逗号分隔的字符串 value、标签 label
# 输出：去除空白后的字符串列表
# 功能：将命令行传入的逗号分隔参数解析为列表
# 例如："single,separate" → ["single", "separate"]
# ---------------------------------------------------------------------------
def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


# ---------------------------------------------------------------------------
# 函数：parse_datasets
# 输入：逗号分隔的数据集名称字符串
# 输出：标准化后的数据集名称列表
# 功能：解析 --datasets 参数，并对每个名称做标准化
# ---------------------------------------------------------------------------
def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


# ---------------------------------------------------------------------------
# 函数：parse_choice_list
# 输入：逗号分隔的选项字符串、合法值元组、标签
# 输出：验证后的选项列表
# 功能：解析并校验命令行参数，确保所有选项都在合法范围内
# 用于 --update-mode / --normalization 等枚举参数
# ---------------------------------------------------------------------------
def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


# ---------------------------------------------------------------------------
# 函数：parse_bias_specs
# 输入：分号分隔的 bias 规格字符串（每组是逗号分隔的 bias 类型）
# 输出：bias 规格的字符串列表
# 功能：解析 --biases 参数
# 例如："side,switch;side,switch,class" → ["side,switch", "side,switch,class"]
# ---------------------------------------------------------------------------
def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


# ---------------------------------------------------------------------------
# 函数：parse_exploration_lengths
# 输入：探索长度字符串、数据集列表
# 输出：{dataset: length} 字典
# 功能：解析 --exploration-lengths 参数
#   - 若只提供一个值，所有数据集共用该值
#   - 若提供多个值，必须与数据集一一对应
# ---------------------------------------------------------------------------
def parse_exploration_lengths(lengths: str, datasets: list[str]) -> dict[str, int]:
    raw_values = [int(item) for item in parse_csv_values(lengths, "exploration_length")]
    if any(value < 0 for value in raw_values):
        raise ValueError("exploration lengths must be non-negative.")
    if len(raw_values) == 1:
        return {dataset: int(raw_values[0]) for dataset in datasets}
    if len(raw_values) != len(datasets):
        raise ValueError(
            "--exploration-lengths must contain either one value or one value per dataset."
        )
    return {dataset: int(value) for dataset, value in zip(datasets, raw_values, strict=True)}


# ---------------------------------------------------------------------------
# 函数：parse_biases
# 输入：bias 字符串（如 "side,switch,class" 或 "none"）
# 输出：去重后的 bias 类型元组（可能为空）
# 功能：将 bias 字符串解析为标准化元组
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 函数：resolve_source_path
# 输入：数据集名称、数据目录
# 输出：清洗后数据的 joblib 文件路径
# 功能：根据数据集名称构建 {dataset}_clean.joblib 路径并验证文件存在
# ---------------------------------------------------------------------------
def resolve_source_path(dataset: str, data_dir: str | Path) -> Path:
    path = Path(data_dir) / f"{_normalize_dataset_name(dataset)}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find source clean joblib: {path}")
    return path


# ---------------------------------------------------------------------------
# 函数：_ensure_trial_uid_column
# 输入：DataFrame（可能缺少 trial_uid 列）
# 输出：保证含有 trial_uid 列的 DataFrame 副本
# 功能：如果 DataFrame 没有 trial_uid 列则自动添加（从 1 开始的整数序列）
# ---------------------------------------------------------------------------
def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        return df.copy()
    out = df.copy().reset_index(drop=True)
    out.insert(0, "trial_uid", np.arange(1, len(out) + 1, dtype=np.int64))
    return out


# ============================================================================
# 函数：get_simulation_params
# 输入：数据集名称、model_spec 字典
# 输出：(explore_params, choice_params) 元组
# 功能：为指定数据集和模型规格返回仿真参数。
#
# 说明：
#   - 这是仿真参数的集中配置点，可以在这里按数据集手动调参
#   - 默认使用 default_simulation_explore_params 和 DEFAULT_CHOICE_PARAMS
#   - 注释中已给出按数据集/update_mode 覆盖参数的示例
# ============================================================================
def get_simulation_params(dataset: str, model_spec: dict) -> tuple[dict[str, float], dict[str, float]]:
    """Edit this function to set simulation parameters for each dataset/model."""
    spec = normalize_model_spec(model_spec)
    explore_params = default_simulation_explore_params(spec)

    # Manual tuning examples:
    # if dataset == "Yaya_mask" and spec["update_mode"] == "separate":
    #     explore_params["beta_u"] = 2.0
    #     explore_params["beta_v"] = 0.5
    choice_params = dict(DEFAULT_CHOICE_PARAMS)
    return explore_params, choice_params


# ---------------------------------------------------------------------------
# 函数：_choice_index_to_path
# 输入：路径索引（0-7）、合法路径迭代器
# 输出：对应的三步路径元组
# 功能：将从 softmax 采样得到的路径索引映射回实际的节点路径
# 因为 choice_prob 返回的是 8 条合法路径上的概率分布，索引 0..7 对应
# 第 0..7 条路径
# ---------------------------------------------------------------------------
def _choice_index_to_path(chosen_idx: int, legal_paths: Iterable[tuple[int, int, int]]) -> tuple[int, int, int]:
    return tuple(int(node) for node in list(legal_paths)[int(chosen_idx)])


# ============================================================================
# 函数：simulate_trial_fixed_length
# 输入：
#   node_rewards   - 长度为 14 的节点价值数组（来自真实数据的 node_rewards）
#   explore_params - exploration 阶段参数字典
#   choice_params  - choice 阶段参数字典
#   geom           - 几何结构字典（dist_matrix / path_indices / legal_paths 等）
#   model_spec     - 模型规格字典
#   exploration_length - 固定探索步数
#   rng            - NumPy 随机数生成器
#   normalization_stats - global_scaling 所需的归一化统计量（可选）
#
# 输出：字典，包含：
#   fixation_seq           - 仿真生成的注视节点序列 [1..14]
#   chosen_path            - 仿真生成的最终选择路径
#   choice_index           - 路径索引 (0..7)
#   fix_prob_seq           - 每步的注视概率分布序列
#   choice_probs           - 最终选择阶段的路径概率分布
#   raw_exploration_features - 探索阶段每步的原始特征矩阵
#   raw_choice_features    - 选择阶段的原始特征矩阵
#   final_mu_path          - 最终各路径的价值后验均值
#   final_sigma_path       - 最终各路径的价值后验标准差
#
# 功能：在固定探索长度下模拟单个 trial 的完整前向过程。
#   1. 初始化 belief (mu, sigma)
#   2. 循环 exploration_length 步：
#      a. 计算当前 belief 下各节点的注视概率
#      b. 按概率采样下一个注视节点
#      c. 用采样节点的价值观测更新 belief（贝叶斯更新）
#   3. 最后计算各路径的 choice 概率并采样最终路径
# ============================================================================
def simulate_trial_fixed_length(
    node_rewards: np.ndarray,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    geom: dict,
    model_spec: dict,
    exploration_length: int,
    rng: np.random.Generator,
    normalization_stats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    spec = normalize_model_spec(model_spec)
    if spec["normalization"] == "global_scaling" and normalization_stats is None:
        raise ValueError("global_scaling simulation requires normalization_stats.")
    if exploration_length < 0:
        raise ValueError("exploration_length must be non-negative.")

    # 从几何结构中提取必要的矩阵
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)       # 节点间距离矩阵 (15×15)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)       # 路径→节点索引映射
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64) # 左侧节点 mask
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)  # 位置类别索引

    # 步骤 1：初始化 belief 和更新参数
    mu, sigma = init_belief(node_rewards, dist_matrix, explore_params, spec)
    sigma_min_explore, alpha_obs_explore = _get_update_params(explore_params, "explore", spec)
    current_fixation = 0  # 初始注视位置为 O 点（索引 0）
    fixation_seq: list[int] = []
    fix_prob_seq: list[np.ndarray] = []
    raw_exploration_features: list[np.ndarray] = []

    # 步骤 2：固定长度的探索循环
    for _ in range(int(exploration_length)):
        # 2a. 构建当前 belief 下的探索特征
        raw_features = build_exploration_continuous_regressors(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
        )
        raw_exploration_features.append(raw_features)
        # 2b. 计算各节点的注视概率
        prob = fixation_prob(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
            side_left_mask,
            position_class_index,
            float(explore_params["beta_v"]),
            float(explore_params["beta_u"]),
            float(explore_params["beta_d"]),
            float(explore_params.get("beta_side", 0.0)),
            float(explore_params.get("beta_switch", 0.0)),
            float(explore_params.get("beta_class1", 0.0)),
            float(explore_params.get("beta_class2", 0.0)),
            float(explore_params.get("beta_class3", 0.0)),
            model_spec=spec,
            global_mean=None if normalization_stats is None else normalization_stats.get("exploration_mean"),
            global_std=None if normalization_stats is None else normalization_stats.get("exploration_std"),
        )
        # 2c. 按概率采样注视节点（节点编号 1..14）
        fixation_node = int(rng.choice(14, p=prob)) + 1
        fixation_seq.append(fixation_node)
        fix_prob_seq.append(prob)
        # 2d. 贝叶斯更新 belief
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node,
            node_rewards,
            dist_matrix,
            sigma_min_explore,
            alpha_obs_explore,
        )
        current_fixation = fixation_node

    # 步骤 3：Choice 阶段 —— 计算各路径的选择概率并采样
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    raw_choice_features = build_choice_continuous_regressors(mu_path, sigma_path)
    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        model_spec=spec,
        global_mean=None if normalization_stats is None else normalization_stats.get("choice_mean"),
        global_std=None if normalization_stats is None else normalization_stats.get("choice_std"),
    )
    chosen_idx = int(rng.choice(8, p=choice_probs))
    return {
        "fixation_seq": fixation_seq,
        "chosen_path": _choice_index_to_path(chosen_idx, geom["legal_paths"]),
        "choice_index": chosen_idx,
        "fix_prob_seq": fix_prob_seq,
        "choice_probs": choice_probs,
        "raw_exploration_features": raw_exploration_features,
        "raw_choice_features": raw_choice_features,
        "final_mu_path": mu_path,
        "final_sigma_path": sigma_path,
    }


# ---------------------------------------------------------------------------
# 函数：_compute_normalization_stats
# 输入：pilot_results 列表（每个元素是 simulate_trial_fixed_length 的返回字典）
# 输出：包含 exploration_mean/std 和 choice_mean/std 的字典
# 功能：从 pilot 仿真结果中收集所有特征向量，拼接后计算全局均值和标准差
# 用于 global_scaling 归一化模式的两步过程（pilot → 正式仿真）
# ---------------------------------------------------------------------------
def _compute_normalization_stats(pilot_results: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    # 收集所有 trial 所有步的探索特征矩阵
    exploration_rows = [
        features.reshape(-1, 3)
        for result in pilot_results
        for features in result["raw_exploration_features"]
    ]
    if exploration_rows:
        _, exploration_mean, exploration_std = zscore_matrix_columns(np.vstack(exploration_rows))
    else:
        # 空探索序列时使用退化值
        exploration_mean = np.zeros(3, dtype=np.float64)
        exploration_std = np.ones(3, dtype=np.float64)
    # 收集所有 trial 的选择特征
    choice_rows = [np.asarray(result["raw_choice_features"], dtype=np.float64) for result in pilot_results]
    _, choice_mean, choice_std = zscore_matrix_columns(np.vstack(choice_rows))
    return {
        "exploration_mean": exploration_mean,
        "exploration_std": exploration_std,
        "choice_mean": choice_mean,
        "choice_std": choice_std,
    }


# ============================================================================
# 函数：simulate_dataframe
# 输入：
#   df                - 真实数据的 DataFrame（提供 node_rewards 等输入）
#   dataset           - 数据集名称
#   explore_params    - exploration 参数
#   choice_params     - choice 参数
#   model_spec        - 模型规格
#   exploration_length - 固定探索步数
#   seed              - 随机种子
#
# 输出：(仿真 DataFrame, 元信息字典)
#
# 功能：对整个 DataFrame 逐 trial 进行仿真，生成完整的仿真数据集。
#
# global_scaling 模式的处理流程：
#   1. 先以 normalization="raw" 模式跑一遍（pilot pass），收集所有 trial
#      的特征向量
#   2. 用 pilot pass 的结果计算全局归一化统计量
#   3. 再以 normalization="global_scaling" 模式重跑正式仿真
#
# 仿真 DataFrame 保留原始数据的 trial_uid、node_rewards 等字段，同时
# 用仿真结果覆盖 fixation_seq 和 chosen_path，并附加仿真专用的元数据列
# ============================================================================
def simulate_dataframe(
    df: pd.DataFrame,
    dataset: str,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    model_spec: dict,
    exploration_length: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = _ensure_trial_uid_column(df)
    spec = normalize_model_spec(model_spec)
    geom = build_geometry(l=1.0)
    rng = np.random.default_rng(seed)

    normalization_stats = None
    if spec["normalization"] == "global_scaling":
        # 先用 raw 轨迹跑一遍，收集全局归一化所需的均值/方差。
        # 真实仿真再使用这组统计量，避免"先归一化再决定探索位置"的循环依赖。
        pilot_rng = np.random.default_rng(seed)
        pilot_spec = dict(spec)
        pilot_spec["normalization"] = "raw"
        pilot_results = [
            simulate_trial_fixed_length(
                node_rewards=np.asarray(row.node_rewards, dtype=np.float64),
                explore_params=explore_params,
                choice_params=choice_params,
                geom=geom,
                model_spec=pilot_spec,
                exploration_length=exploration_length,
                rng=pilot_rng,
            )
            for row in source.itertuples(index=False)
        ]
        normalization_stats = _compute_normalization_stats(pilot_results)

    # 正式仿真：逐 trial 生成注视序列和最终选择路径
    rows = []
    for row in source.itertuples(index=False):
        result = simulate_trial_fixed_length(
            node_rewards=np.asarray(row.node_rewards, dtype=np.float64),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=geom,
            model_spec=spec,
            exploration_length=exploration_length,
            rng=rng,
            normalization_stats=normalization_stats,
        )
        out_row = row._asdict()
        # 记录仿真来源和参数，便于后续追溯
        out_row["source_dataset"] = dataset
        out_row["source_trial_uid"] = int(row.trial_uid)
        out_row["fixation_seq"] = list(result["fixation_seq"])
        out_row["chosen_path"] = tuple(result["chosen_path"])
        out_row["trial_error"] = 0       # 仿真数据没有行为错误
        out_row["simulation_update_mode"] = spec["update_mode"]
        out_row["simulation_normalization"] = spec["normalization"]
        out_row["simulation_biases"] = ",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none"
        out_row["exploration_length"] = int(exploration_length)
        out_row["sim_fix_prob_seq"] = result["fix_prob_seq"]
        out_row["sim_choice_probs"] = result["choice_probs"]
        rows.append(out_row)

    # 构建元信息，记录仿真时的全部参数配置
    metadata = {
        "dataset": dataset,
        "n_trials": int(len(rows)),
        "seed": int(seed),
        "exploration_length": int(exploration_length),
        "model_spec": spec,
        "explore_params": dict(explore_params),
        "choice_params": dict(choice_params),
        "normalization_stats": normalization_stats,
    }
    return pd.DataFrame(rows), metadata


# ---------------------------------------------------------------------------
# 函数：output_paths
# 输入：数据集名称、输出根目录、model_spec
# 输出：(数据文件路径, 元数据文件路径)
# 功能：根据 model_spec_suffix 构建模型规格子目录下的输出文件路径
# 文件命名格式：<dataset>_sim_clean.joblib / <dataset>_sim_metadata.joblib
# ---------------------------------------------------------------------------
def output_paths(dataset: str, output_dir: str | Path, model_spec: dict) -> tuple[Path, Path]:
    result_dir = Path(output_dir) / model_spec_suffix(model_spec)
    return (
        result_dir / f"{_normalize_dataset_name(dataset)}_sim_clean.joblib",
        result_dir / f"{_normalize_dataset_name(dataset)}_sim_metadata.joblib",
    )


# ============================================================================
# 函数：run_single_simulation
# 输入：数据集名称、数据目录、输出目录、各模型规格参数
# 输出：(数据文件路径, 元数据文件路径)
# 功能：完成单个参数组合的完整仿真流程，包括：
#   1. 从 joblib 加载源 DataFrame
#   2. 解析/标准化模型规格
#   3. 获取仿真参数
#   4. 执行仿真
#   5. 保存结果和元信息到磁盘
# ============================================================================
def run_single_simulation(
    dataset: str,
    data_dir: str | Path,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    exploration_length: int,
    seed: int,
) -> tuple[Path, Path]:
    # 加载真实数据作为仿真输入
    source_path = resolve_source_path(dataset, data_dir)
    df = joblib.load(source_path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Source joblib must contain a DataFrame, got {type(df).__name__}.")
    # 标准化模型规格
    spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
        }
    )
    # 获取仿真参数
    explore_params, choice_params = get_simulation_params(dataset, spec)
    _print_task_start(
        "simulate",
        dataset=_normalize_dataset_name(dataset),
        update_mode=spec["update_mode"],
        normalization=spec["normalization"],
        biases=",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none",
        exploration_length=int(exploration_length),
        seed=int(seed),
    )
    # 执行仿真
    sim_df, metadata = simulate_dataframe(
        df=df,
        dataset=dataset,
        explore_params=explore_params,
        choice_params=choice_params,
        model_spec=spec,
        exploration_length=int(exploration_length),
        seed=int(seed),
    )
    # 保存结果
    data_path, metadata_path = output_paths(dataset, output_dir, spec)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sim_df, data_path, compress=3)
    joblib.dump(metadata, metadata_path, compress=3)
    print(f"Saved simulation data: {data_path}")
    print(f"Saved simulation metadata: {metadata_path}")
    return data_path, metadata_path


# ---------------------------------------------------------------------------
# 函数：_safe_log_stem
# 功能：生成安全的日志文件 stem，将路径分隔符和逗号替换为安全字符
# ---------------------------------------------------------------------------
def _safe_log_stem(
    dataset: str,
    update_mode: str,
    normalization: str,
    biases: str,
) -> str:
    safe_dataset = _normalize_dataset_name(dataset).replace("/", "_").replace("\\", "_")
    safe_biases = str(biases).replace(",", "-").replace(";", "-")
    return f"{safe_dataset}__{update_mode}__{normalization}__{safe_biases}"


# ---------------------------------------------------------------------------
# 函数：_limited_env
# 功能：返回限制了 BLAS 线程数的环境变量副本
# 原因：多进程并行时，每个子进程限制为单线程 BLAS，避免线程竞争导致性能下降
# ---------------------------------------------------------------------------
def _limited_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


# ---------------------------------------------------------------------------
# 函数：default_max_workers
# 输入：任务总数
# 输出：建议的最大并行工作线程数
# 功能：启发式计算并行度 = min(任务数, CPU 核数 / 2)，至少为 1
# ---------------------------------------------------------------------------
def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


# ---------------------------------------------------------------------------
# 函数：build_simulation_command
# 功能：构造子进程命令行参数元组，用于并行执行仿真任务
# 说明：将当前脚本作为子进程调用，传入指定数据集和参数组合
# ---------------------------------------------------------------------------
def build_simulation_command(
    script_path: str | Path,
    dataset: str,
    data_dir: str | Path,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    exploration_length: int,
    seed: int,
) -> tuple[str, ...]:
    command = (
        sys.executable,
        str(Path(script_path)),
        "--datasets",
        str(dataset),
        "--data-dir",
        str(Path(data_dir)),
        "--output-dir",
        str(Path(output_dir)),
        "--update-mode",
        str(update_mode),
        "--normalization",
        str(normalization),
        "--biases",
        str(biases),
        "--exploration-lengths",
        str(int(exploration_length)),
        "--seed",
        str(int(seed)),
    )
    return command


# ============================================================================
# 函数：expand_tasks
# 输入：数据集列表、各类网格参数列表
# 输出：SimulationTask 列表（笛卡尔积展开后的完整任务清单）
# 功能：将 update_mode × normalization × bias 的笛卡尔积展开为所有任务，
# 为每个任务构建完整的 SimulationTask 数据结构（命令行、日志路径、输出路径）
#
# 种子策略：base_seed + dataset_index，同一数据集的不同参数组合使用相同种子
# ============================================================================
def expand_tasks(
    datasets: list[str],
    data_dir: str | Path,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    exploration_lengths: dict[str, int],
    seed: int,
    script_path: str | Path | None = None,
) -> list[SimulationTask]:
    script = Path(script_path) if script_path is not None else Path(__file__)
    logs_dir = Path(output_dir) / "logs"
    tasks: list[SimulationTask] = []
    # 三层嵌套：数据集 × 更新模式 × 标准化 × bias 组合
    for dataset_idx, dataset in enumerate(datasets):
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": parse_biases(biases),
                    }
                    spec = normalize_model_spec(base_spec)
                    data_path, metadata_path = output_paths(dataset, output_dir, spec)
                    task_seed = int(seed) + dataset_idx
                    tasks.append(
                        SimulationTask(
                            dataset=_normalize_dataset_name(dataset),
                            update_mode=update_mode,
                            normalization=normalization,
                            biases=biases,
                            exploration_length=int(exploration_lengths[dataset]),
                            seed=task_seed,
                            command=build_simulation_command(
                                script,
                                dataset,
                                data_dir,
                                output_dir,
                                update_mode,
                                normalization,
                                biases,
                                int(exploration_lengths[dataset]),
                                task_seed,
                            ),
                            log_path=logs_dir
                            / f"{_safe_log_stem(dataset, update_mode, normalization, biases)}.log",
                            data_path=data_path,
                            metadata_path=metadata_path,
                        )
                    )
    return tasks


# ---------------------------------------------------------------------------
# 函数：task_outputs_exist
# 功能：检查指定任务的数据文件和元数据文件是否都已存在
# 用于 --skip-existing 模式判断是否可以跳过该任务
# ---------------------------------------------------------------------------
def task_outputs_exist(task: SimulationTask) -> bool:
    return task.data_path.exists() and task.metadata_path.exists()


# ---------------------------------------------------------------------------
# 函数：run_task
# 输入：SimulationTask
# 输出：TaskResult
# 功能：以子进程方式执行单个仿真任务，将 stdout/stderr 重定向到日志文件
# ---------------------------------------------------------------------------
def run_task(task: SimulationTask) -> TaskResult:
    task.log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    _print_task_start(
        "simulate-grid",
        dataset=task.dataset,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        exploration_length=task.exploration_length,
        seed=task.seed,
        output=task.data_path,
    )
    # 打开日志文件，写入命令行，然后执行子进程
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
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        returncode=int(completed.returncode),
        elapsed_seconds=float(time.perf_counter() - start),
        log_path=task.log_path,
        status="ok" if completed.returncode == 0 else "failed",
    )


# ---------------------------------------------------------------------------
# 函数：write_summary
# 输入：TaskResult 列表、汇总文件路径
# 输出：写入后的文件路径
# 功能：将所有任务的执行结果写入 CSV 汇总文件
# ---------------------------------------------------------------------------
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
                "biases",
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
                    "biases": result.biases,
                    "status": result.status,
                    "returncode": result.returncode,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "log_path": str(result.log_path),
                }
            )
    return path


# ============================================================================
# 函数：run_grid
# 输入：任务列表、最大工作线程数、dry_run 标志、skip_existing 标志、汇总路径
# 输出：退出码（0 = 全部成功，1 = 存在失败任务）
# 功能：执行网格扫描的批量任务调度。
#
# 处理逻辑：
#   1. 如果 --skip-existing 且输出文件已存在 → 标记为 skipped
#   2. 如果 --dry-run → 只打印命令行，标记为 dry_run
#   3. 其余任务：用 ThreadPoolExecutor 并行执行子进程
#   4. 所有任务完成后，按数据集/模式/标准化/bias 排序并写入汇总 CSV
#   5. 打印到 stdout 的 tab 分隔表格供直接查看
# ============================================================================
def run_grid(
    tasks: list[SimulationTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[SimulationTask] = []
    # 第一遍：分类任务（跳过 / dry-run / 实际执行）
    for task in tasks:
        if skip_existing and task_outputs_exist(task):
            results.append(
                TaskResult(
                    dataset=task.dataset,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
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
                    biases=task.biases,
                    returncode=0,
                    elapsed_seconds=0.0,
                    log_path=task.log_path,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)

    # 第二遍：并行执行所有需要运行的任务
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())

    # 结果排序并输出
    results.sort(
        key=lambda item: (
            item.dataset,
            item.update_mode,
            item.normalization,
            item.biases,
        )
    )
    write_summary(results, summary_path)
    # 打印 tab 分隔的汇总表
    print("dataset\tupdate_mode\tnormalization\tbiases\tstatus\treturncode\telapsed_seconds\tlog_path")
    for result in results:
        print(
            f"{result.dataset}\t{result.update_mode}\t{result.normalization}\t{result.biases}\t"
            f"{result.status}\t{result.returncode}\t{result.elapsed_seconds:.3f}\t{result.log_path}"
        )
    # 报告失败任务
    failed = [result for result in results if result.returncode != 0]
    if failed:
        print("\nFailed tasks:")
        for result in failed:
            print(
                f"{result.dataset} {result.update_mode} {result.normalization} "
                f"biases={result.biases} log={result.log_path}"
            )
        return 1
    return 0


# ============================================================================
# 函数：_build_parser
# 功能：构建命令行参数的 argparse 解析器
#
# 关键参数：
#   --datasets           - 数据集名称（逗号分隔）
#   --data-dir           - 清洗后数据所在目录
#   --output-dir         - 仿真结果输出目录
#   --update-mode(s)     - 更新模式（single/init_sigma/separate，逗号分隔）
#   --normalization(s)   - 标准化方式（raw/global_scaling/stepwise_zscore，逗号分隔）
#   --biases             - bias 规格（分号分隔多组，如 "side,switch;side,switch,class"）
#   --exploration-lengths - 探索步数（逗号分隔，与数据集一一对应）
#   --seed               - 基础随机种子
#   --max-workers        - 最大并行工作线程数
#   --dry-run            - 仅预览将要执行的命令，不实际运行
#   --skip-existing      - 跳过已存在结果文件的组合
#   --summary-path       - 汇总 CSV 输出路径
# ============================================================================
def _build_parser() -> argparse.ArgumentParser:
    # 仍然保留单脚本入口，但默认会展开成完整网格任务。
    parser = argparse.ArgumentParser(description="Generate fixed-length simulated exploration/choice datasets.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        type=str,
        default="single,init_sigma,separate",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
    )
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument(
        "--exploration-lengths",
        type=str,
        default="20,20,20",
        help="One length for all datasets, or comma-separated lengths matching --datasets.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


# ============================================================================
# 函数：main
# 功能：脚本主入口。解析命令行参数后，根据任务数量选择执行模式：
#   - 单任务模式（仅一个参数组合）：直接调用 run_single_simulation
#   - 多任务模式（网格展开后多于一个任务）：调用 run_grid 进行批量并行执行
# ============================================================================
def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    # 解析所有命令行参数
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
        bias_specs = parse_bias_specs(args.biases)
        exploration_lengths = parse_exploration_lengths(args.exploration_lengths, datasets)
    except ValueError as exc:
        parser.error(str(exc))
    # 展开为完整任务网格
    tasks = expand_tasks(
        datasets=datasets,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        exploration_lengths=exploration_lengths,
        seed=args.seed,
    )
    summary_path = args.summary_path or Path(args.output_dir) / "simulation_summary.csv"
    # 单任务模式：直接在当前进程运行（不需要子进程和线程池）
    if len(tasks) == 1 and not args.dry_run:
        task = tasks[0]
        run_single_simulation(
            dataset=task.dataset,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            update_mode=task.update_mode,
            normalization=task.normalization,
            biases=task.biases,
            exploration_length=task.exploration_length,
            seed=task.seed,
        )
        return 0
    # 多任务网格模式：并行调度子进程
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=summary_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
