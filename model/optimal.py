# -*- coding: utf-8 -*-
# optimal.py — 最优 Agent 策略：停止检查与路径选择
#
# 本模块实现 VOI（Value of Information）agent 的停止策略和路径选择策略，
# 作为最优决策层面的核心组件。与猴子模型（simulate.py）形成"行为上下界"对比。
#
# 停止策略两种模式:
#   1. VOI 阈值停止 (voi_stop_check): max VOI < cost_per_fixation 时停止
#   2. D_t 阈值停止 (dt_stop_check): D_t > dt_threshold 时停止
#
# 路径选择:
#   1. 确定性选择 (voi_choose_path): argmax μ_p，不走 softmax 采样
#   2. 准最优概率 (voi_path_probs): softmax(β_choice_v × μ_p)，用于对比分析
#
# 依赖:
#   - model/voi.py — VOI 计算函数（all_node_voi, voi_argmax）
#   - model/core.py — 贝叶斯更新、路径统计、决策确定度
#   - model/forward.py — 参数提取与信念初始化
#   - model/constants.py — 维度常量
#   - model/utils.py — 工具函数

from __future__ import annotations

import numpy as np

from .constants import NODE_COUNT, PATH_COUNT
from .core import bayesian_update, compute_path_stats, decision_certainty
from .forward import get_update_params, init_belief
from .utils import normalize_model_spec, softmax
from .voi import all_node_voi, voi_argmax


# ═══════════════════════════════════════════════════════════════════════
# 1. 停止检查函数
# ═══════════════════════════════════════════════════════════════════════

def voi_stop_check(max_voi: float, cost_per_fixation: float) -> bool:
    """VOI 阈值停止检查：当最大 VOI 低于注视成本时停止探索。

    决策逻辑:
        停止 ← max_voi < cost_per_fixation
        继续 ← max_voi ≥ cost_per_fixation

    信息论解释: 当下一次注视的期望信息增益（max VOI）不足以抵消
    注视成本（cost_per_fixation）时，继续探索的期望收益为负，
    理性 agent 应停止探索。

    注意: cost_per_fixation 实际值应由 Phase 3 成本扫描确定，
    此处默认值仅为占位符。

    边界情况:
        - cost_per_fixation == 0.0 时，视为纯信息驱动；此时仅当 max_voi == 0.0
          （无任何信息可获取）时才停止
        - 原因: 信息增益为 0 表示已完全确定，无论成本多低都应停止

    参数:
        max_voi: float — 14 个候选节点中的最大 VOI 值，≥ 0
        cost_per_fixation: float — 每次注视的信息成本，≥ 0

    返回:
        bool — True 表示应停止探索，False 表示应继续

    异常:
        ValueError — cost_per_fixation < 0 或 max_voi < 0
    """
    if cost_per_fixation < 0.0:
        raise ValueError(f"cost_per_fixation must be non-negative, got {cost_per_fixation}.")
    if max_voi < 0.0:
        raise ValueError(f"max_voi must be non-negative, got {max_voi}.")
    # cost_per_fixation == 0.0 的边界: 仅当无信息可获时停止
    if cost_per_fixation == 0.0:
        return max_voi == 0.0
    return max_voi < cost_per_fixation


def dt_stop_check(D_t: float, dt_threshold: float) -> bool:
    """D_t 阈值停止检查：当决策确定度超过阈值时停止探索。

    决策逻辑:
        停止 ← D_t > dt_threshold
        继续 ← D_t ≤ dt_threshold

    D_t 由 core.decision_certainty 计算，刻画当前最佳路径比次优路径
    好多少个联合标准差。D_t 越大，模型越确信当前候选路径足够可靠。

    参数:
        D_t: float — 当前决策确定度，≥ 0
        dt_threshold: float — 停止阈值，> 0

    返回:
        bool — True 表示应停止探索，False 表示应继续

    异常:
        ValueError — dt_threshold ≤ 0 或 D_t < 0
    """
    if dt_threshold <= 0.0:
        raise ValueError(f"dt_threshold must be positive, got {dt_threshold}.")
    if D_t < 0.0:
        raise ValueError(f"D_t must be non-negative, got {D_t}.")
    return D_t > dt_threshold


# ═══════════════════════════════════════════════════════════════════════
# 2. 路径选择函数
# ═══════════════════════════════════════════════════════════════════════

def voi_choose_path(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
) -> tuple[int, int, int]:
    """确定性路径选择：选择路径总价值 μ_p 最大的合法路径。

    最优 agent 的路径选择策略：直接取 argmax(μ_p)，不走 softmax
    概率采样。这保证在当前信念下选择最优路径，与猴子模型的
    随机选择策略形成对比。

    平局打破: np.argmax 返回第一个最大值索引（编号最小的路径）。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的 value 估计
        sigma: ndarray(14,) — 当前 14 个节点的 uncertainty（标准差）
        geom: dict — 几何字典，需包含:
            "path_indices": ndarray(8,3) int64 — 0-based 内部路径索引
            "legal_paths": list[tuple[int,int,int]] — 1-based 节点编号路径列表

    返回:
        tuple[int, int, int] — 选择的合法路径，1-based 节点编号

    异常:
        ValueError — 输入校验失败
    """
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    legal_paths = list(geom["legal_paths"])
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(
            f"path_indices must have shape ({PATH_COUNT}, 3), "
            f"got {path_indices.shape}."
        )
    if len(legal_paths) != PATH_COUNT:
        raise ValueError(
            f"legal_paths must have {PATH_COUNT} entries, "
            f"got {len(legal_paths)}."
        )

    # 计算路径层统计量: mu_path(8,), sigma_path(8,)
    mu_path, _sigma_path = compute_path_stats(mu, sigma, path_indices)

    # 确定性选择: argmax μ_p
    best_idx = int(np.argmax(mu_path))

    # 返回 1-based 节点编号的合法路径
    return legal_paths[best_idx]


def voi_path_probs(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    beta_choice_v: float = 1.0,
) -> np.ndarray:
    """准最优路径选择概率：基于路径总价值的 softmax 概率分布。

    公式:
        S_p = beta_choice_v × μ_p
        P(p) = softmax(S_p)

    仅使用 value 权重（β_choice_v），不使用 uncertainty 权重（β_u），
    不使用 z-score 归一化。这是最优 agent 与猴子模型的本质区别:
    最优 agent 的选择只依赖期望价值，不受不确定性影响。

    D-10: 不使用 z-score 归一化，不引入 β_u。
    uncertainty 权重是猴子模型特征，不是最优 agent 的。

    注意: 此函数仅用于与猴子模型行为分布进行对比分析。
    确定性选择请用 voi_choose_path()。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的 value 估计
        sigma: ndarray(14,) — 当前 14 个节点的 uncertainty（标准差）
        geom: dict — 几何字典，需包含:
            "path_indices": ndarray(8,3) int64 — 0-based 内部路径索引
        beta_choice_v: float — 路径 value 温度参数，默认 1.0。
            1.0 = 标准 softmax；更大 = 更确定（趋近 argmax）；更小 = 更随机

    返回:
        ndarray(8,) float64 — 8 条路径的选择概率，和为 1

    异常:
        ValueError — 输入校验失败
    """
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(
            f"path_indices must have shape ({PATH_COUNT}, 3), "
            f"got {path_indices.shape}."
        )

    # 计算路径层统计量: mu_path(8,)
    mu_path, _sigma_path = compute_path_stats(mu, sigma, path_indices)

    # logits: 仅 value 权重，无 uncertainty 权重，无 z-score 归一化
    logits = beta_choice_v * mu_path

    # softmax → 概率分布 (8,)
    return softmax(logits)
