# -*- coding: utf-8 -*-
# core.py — 核心数学函数
#
# 本模块实现模型的核心数值计算，包括：
#   1. 距离衰减观测噪声模型 (obs_noise_sq)
#   2. 高斯贝叶斯更新 (bayesian_update)
#   3. 节点信念 → 路径信念的聚合 (compute_path_stats)
#   4. 连续 regressor 构建与归一化 (build_*_regressors, normalize_*)
#   5. 离散偏置向量构建 (build_exploration_bias_vector)
#   6. 探索 logit/概率 计算 (fixation_scores, fixation_prob)
#   7. 停止统计量 (decision_certainty, stop_probability)
#   8. 路径选择 logit/概率 计算 (choice_logits_from_regressors, choice_prob)
#
# 所有函数均为纯函数 —— 输入数组 + 参数 → 输出数组，无隐藏状态。

from __future__ import annotations

import numpy as np

from .constants import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT
from .utils import (
    EXP_CLIP,
    as_float64_vector,
    apply_column_scaler,
    bias_flags_from_spec,
    normalize_model_spec,
    sigmoid,
    softmax,
    validate_fixation_node,
    zscore_vector,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. 观测噪声模型
# ═══════════════════════════════════════════════════════════════════════

def obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """计算当前注视位置对全部 14 个任务节点的距离衰减观测噪声方差。

    公式:
        σ_obs,j² = σ_min² * exp(α * d²(fixation, j))

    其中 d(fixation, j) 是注视位置到节点 j 的欧式距离。
    距离越小（注视越接近该节点）→ 观测噪声越小 → 更新越强。
    距离越远 → 噪声随距离平方指数增长 → 更新极弱。

    数值保护:
        - 指数输入 α·d² 裁剪到 ≤ EXP_CLIP (700)，防止 exp 溢出
        - 最终噪声方差裁剪到 ≥ 1e-16，防止零方差导致后续除零

    参数:
        fixation_node: int — 注视位置索引，0 = 中央 O，1..14 = 任务节点
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0

    返回:
        ndarray(14,) float64 — 每个节点的观测噪声方差
    """
    fixation_node = validate_fixation_node(fixation_node)
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")

    # 取出对 14 个节点的距离（索引 1..14）并平方
    d_sq = np.square(dist_array[fixation_node, 1:15], dtype=np.float64)
    # 指数项裁剪防止溢出
    exp_term = np.exp(np.clip(alpha_obs * d_sq, a_min=None, a_max=EXP_CLIP))
    noise_sq = (float(sigma_min) ** 2) * exp_term
    # 方差下界 1e-16，防止零方差
    return np.clip(noise_sq, 1e-16, None)


# ═══════════════════════════════════════════════════════════════════════
# 2. 贝叶斯更新
# ═══════════════════════════════════════════════════════════════════════

def bayesian_update(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """执行一次由注视事件触发的全局贝叶斯更新，同步更新全部 14 个节点。

    核心思想 —— 标准高斯贝叶斯更新（precision-weighted 形式）:
        记先验 precision = 1/σ_old²，观测 precision = 1/σ_obs²，
        则新 precision = 先验 precision + 观测 precision
        新均值 = (先验均值 * 先验 precision + 观测值 * 观测 precision) / 新 precision

    参数:
        mu: ndarray(14,) — 更新前的节点 layer value 估计
        sigma: ndarray(14,) — 更新前的节点 layer uncertainty（标准差，全部 > 0）
        fixation_node: int — 注视位置索引 (0..14)
        node_rewards: ndarray(14,) — 14 个节点的真实奖励值 r_j
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 观测噪声参数
        alpha_obs: float — 观测噪声参数

    返回:
        mu_new: ndarray(14,) float64 — 更新后的 value 估计
        sigma_new: ndarray(14,) float64 — 更新后的 uncertainty（标准差）

    数值保护:
        - σ² 裁剪到 ≥ 1e-16（防止除零）
        - 观测噪声由 obs_noise_sq() 产生，内部已有裁剪
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    reward_array = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    # 计算当前注视产生的 14 个节点的观测噪声方差
    noise_sq = obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs)

    # 先验方差 → 裁剪到 ≥ 1e-16
    prior_sq = np.clip(np.square(sigma_array, dtype=np.float64), 1e-16, None)

    # 新方差: σ_new² = 1 / (1/σ_old² + 1/σ_obs²)
    sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / noise_sq)

    # 新均值: μ_new = σ_new² * (μ_old/σ_old² + r/σ_obs²)
    # 这是 precision-weighted 平均：精度越高的信息源权重越大
    mu_new = sigma_sq_new * (mu_array / prior_sq + reward_array / noise_sq)

    # 转回标准差: σ_new = sqrt(σ_new²)，并裁剪到 ≥ 1e-16
    sigma_new = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))
    return mu_new.astype(np.float64), sigma_new.astype(np.float64)


# ═══════════════════════════════════════════════════════════════════════
# 3. 路径统计量派生
# ═══════════════════════════════════════════════════════════════════════

def compute_path_stats(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将 14 个节点层 belief 聚合成 8 条合法路径的路径层 belief。

    对每条路径 p = (i, j, k)（三个节点独立）:
        μ_p = μ_i + μ_j + μ_k               （路径总价值 = 节点价值之和）
        σ_p = sqrt(σ_i² + σ_j² + σ_k²)      （方差可加，视为独立节点）

    参数:
        mu: ndarray(14,) — 节点 value
        sigma: ndarray(14,) — 节点 uncertainty（标准差）
        path_indices: ndarray(8,3) int64 — 0-based 路径索引

    返回:
        mu_path: ndarray(8,) float64 — 8 条路径的总价值估计
        sigma_path: ndarray(8,) float64 — 8 条路径的总不确定性（标准差）

    数值保护:
        - 方差累加结果裁剪到 ≥ 1e-16 再开平方
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    path_idx = np.asarray(path_indices, dtype=np.int64)
    if path_idx.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {path_idx.shape}.")
    if np.any(path_idx < 0) or np.any(path_idx > 13):
        raise ValueError("path_indices must stay within node array bounds [0, 13].")

    # 路径 value = 三个节点 value 的和
    mu_path = mu_array[path_idx].sum(axis=1)
    # 路径方差 = 三个节点方差的累加（独立假设下）
    var_path = np.square(sigma_array[path_idx], dtype=np.float64).sum(axis=1)
    sigma_path = np.sqrt(np.clip(var_path, 1e-16, None))
    return mu_path.astype(np.float64), sigma_path.astype(np.float64)


# ═══════════════════════════════════════════════════════════════════════
# 4. 连续 regressor 构建
# ═══════════════════════════════════════════════════════════════════════

def build_exploration_continuous_regressors(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    dist_matrix: np.ndarray,
) -> np.ndarray:
    """构造 exploration 阶段的 raw 连续 regressor 矩阵。

    shape=(14, 3)，三列依次为:
        [μ_i, σ_i, d(current_fixation, i)]

    该矩阵在归一化（z-score / global_scaling / raw）后，
    与偏置向量组合，进入线性打分函数。

    参数:
        mu: ndarray(14,) — 当前节点 value
        sigma: ndarray(14,) — 当前节点 uncertainty
        current_fixation: int — 当前位置索引 (0..14)
        dist_matrix: ndarray(15,15) — 距离矩阵

    返回:
        ndarray(14, 3) float64 — raw 连续特征矩阵
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    current_fixation = validate_fixation_node(current_fixation)
    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")

    # 提取当前位置到 14 个节点的距离
    distances = np.asarray(dist_array[current_fixation, 1:15], dtype=np.float64)
    # 按列拼合 (14, 3)
    return np.column_stack([mu_array, sigma_array, distances]).astype(np.float64)


def build_choice_continuous_regressors(
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
) -> np.ndarray:
    """构造 choice 阶段的 raw 连续 regressor 矩阵。

    shape=(8, 2)，两列依次为: [μ_p, σ_p]

    在归一化后进入路径打分函数。

    参数:
        mu_path: ndarray(8,) — 8 条路径的总价值估计
        sigma_path: ndarray(8,) — 8 条路径的总不确定性

    返回:
        ndarray(8, 2) float64 — raw 连续特征矩阵
    """
    mu_path_array = as_float64_vector(mu_path, PATH_COUNT, "mu_path")
    sigma_path_array = as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")
    return np.column_stack([mu_path_array, sigma_path_array]).astype(np.float64)


# ═══════════════════════════════════════════════════════════════════════
# 5. 离散偏置向量构建
# ═══════════════════════════════════════════════════════════════════════

def _class_bias_vector(
    position_class_index: np.ndarray,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
) -> np.ndarray:
    """根据四类空间位置划分生成 class bias 向量。

    Class 4 为隐式基线（不配备独立参数），贡献为 0。

    参数:
        position_class_index: ndarray(14,) int64 — 每个节点的类别索引 0..3
        beta_class1/2/3: float — 对应类别的偏好权重

    返回:
        ndarray(14,) float64 — 每个节点的 class bias 贡献
    """
    class_index = np.asarray(position_class_index, dtype=np.int64)
    if class_index.shape != (NODE_COUNT,):
        raise ValueError(
            f"position_class_index must have shape ({NODE_COUNT},), got {class_index.shape}."
        )
    # 用 indicator 方式累加各 class 的贡献
    return (
        beta_class1 * (class_index == 0).astype(np.float64)
        + beta_class2 * (class_index == 1).astype(np.float64)
        + beta_class3 * (class_index == 2).astype(np.float64)
    )


def build_exploration_bias_vector(
    current_fixation: int,
    side_left_mask: np.ndarray,
    position_class_index: np.ndarray,
    beta_side: float,
    beta_switch: float,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
    model_spec: dict | None = None,
) -> np.ndarray:
    """根据 model_spec 中的 enabled_biases 构造 exploration 的离散偏置向量。

    三类偏置:
        1. side bias: β_side * Left_i
           Left_i = 1.0 若节点在左侧，0.0 若在右侧

        2. switch bias: β_switch * SwitchSide_i
           SwitchSide_i = 1.0 若:
               当前位置 ≠ O(0) 且 候选节点与当前位置左右侧不同
           否则 = 0.0
           当当前位置为 O 时，所有节点的 SwitchSide = 0

        3. class bias: 调用 _class_bias_vector()

    只有 model_spec["enabled_biases"] 中存在的偏置类别才被激活；
    未激活的类别贡献为 0，其 β 参数也不出现在优化器中。

    参数:
        current_fixation: int — 当前位置索引 (0..14)
        side_left_mask: ndarray(14,) — 左侧掩码（左侧=1.0, 右侧=0.0）
        position_class_index: ndarray(14,) — 类别索引 0..3
        beta_side/switch/class1-3: float — 各偏置权重
        model_spec: dict | None — 控制哪些偏置激活

    返回:
        ndarray(14,) float64 — 每个节点的总偏置贡献（logit 空间）
    """
    spec = normalize_model_spec(model_spec)
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    current_fixation = validate_fixation_node(current_fixation)
    side_mask = as_float64_vector(side_left_mask, NODE_COUNT, "side_left_mask")
    bias = np.zeros(NODE_COUNT, dtype=np.float64)

    # ── side 偏置 ──
    if use_side:
        bias += beta_side * side_mask   # 左侧节点加 β_side

    # ── switch 偏置 ──
    if use_switch:
        if current_fixation == 0:
            # 当前位置为中央 O 时，无可切换概念，全部为 0
            switch_bias = np.zeros(NODE_COUNT, dtype=np.float64)
        else:
            # 判断当前节点是否在左侧
            current_left = side_mask[current_fixation - 1]
            # 与当前侧不同的节点标记为 1
            switch_bias = (side_mask != current_left).astype(np.float64)
        bias += beta_switch * switch_bias

    # ── class 偏置 ──
    if use_class:
        bias += _class_bias_vector(
            position_class_index,
            beta_class1,
            beta_class2,
            beta_class3,
        )
    return bias


# ═══════════════════════════════════════════════════════════════════════
# 6. 连续 regressor 归一化
# ═══════════════════════════════════════════════════════════════════════

def normalize_exploration_continuous(
    continuous: np.ndarray,
    normalization: str,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """对 exploration 的连续 regressor（shape=(14,3)）应用归一化策略。

    三种模式:
        raw             → 恒等映射，不做变换
        stepwise_zscore → 对 [μ, σ, d] 三列逐一做 z-score（在当前 14 节点内）
        global_scaling  → 使用预拟合的 global_mean/std 做缩放（两趟前向的第二趟）

    参数:
        continuous: ndarray(14,3) — raw 连续特征
        normalization: str — "raw" / "stepwise_zscore" / "global_scaling"
        global_mean: ndarray(3,) | None — 全局均值（仅 global_scaling 时需要）
        global_std: ndarray(3,) | None — 全局标准差（仅 global_scaling 时需要）

    返回:
        ndarray(14,3) float64 — 归一化后的特征矩阵
    """
    mode = str(normalization).lower()
    array = np.asarray(continuous, dtype=np.float64)
    if array.shape != (NODE_COUNT, 3):
        raise ValueError(f"continuous must have shape ({NODE_COUNT}, 3), got {array.shape}.")
    if mode == "raw":
        return array
    if mode == "stepwise_zscore":
        out = np.empty_like(array)
        # 每列独立 z-score（zscore_vector 内有零方差保护）
        for col_idx in range(array.shape[1]):
            out[:, col_idx] = zscore_vector(array[:, col_idx])
        return out
    if mode == "global_scaling":
        if global_mean is None or global_std is None:
            raise ValueError("global_scaling requires global_mean and global_std.")
        return apply_column_scaler(array, global_mean, global_std)
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def normalize_choice_continuous(
    continuous: np.ndarray,
    normalization: str,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """对 choice 的连续 regressor（shape=(8,2)）应用归一化策略。

    与 normalize_exploration_continuous 逻辑完全相同，
    但校验 shape=(8,2)（8 条路径 × 2 个特征列）。

    参数:
        continuous: ndarray(8,2) — raw 连续特征（[μ_p, σ_p]）
        normalization: str — 归一化模式
        global_mean/global_std: 全局 scaler（仅 global_scaling 时需要）

    返回:
        ndarray(8,2) float64 — 归一化后的特征矩阵
    """
    mode = str(normalization).lower()
    array = np.asarray(continuous, dtype=np.float64)
    if array.shape != (PATH_COUNT, 2):
        raise ValueError(f"continuous must have shape ({PATH_COUNT}, 2), got {array.shape}.")
    if mode == "raw":
        return array
    if mode == "stepwise_zscore":
        out = np.empty_like(array)
        for col_idx in range(array.shape[1]):
            out[:, col_idx] = zscore_vector(array[:, col_idx])
        return out
    if mode == "global_scaling":
        if global_mean is None or global_std is None:
            raise ValueError("global_scaling requires global_mean and global_std.")
        return apply_column_scaler(array, global_mean, global_std)
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


# ═══════════════════════════════════════════════════════════════════════
# 7. 探索 logit / 概率 计算
# ═══════════════════════════════════════════════════════════════════════

def fixation_scores_from_regressors(
    continuous: np.ndarray,
    bias: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
) -> np.ndarray:
    """从已归一化的连续 regressor 和偏置向量计算 exploration logits。

    公式:
        S_i = β_v * μ_i_norm + β_u * σ_i_norm - β_d * d_i_norm + bias_i

    注意距离项的负号：距离越大，分数越低（跳转成本）。

    参数:
        continuous: ndarray(14,3) — 归一化后的连续特征 [μ, σ, d]
        bias: ndarray(14,) — 离散偏置向量
        beta_v/beta_u/beta_d: float — 连续特征权重

    返回:
        ndarray(14,) float64 — 14 个节点的 logits
    """
    cont = np.asarray(continuous, dtype=np.float64)
    bias_array = as_float64_vector(bias, NODE_COUNT, "bias")
    if cont.shape != (NODE_COUNT, 3):
        raise ValueError(f"continuous must have shape ({NODE_COUNT}, 3), got {cont.shape}.")
    return (
        beta_v * cont[:, 0]           # value 吸引力
        + beta_u * cont[:, 1]         # uncertainty 吸引力
        - beta_d * cont[:, 2]         # 距离成本（负号！）
        + bias_array                  # 离散偏置
    ).astype(np.float64)


def fixation_prob_from_features(
    continuous: np.ndarray,
    bias: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
) -> np.ndarray:
    """从归一化特征直接生成下一注视概率分布 P(i_{t+1}=i)。

    计算: logits → softmax → 概率（14 维，和为 1）

    参数:
        continuous: ndarray(14,3) — 归一化后特征
        bias: ndarray(14,) — 偏置向量
        beta_v/beta_u/beta_d: 权重

    返回:
        ndarray(14,) float64 — 14 节点注视概率
    """
    return softmax(
        fixation_scores_from_regressors(continuous, bias, beta_v, beta_u, beta_d)
    )


def fixation_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    dist_matrix: np.ndarray,
    side_left_mask: np.ndarray,
    position_class_index: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
    beta_side: float,
    beta_switch: float,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
    model_spec: dict | None = None,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """高层 API：从原始 belief 出发，端到端计算 exploration logits。

    内部流程:
        1. build_exploration_continuous_regressors() → raw 特征 (14,3)
        2. normalize_exploration_continuous() → 归一化特征
        3. build_exploration_bias_vector() → 偏置向量
        4. fixation_scores_from_regressors() → logits

    参数:
        mu/sigma: ndarray(14,) — 当前节点 belief
        current_fixation: int — 当前位置索引
        dist_matrix: ndarray(15,15) — 距离矩阵
        side_left_mask: ndarray(14,) — 左侧掩码
        position_class_index: ndarray(14,) — 类别索引
        beta_v/beta_u/beta_d/beta_side/beta_switch/beta_class1-3: 各权重
        model_spec: 控制归一化模式和偏置激活
        global_mean/global_std: 全局 scaler（仅 global_scaling 时需要）

    返回:
        ndarray(14,) float64 — 14 节点 logits
    """
    spec = normalize_model_spec(model_spec)
    cont_raw = build_exploration_continuous_regressors(
        mu, sigma, current_fixation, dist_matrix,
    )
    cont_norm = normalize_exploration_continuous(
        cont_raw, spec["normalization"],
        global_mean=global_mean, global_std=global_std,
    )
    bias = build_exploration_bias_vector(
        current_fixation, side_left_mask, position_class_index,
        beta_side, beta_switch, beta_class1, beta_class2, beta_class3, spec,
    )
    return fixation_scores_from_regressors(cont_norm, bias, beta_v, beta_u, beta_d)


def fixation_prob(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    dist_matrix: np.ndarray,
    side_left_mask: np.ndarray,
    position_class_index: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
    beta_side: float,
    beta_switch: float,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
    model_spec: dict | None = None,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """高层 API：从原始 belief 出发，端到端计算下一注视概率（14 维概率分布）。

    流程 = fixation_scores() + softmax。

    返回:
        ndarray(14,) float64 — P(i_{t+1}=i), 和为 1
    """
    return softmax(
        fixation_scores(
            mu, sigma, current_fixation, dist_matrix,
            side_left_mask, position_class_index,
            beta_v, beta_u, beta_d,
            beta_side, beta_switch,
            beta_class1, beta_class2, beta_class3,
            model_spec=model_spec,
            global_mean=global_mean, global_std=global_std,
        )
    )


# ═══════════════════════════════════════════════════════════════════════
# 8. 停止规则统计量
# ═══════════════════════════════════════════════════════════════════════

def decision_certainty(mu_path: np.ndarray, sigma_path: np.ndarray) -> float:
    """计算 stopping 使用的决策确定度 D_t。

    定义:
        领先路径 p_lead = argmax μ_p
        次优路径 p_runner = argmax_{p≠p_lead} μ_p

        D_t = (μ_lead - μ_runner) / sqrt(σ_lead² + σ_runner² + 1e-8)

    D_t 刻画了"在当前内部信念下，最佳路径比次优路径好多少个联合标准差"。
    D_t 越大，模型越确信当前 candidate 已足够可靠，越可能停止探索。

    数值保护:
        - 分母加 1e-8 防止纯零除零
        - sigma_path 必须严格为正

    参数:
        mu_path: ndarray(8,) — 8 条路径的总价值估计
        sigma_path: ndarray(8,) — 8 条路径的总不确定性

    返回:
        float — 决策确定度 D_t
    """
    mu_path_array = as_float64_vector(mu_path, PATH_COUNT, "mu_path")
    sigma_path_array = as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")
    if np.any(sigma_path_array <= 0.0):
        raise ValueError("sigma_path must contain strictly positive values.")

    # 按 μ 降序排列，取前两名的索引
    sorted_idx = np.argsort(mu_path_array)[::-1]
    lead_idx = int(sorted_idx[0])
    runner_up_idx = int(sorted_idx[1])
    delta = mu_path_array[lead_idx] - mu_path_array[runner_up_idx]
    denom = np.sqrt(
        sigma_path_array[lead_idx] ** 2
        + sigma_path_array[runner_up_idx] ** 2
        + 1e-8                        # 防止除零
    )
    return float(delta / denom)


def stop_probability(D_t: float, theta_stop: float, beta_s: float) -> float:
    """计算时刻 t（信念更新后）的探索停止概率。

    公式:
        P(stop) = sigmoid(β_s * (D_t - θ_stop))

    其中:
        - θ_stop: 停止阈值。当 D_t = θ_stop 时 P(stop) = 0.5。
        - β_s: sigmoid 陡峭度。β_s 越大，越接近硬阈值。

    参数:
        D_t: float — 当前决策确定度（由 decision_certainty 计算）
        theta_stop: float — 停止阈值
        beta_s: float — sigmoid 斜率，> 0

    返回:
        float — 停止概率 P(y_t=1)
    """
    if beta_s <= 0.0:
        raise ValueError(f"beta_s must be positive, got {beta_s}.")
    return float(sigmoid(beta_s * (float(D_t) - float(theta_stop))))


# ═══════════════════════════════════════════════════════════════════════
# 9. 路径选择 logit / 概率 计算
# ═══════════════════════════════════════════════════════════════════════

def choice_logits_from_regressors(
    continuous: np.ndarray,
    beta_choice_v: float,
    beta_choice_u: float,
) -> np.ndarray:
    """从归一化后的 choice 连续 regressor 计算 8 条路径的 logits。

    公式:
        S_p = β_v^choice * μ_p_norm + β_u^choice * σ_p_norm

    参数:
        continuous: ndarray(8,2) — 归一化后的 [μ_p, σ_p]
        beta_choice_v: float — 路径 value 权重，≥ 0
        beta_choice_u: float — 路径 uncertainty 权重

    返回:
        ndarray(8,) float64 — 8 条路径的 logits
    """
    cont = np.asarray(continuous, dtype=np.float64)
    if cont.shape != (PATH_COUNT, 2):
        raise ValueError(f"continuous must have shape ({PATH_COUNT}, 2), got {cont.shape}.")
    return (beta_choice_v * cont[:, 0] + beta_choice_u * cont[:, 1]).astype(np.float64)


def choice_prob(
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
    beta_choice_v: float,
    beta_choice_u: float,
    model_spec: dict | None = None,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """计算 8 条合法路径上的最终选择概率分布。

    内部流程:
        1. build_choice_continuous_regressors() → raw 特征 (8,2)
        2. normalize_choice_continuous() → 归一化特征
        3. choice_logits_from_regressors() → logits
        4. softmax → 概率 (8,)

    当 β_u^choice < 0 时，uncertainty 越高的路径越不易被选（uncertainty avoidance）。

    参数:
        mu_path: ndarray(8,) — 末时刻的路径 value
        sigma_path: ndarray(8,) — 末时刻的路径 uncertainty
        beta_choice_v: float — value 权重
        beta_choice_u: float — uncertainty 权重
        model_spec: 控制归一化模式
        global_mean/std: 全局 scaler（仅 global_scaling 时需要）

    返回:
        ndarray(8,) float64 — P(choose p), 和为 1
    """
    if beta_choice_v < 0.0:
        raise ValueError("beta_choice_v must be non-negative.")

    spec = normalize_model_spec(model_spec)
    cont_raw = build_choice_continuous_regressors(mu_path, sigma_path)
    cont_norm = normalize_choice_continuous(
        cont_raw, spec["normalization"],
        global_mean=global_mean, global_std=global_std,
    )
    return softmax(choice_logits_from_regressors(cont_norm, beta_choice_v, beta_choice_u))
