# -*- coding: utf-8 -*-
# voi.py — Value of Information (VOI) 闭式解析解
#
# 本模块实现 myopic VOI（1-step 期望信息增益）的闭式计算，作为最优 agent
# 探索决策的核心。在高斯-高斯共轭模型下，VOI 等价于微分熵减少 ΔH，
# 也等价于互信息 MI。
#
# 公式:
#     ΔH_j = 0.5 * Σ_i log(1 + σ²_i / σ²_obs,i(j))
#
# 其中 j 为候选注视节点，i 遍历所有 14 个任务节点（辐射增益）。
# σ²_obs,i(j) 由距离衰减噪声模型定义，依赖 core.obs_noise_sq。
#
# 数学推导:
#     MI = H(θ) - H(θ|r) = 0.5 * Σ_i [log(σ²_prior_i) - log(σ²_posterior_i)]
#     σ²_posterior_i = 1 / (1/σ²_prior_i + 1/σ²_obs_i)
#     σ²_prior_i / σ²_posterior_i = 1 + σ²_prior_i / σ²_obs_i
#     因此 ΔH_i = 0.5 * log(1 + σ²_prior_i / σ²_obs_i)
#
# 注意 ratio 方向: σ²_prior / σ²_obs（先验/观测噪声），而非反方向。
#   - ratio 大 → 先验不确定度大/观测精确 → 信息增益大
#   - ratio 小 → 观测噪声大/先验确信 → 信息增益小
#
# 未来若引入观测遮蔽 (mask)，需替换 σ²_obs 定义（更大的噪声方差），
# VOI 公式本身不变——mask 扩展点已在各函数 docstring 中标注。

from __future__ import annotations

import numpy as np

from .constants import DIST_MATRIX_DIM, EPS, NODE_COUNT
from .core import obs_noise_sq
from .utils import as_float64_vector, node_to_external


# ═══════════════════════════════════════════════════════════════════════
# 1. 后验 σ 辅助函数
# ═══════════════════════════════════════════════════════════════════════

def compute_posterior_sigma(
    j: int,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """计算注视节点 j 后全部 14 个节点的后验标准差 σ_new。

    基于 precision-weighted 高斯共轭更新:
        σ_new² = 1 / (1/σ_old² + 1/σ_obs²)
        σ_new = sqrt(σ_new²)

    仅返回 σ_new，不含 μ_new。此函数供 Phase 3 的 2-step 前瞻 VOI 复用，
    避免重复调用 obs_noise_sq。

    未来若引入观测遮蔽 (mask)，需替换 σ²_obs 定义，后验 σ 公式不变。

    数值保护:
        - 当 σ² < 1e-100 时，1/σ² 可能溢出为 inf；此时精度设为 0
          （σ²=1e-100 意味着先验已经极确信，观测几乎无影响，精度贡献可忽略）
        - 精度总和为 0 时（理论上不可能发生），σ_new 回退到 EPS
        - σ_new 裁剪到 ≥ EPS (1e-12)，与 core.py bayesian_update 保持一致，
          防止下游 log(σ) 产生 -inf

    不变量: 贝叶斯更新的数学性质保证 σ_new ≤ σ_old。
        若违反此不变量，说明存在数值问题——在 debug 模式下可用
        assert 检查此性质。

    参数:
        j: int — 候选注视节点，1-based（1..14）
        sigma: ndarray(14,) — 当前 14 个节点的先验标准差，全部 > 0
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0

    返回:
        ndarray(14,) float64 — 注视 j 后的后验标准差

    异常:
        ValueError — 输入校验失败
    """
    # ── 输入校验 ──
    j_int = int(j)
    if j_int < 1 or j_int > NODE_COUNT:
        raise ValueError(f"j must be in [1, {NODE_COUNT}], got {j_int}.")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    dist_arr = np.asarray(dist_matrix, dtype=np.float64)
    if dist_arr.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_arr.shape}."
        )
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    # ── 核心 ──
    # 注视节点 j 对 14 个节点的观测噪声方差
    noise_sq = obs_noise_sq(
        fixation_node=j_int, dist_matrix=dist_arr,
        sigma_min=sigma_min, alpha_obs=alpha_obs,
    )

    # 先验方差，裁剪到 ≥ 1e-16 防止除零
    prior_sq = np.clip(np.square(sigma_array, dtype=np.float64), 1e-16, None)

    # ── 精度计算（1/σ²），下溢保护 ──
    # 当 σ² < 1e-100 时，1/σ² 可能溢出为 inf。
    # 但 σ²=1e-100 对应 σ=1e-5，先验已极确信，观测精度可忽略，
    # 此时将精度设为 0 是安全的——后验 σ ≈ 先验 σ。
    prec_prior = np.where(prior_sq < 1e-100, 0.0, 1.0 / prior_sq)
    prec_obs = np.where(noise_sq < 1e-100, 0.0, 1.0 / noise_sq)
    prec_total = prec_prior + prec_obs

    # 后验方差: σ_new² = 1 / prec_total
    # 若 prec_total = 0（理论上不可能），回退到 EPS²
    sigma_sq_new = np.where(prec_total > 0, 1.0 / prec_total, EPS * EPS)

    # 后验标准差，裁剪到 ≥ EPS (1e-12)，与 core.py bayesian_update 一致
    # 防止下游 log(σ) 产生 -inf
    sigma_new = np.sqrt(np.clip(sigma_sq_new, EPS * EPS, None))
    return sigma_new.astype(np.float64)


# ═══════════════════════════════════════════════════════════════════════
# 2. 单节点 VOI
# ═══════════════════════════════════════════════════════════════════════

def single_node_voi(
    j: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> float:
    """计算注视单节点 j 的 myopic VOI（1-step 期望信息增益）。

    在高斯-高斯共轭模型下，VOI = ΔH（微分熵减少）= MI（互信息），三者等价。
    公式:
        ΔH_j = 0.5 * Σ_i log(1 + σ²_i / σ²_obs,i(j))

    其中 j 为候选注视节点，i = 1..14 遍历全部任务节点（辐射增益）。

    ratio = σ²_prior / σ²_obs（先验不确定度 / 观测噪声）:
        - ratio 大 → 先验不确定度大或观测精确 → 信息增益大
        - ratio 小 → 观测噪声大或先验确信 → 信息增益小

    注意: 参数签名包含 mu 但当前 ΔH 公式不依赖 mu（仅依赖 σ）。
    保留 mu 参数是为了:
      - 输入校验一致性（与 bayesian_update 对齐）
      - 未来 Phase 3 计算 KL 散度中的 μ 贡献项（2-step VOI 需要期望值）

    未来若引入观测遮蔽 (mask)，需替换 σ²_obs 定义（更大的噪声方差），
    VOI 公式本身不变。

    数值保护:
        - 使用 np.log1p 替代 safe_log(1+x)：对 ratio 较小 (< 1e6) 时精度更高
        - ratio < 1e-10 时跳过（IG ≈ 0，观测噪声远大于先验不确定度）
        - ratio clip 到 [1e-10, 1e6] 防止极端值和溢出
        - 若全部 14 个节点 ratio < 1e-10（信息量极低），VOI = 0.0

    参数:
        j: int — 候选注视节点，1-based（1..14）
        mu: ndarray(14,) — 当前 14 个节点的均值估计（当前不参与计算，仅做校验）
        sigma: ndarray(14,) — 当前 14 个节点的标准差，全部 > 0
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0

    返回:
        float — 注视 j 的期望信息增益，≥ 0

    异常:
        ValueError — 输入校验失败
    """
    # ── 输入校验 ──
    j_int = int(j)
    if j_int < 1 or j_int > NODE_COUNT:
        raise ValueError(f"j must be in [1, {NODE_COUNT}], got {j_int}.")
    # mu 校验（当前不参与计算，但保持一致性）
    _mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    dist_arr = np.asarray(dist_matrix, dtype=np.float64)
    if dist_arr.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_arr.shape}."
        )
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    # ── 核心计算 ──
    # 注视节点 j 对 14 个节点的观测噪声方差
    noise_sq = obs_noise_sq(
        fixation_node=j_int, dist_matrix=dist_arr,
        sigma_min=sigma_min, alpha_obs=alpha_obs,
    )

    # 先验方差
    # 当 σ² < 1e-100 时，1/σ² 溢出问题在 ratio 计算中不直接出现
    # （ratio = σ²/σ²_obs，分子极小时 ratio 极小 → 跳过），无需 clip
    # 但防御性设下限 1e-300 防止零除（σ 必须为正，σ² > 0）
    sigma_sq = np.clip(np.square(sigma_array, dtype=np.float64), 1e-300, None)

    # 比值 ratio = σ²_prior / σ²_obs（先验不确定度 / 观测噪声）
    ratio = sigma_sq / noise_sq

    # ── 早期跳过逻辑 ──
    # 当 ratio < 1e-10 时，观测噪声远大于先验不确定度，
    # 此节点实际信息增益可忽略（log(1+1e-10)≈1e-10，乘以 0.5 约 5e-11），
    # 跳过避免数值风险（极端参数下 ratio 可达 1e-20+）。
    skip_mask = ratio < 1e-10

    # 对未跳过的节点计算 IG_i = 0.5 * log(1 + ratio_i)
    # 使用 np.log1p 替代 safe_log(1+x)：对 ratio < 1e6 时精度远高于 log(1+x)
    # ratio clip 到 [1e-10, 1e6]：
    #   - 下限 1e-10 与 skip_mask 阈值一致，防止 log1p 对极小值下溢
    #   - 上限 1e6 防止 log1p 内部溢出（ratio > 1e6 时 log1p≈13.8，合理）
    ig_values = np.where(
        skip_mask,
        0.0,
        0.5 * np.log1p(np.clip(ratio, 1e-10, 1e6)),
    )

    # VOI = 对所有 14 个节点的信息增益求和（辐射增益）
    voi_j = float(np.sum(ig_values))
    return voi_j


# ═══════════════════════════════════════════════════════════════════════
# 3. 批量 14 节点 VOI
# ═══════════════════════════════════════════════════════════════════════

def all_node_voi(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """批量计算全部 14 个节点的 myopic VOI。

    在高斯-高斯共轭模型下，VOI = ΔH（微分熵减少）= MI（互信息），三者等价。
    公式:
        ΔH_j = 0.5 * Σ_i log(1 + σ²_i / σ²_obs,i(j))    对每个 j = 1..14

    向量化实现: 构建 (14, 14) 噪声矩阵，一次性计算全部比值和信息增益。

    未来若引入观测遮蔽 (mask)，需替换 σ²_obs 定义（更大的噪声方差），
    VOI 公式本身不变。

    数值保护:
        - 使用 np.log1p 替代 safe_log(1+x)：对小 ratio 精度更高
        - ratio clip 到 [1e-10, 1e6]：下限防极端小值，上限防 log1p 溢出
        - ratio < 1e-10 跳过，IG 设为 0
        - 最终 voi_values 用 np.clip 确保非负（防御浮点舍入）

    示例:
        当 mu 全零、sigma 全等时，VOI 仅由距离决定，
        中心节点（距离其他节点最近）VOI 最大。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的均值估计（当前不参与计算，仅做校验）
        sigma: ndarray(14,) — 当前 14 个节点的标准差，全部 > 0
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0

    返回:
        ndarray(14,) float64 — 14 个节点的 VOI 值，索引 0 = 节点 1，索引 13 = 节点 14。
        所有值 ≥ 0。

    异常:
        ValueError — 输入校验失败
    """
    # ── 输入校验（与 single_node_voi 一致）──
    _mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    dist_arr = np.asarray(dist_matrix, dtype=np.float64)
    if dist_arr.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_arr.shape}."
        )
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    # ── 核心计算 ──
    # 构建 (14, 14) 噪声方差矩阵: noise_sq_all[j-1, :] = obs_noise_sq(j, ...)
    # 行索引 j-1 对应注视节点 j，列索引 i 对应被影响的节点 i+1
    noise_sq_all = np.empty((NODE_COUNT, NODE_COUNT), dtype=np.float64)
    for j in range(1, NODE_COUNT + 1):
        noise_sq_all[j - 1, :] = obs_noise_sq(
            fixation_node=j, dist_matrix=dist_arr,
            sigma_min=sigma_min, alpha_obs=alpha_obs,
        )

    # 先验方差，下限 1e-300 防止零除（与 single_node_voi 一致）
    sigma_sq = np.clip(np.square(sigma_array, dtype=np.float64), 1e-300, None)

    # 比值矩阵 (14, 14): ratio[j-1, i] = σ²_i / σ²_obs,i(j)
    # sigma_sq[np.newaxis, :] shape=(1, 14)，broadcasting 到 (14, 14)
    ratio = sigma_sq[np.newaxis, :] / noise_sq_all

    # ── 早期跳过逻辑 ──
    # ratio < 1e-10 时 IG ≈ 0（观测噪声远大于先验不确定度）
    skip_mask = ratio < 1e-10

    # 对未跳过的节点: IG = 0.5 * log1p(ratio)
    # 使用 np.log1p 替代 safe_log(1+x)，对小 ratio 精度更高
    # ratio clip 到 [1e-10, 1e6]：下限与 skip_mask 阈值一致，上限防 log1p 溢出
    ig_matrix = np.where(
        skip_mask,
        0.0,
        0.5 * np.log1p(np.clip(ratio, 1e-10, 1e6)),
    )

    # 对每行求和（axis=1）: voi_values[j-1] = Σ_i IG[j-1, i]
    # clip 确保非负：理论上 VOI ≥ 0，浮点舍入可能产生极小负值
    voi_values = np.clip(ig_matrix.sum(axis=1), 0.0, None).astype(np.float64)
    return voi_values


# ═══════════════════════════════════════════════════════════════════════
# 4. VOI argmax
# ═══════════════════════════════════════════════════════════════════════

def voi_argmax(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> int:
    """返回 VOI 最大的候选注视节点索引（1-based）。

    调用 all_node_voi 获取全部 VOI 值后，取 argmax。
    平局打破: 当多个节点 VOI 相同时，np.argmax 返回第一个最大值索引
    （即编号最小的节点）——偏向编号较小节点的确定性平局行为。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的均值估计（当前不参与计算，仅做校验）
        sigma: ndarray(14,) — 当前 14 个节点的标准差，全部 > 0
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0

    返回:
        int — VOI 最大的节点索引，1-based（范围 [1, 14]）。
        平局时返回编号最小的节点。

    异常:
        ValueError — 输入校验失败（由 all_node_voi 内部校验）
    """
    # 计算全部 14 个节点的 VOI
    voi_values = all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)

    # 找到最大值索引（0-based），np.argmax 平局时返回第一个（最小索引）
    best_internal = int(np.argmax(voi_values))

    # 转换为 1-based 外部索引（节点 1..14）
    return node_to_external(best_internal)


# ═══════════════════════════════════════════════════════════════════════
# 5. 2-step 前瞻 VOI
# ═══════════════════════════════════════════════════════════════════════

def two_step_voi(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """计算 2-step 前瞻 VOI：每个候选第一步的累积期望信息增益。

    公式:
        EIG(j) = ΔH_j + max_k ΔH_k|j

    其中:
        - ΔH_j: 第一步注视节点 j 的 myopic VOI（1-step 期望信息增益）
        - ΔH_k|j: 在注视 j 后的后验 σ 上，第二步注视 k 的 myopic VOI
        - max_k: 第二步取 argmax（D-01），而非期望值

    实现逻辑（严格遵循 D-01/D-02/D-03）:
        1. 先计算 first-step VOI: all_node_voi(mu, sigma, ...) → first_voi(14,)
        2. 对每个候选第一步注视 j=1..14:
           a. compute_posterior_sigma(j, sigma, ...) → sigma_new(14,)
              — D-02: 完全解析，不采样观测值 r
           b. all_node_voi(mu, sigma_new, ...) → second_voi(14,)
              — D-03: 在后验 σ 上计算 2nd step VOI
              — 注意: mu 不变（myopic VOI 只依赖 σ，不依赖 μ）
           c. max_k_delta_H = max(second_voi)
              — D-01: 取 argmax，而非期望值
           d. eig_two_step[j-1] = first_voi[j-1] + max_k_delta_H
        3. 返回 ndarray(14,) — 每个第一步的 2-step 累积 EIG

    计算量: O(14²)=196 次内部调用（14 次 compute_posterior_sigma + 14 次 all_node_voi），
    每次内部调用含 14 次底层运算，总计约 196 × (14+14) = 5488 次底层运算，
    预计 < 10ms（D-05）。

    不变量: two_step_voi[j-1] ≥ all_node_voi[j-1] 对所有 j 成立。
    原因: 第一步信息增益 ΔH_j 相同，而 2-step 额外加入了第二步的最优信息增益，
    第二步 max_k ΔH_k|j ≥ 0（VOI 非负），所以 2-step ≥ 1-step。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的均值估计（当前不参与 VOI 计算，仅做校验）
        sigma: ndarray(14,) — 当前 14 个节点的标准差，全部 > 0
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0

    返回:
        ndarray(14,) float64 — 每个第一步候选的 2-step 累积 EIG，所有值 ≥ 0，
        且 ≥ 对应的 1-step VOI 值

    异常:
        ValueError — 输入校验失败
    """
    # ── 输入校验（与 all_node_voi 完全一致）──
    _mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    dist_arr = np.asarray(dist_matrix, dtype=np.float64)
    if dist_arr.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_arr.shape}."
        )
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    # ── 步骤 1: 计算第一步 myopic VOI ──
    first_voi = all_node_voi(mu, sigma, dist_arr, sigma_min, alpha_obs)

    # ── 步骤 2: 对每个候选第一步注视 j，计算 2-step 累积 EIG ──
    eig_two_step = np.empty(NODE_COUNT, dtype=np.float64)

    for j in range(1, NODE_COUNT + 1):
        # 步骤 2a: 计算注视 j 后的后验 σ — D-02: 完全解析，不采样 r
        sigma_new = compute_posterior_sigma(j, sigma_array, dist_arr, sigma_min, alpha_obs)

        # 步骤 2b: 在后验 σ 上计算第二步 myopic VOI — D-03: mu 不变
        second_voi = all_node_voi(mu, sigma_new, dist_arr, sigma_min, alpha_obs)

        # 步骤 2c: 第二步最大信息增益 — D-01: 取 argmax
        max_k_delta_H = float(np.max(second_voi))

        # 步骤 2d: 2-step 累积 EIG
        eig_two_step[j - 1] = first_voi[j - 1] + max_k_delta_H

    return eig_two_step


# ═══════════════════════════════════════════════════════════════════════
# 6. VOI depth argmax 统一入口
# ═══════════════════════════════════════════════════════════════════════

def voi_depth_argmax(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    depth: int = 1,
) -> int:
    """VOI 深度选择统一入口：支持 myopic (depth=1) 和 2-step 前瞻 (depth=2)。

    depth=1 时退化为 myopic VOI 选择（调用 voi_argmax），
    depth=2 时使用 2-step 前瞻 VOI 选择（调用 two_step_voi 再取 argmax）。

    平局打破: np.argmax 返回编号最小的节点（与 voi_argmax 一致）。

    返回值为 1-based 索引（范围 [1, 14]），与注视序列的节点编号一致。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的均值估计
        sigma: ndarray(14,) — 当前 14 个节点的标准差，全部 > 0
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        sigma_min: float — 最小观测噪声标准差，> 0
        alpha_obs: float — 噪声随距离增长的速率参数，> 0
        depth: int — VOI 前瞻深度，1=myopic，2=2-step 前瞻。默认 1。

    返回:
        int — VOI 最大的节点索引，1-based（范围 [1, 14]）。
        平局时返回编号最小的节点。

    异常:
        ValueError — depth 不在 {1, 2} 中，或输入校验失败
    """
    if depth not in (1, 2):
        raise ValueError(f"depth must be 1 or 2, got {depth}.")

    if depth == 1:
        # depth=1: 退化为 myopic — 直接调用 voi_argmax
        return voi_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs)

    # depth=2: 2-step 前瞻
    eig_two_step = two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)

    # argmax → 0-based 索引
    best_internal = int(np.argmax(eig_two_step))

    # 转换为 1-based 外部索引（节点 1..14）
    return node_to_external(best_internal)


# ═══════════════════════════════════════════════════════════════════════
# 7. 成本扫描配置
# ═══════════════════════════════════════════════════════════════════════

def cost_sweep_configs() -> list[float]:
    """返回成本扫描用的 9 个注视成本值（D-06）。

    成本值列表含义:
        - 0.0: 信息论上界 — 无信息成本，纯信息驱动，
          agent 探索到信息耗尽（VOI 降至 0）或 max_steps 限制时才停止。
        - 中间值 (0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0):
          覆盖效率-准确率权衡曲线的关键区域。低成本偏向高准确率，
          高成本偏向高效率（更早停止）。
        - 1e6: 0 探索下界 — 极高成本替代 ∞，确保初始 VOI < cost，
          agent 在 step 0 即停止，不进行任何探索。

    设计决策:
        - 1e6 替代 ∞: math.inf 会导致 VOI < ∞ 总为 True，但 JSON
          不支持 inf 序列化。1e6 足够大（远超典型 VOI 范围 ~0.01-10），
          同时保持 JSON 可序列化。
        - 对数刻度非均匀间距: 中间值在 0.001-1.0 区间密集采样，
          这是 VOI-agent 停止决策对成本最敏感的区域。
        - 列表严格单调递增，可直接用于循环或并行化。

    返回:
        list[float] — 9 个成本值，单调递增。
    """
    return [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6]
