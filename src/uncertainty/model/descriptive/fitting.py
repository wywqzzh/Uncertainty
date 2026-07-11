# -*- coding: utf-8 -*-
"""Descriptive model fitting and negative log-likelihoods."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from joblib import Parallel, delayed

from uncertainty.task import LEGAL_PATHS, NODE_COUNT, PATH_COUNT, as_fixation_list, normalize_path
from uncertainty.model.optimization import DEFAULT_PARALLEL_BACKEND, OPTIMIZER_CHOICES, _optimize_with_strategy
from uncertainty.model.primitives import (
    SIGMA_MAX_CAP,
    as_float64_vector,
    bayesian_update,
    compute_path_stats,
    sigma0_sigma_max_to_eta_lambda_frac,
)
from .generative import compute_D_seq, load_belief_trajs, run_trials_forward, save_belief_trajs
from .params import (
    CHOICE_BOUNDS,
    DEFAULT_MODEL_SPEC,
    EXPLORE_BOUNDS_BASE,
    EXPLORE_FIXED_MU_PRIOR,
    LOG_EPS,
    STOP_BOUNDS,
    ZSCORE_EPS,
    add_observation_endpoint_derived_params,
    bias_flags_from_spec,
    exploration_param_keys,
    get_update_params,
    normalize_model_spec,
)

# ── Numba 可用性检测 ────────────────────────────────────────────────────────
# 当 numba 不可用时，njit 退化为无操作装饰器，此时所有内核函数将以普通 Python
# 循环执行（极慢），但至少不会崩溃。

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - 允许无 numba 环境回退到 numpy。
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


# ── 常量定义 ────────────────────────────────────────────────────────────────
# EXPLORE_FIXED_PARAMS：exploration 阶段中固定不变的参数（先验均值 mu_prior）
# _EXPLORATION_PARAM_ORDER：内部统一参数数组的固定排列顺序，共 13 个参数
# _NORM_*：归一化模式的整数编码，传入 Numba 内核以避免字符串比较

EXPLORE_FIXED_PARAMS = {
    "mu_prior": EXPLORE_FIXED_MU_PRIOR,
}

_EXPLORATION_PARAM_ORDER = (
    "sigma_prior",
    "eta_obs_init",
    "lambda_frac_obs_init",
    "eta_obs_explore",
    "lambda_frac_obs_explore",
    "beta_v",
    "beta_u",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
)

_NORM_RAW = 0
_NORM_STEPWISE_ZSCORE = 1
_NORM_GLOBAL_SCALING = 2
_OBS_EXPECTED = 0
_OBS_SAMPLED_MEAN = 1


# ── 归一化模式编码 ──────────────────────────────────────────────────────────
# 将字符串归一化模式映射为整数编码，供 Numba 内核使用。

def _normalization_code(normalization: str) -> int:
    """将归一化模式字符串转换为整数编码。"""
    mode = str(normalization).lower()
    if mode == "raw":
        return _NORM_RAW
    if mode == "stepwise_zscore":
        return _NORM_STEPWISE_ZSCORE
    if mode == "global_scaling":
        return _NORM_GLOBAL_SCALING
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def _observation_mode_code(observation_mode: str) -> int:
    """将观测模式字符串转换为整数编码，供 Numba 内核使用。"""
    mode = str(observation_mode).lower()
    if mode == "expected":
        return _OBS_EXPECTED
    if mode == "sampled_mean":
        return _OBS_SAMPLED_MEAN
    raise ValueError(f"Unknown observation_mode {observation_mode!r}.")


# ═══════════════════════════════════════════════════════════════════════════════
# Numba 底层工具函数
# ═══════════════════════════════════════════════════════════════════════════════
# 这些函数被 @njit(cache=True) 编译为机器码，在 Numba 内核中调用时为零开销。
# 不能使用 numpy 的 mean/std，因为 Numba 在 njit 模式下对某些 numpy 函数的
# 支持有限；手写循环可确保完全在 Numba 内联执行。

@njit(cache=True)
def _compute_mean_std_1d_numba(values: np.ndarray) -> tuple[float, float]:
    """计算一维数组的均值和标准差（Numba 兼容版）。
    
    Parameters
    ----------
    values : np.ndarray, 1D
        输入值数组。
    
    Returns
    -------
    tuple[float, float]
        (均值, 标准差)，标准差 = sqrt(总体方差)。
    """
    n = values.shape[0]
    mean = 0.0
    for idx in range(n):
        mean += values[idx]
    mean /= n
    var = 0.0
    for idx in range(n):
        diff = values[idx] - mean
        var += diff * diff
    var /= n
    return mean, np.sqrt(var)


@njit(cache=True)
def _compute_mean_std_all_numba(values: np.ndarray) -> tuple[float, float]:
    """计算二维数组全体元素的均值和标准差（Numba 兼容版）。
    
    用于 global_scaling 模式下跨所有 trial 和 path 的全局归一化统计量。
    
    Parameters
    ----------
    values : np.ndarray, 2D
        输入值数组，shape (n_rows, n_cols)。
    
    Returns
    -------
    tuple[float, float]
        (全局均值, 全局标准差)。
    """
    n_rows, n_cols = values.shape
    total = 0.0
    count = n_rows * n_cols
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            total += values[row_idx, col_idx]
    mean = total / count
    var = 0.0
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            diff = values[row_idx, col_idx] - mean
            var += diff * diff
    var /= count
    return mean, np.sqrt(var)


@njit(cache=True)
def _sigmoid_numba(x: float) -> float:
    """数值稳定的 sigmoid 函数（Numba 兼容版）。
    
    使用分段计算避免 exp 溢出：x >= 0 时用 1/(1+exp(-x))，
    x < 0 时用 exp(x)/(1+exp(x)) 以保证对称性和数值稳定。
    
    Parameters
    ----------
    x : float
        输入值。
    
    Returns
    -------
    float
        sigmoid(x) ∈ (0, 1)。
    """
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    exp_x = np.exp(x)
    return exp_x / (1.0 + exp_x)


@njit(cache=True)
def _obs_noise_sq_endpoint_numba(
    dist_to_nodes: np.ndarray,
    fixation_node: int,
    node_idx: int,
    eta_obs: float,
    lambda_frac_obs: float,
    dmax: float,
    sigma_max_cap: float,
) -> float:
    lambda_obs = lambda_frac_obs * (np.log(sigma_max_cap) - eta_obs)
    log_sigma = eta_obs + lambda_obs * (dist_to_nodes[fixation_node, node_idx] / dmax)
    out = np.exp(min(2.0 * log_sigma, 700.0))
    if out < 1e-16:
        out = 1e-16
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Exploration 阶段 Numba 内核
# ═══════════════════════════════════════════════════════════════════════════════
# 该内核在单个 Numba 编译函数内完成 exploration 阶段全部计算：
#   1. 使用固定先验对每个 trial 的 14 个节点初始化 belief(mu, sigma)
#   2. 用先验参数和节点奖励进行初始贝叶斯更新
#   3. 按时间步遍历注视序列，在每个步长：
#      a. 记录当前 belief 特征(mu, sigma)和距离特征(dist)
#      b. 用注视节点处的观测噪声进行贝叶斯更新
#   4. 对特征进行归一化（raw / stepwise_zscore / global_scaling）
#   5. 计算每次注视的 logits 并累加 softmax 交叉熵损失

@njit(cache=True)
def _negll_exploration_batch_numba_kernel(
    full: np.ndarray,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    active_mask: np.ndarray,
    target_index: np.ndarray,
    obs_z_init: np.ndarray,
    obs_z_explore: np.ndarray,
    dist_to_nodes: np.ndarray,
    dmax: float,
    side_left_mask: np.ndarray,
    class_index: np.ndarray,
    normalization_code: int,
    observation_mode_code: int,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
) -> float:
    """Exploration 阶段批量负对数似然（Numba 内核）。
    
    该函数对全体 trial 做一次前向扫描，在所有注视步上计算 softmax 交叉熵，
    并累加为总 NLL。结果可直接作为优化器的目标函数值。
    
    Parameters
    ----------
    full : np.ndarray, shape (13,)
        按 _EXPLORATION_PARAM_ORDER 排列的完整参数向量。
    node_rewards : np.ndarray, shape (n_trials, 14)
        每个 trial 中 14 个节点的奖励值。
    fix_padded : np.ndarray, shape (n_trials, t_max)
        padding 后的注视序列（节点编号 1..14，0 为无效 padding）。
    active_mask : np.ndarray, shape (n_trials, t_max)
        标记哪些步长存在真实注视（True=有效）。
    target_index : np.ndarray, shape (n_trials, t_max)
        注视节点的 0-based 索引（fix_padded - 1），用于交叉熵计算。
    obs_z_init : np.ndarray, shape (n_trials, 14)
        sampled_mean 模式下初始化观测的标准正态均值噪声（已除以 sqrt(M)）。
    obs_z_explore : np.ndarray, shape (n_trials, t_max, 14)
        sampled_mean 模式下探索观测的标准正态均值噪声（已除以 sqrt(M)）。
    dist_to_nodes : np.ndarray, shape (15, 14)
        从每个位置（含中心 O）到各节点的欧氏距离。
    dmax : float
        完整任务几何中的最大 pairwise distance，用于 endpoint 距离归一化。
    side_left_mask : np.ndarray, shape (14,)
        各节点的左右侧标记（左侧=1.0，右侧=0.0）。
    class_index : np.ndarray, shape (14,)
        各节点的类别索引（0/1/2），用于类别偏置。
    normalization_code : int
        归一化模式编码（0=raw, 1=stepwise_zscore, 2=global_scaling）。
    observation_mode_code : int
        观测模式编码（0=expected, 1=sampled_mean）。
    use_side : bool
        是否启用左右侧偏置 β_side。
    use_switch : bool
        是否启用左右切换偏置 β_switch。
    use_class : bool
        是否启用类别偏置 β_class1/2/3。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    # ── 1. 参数解包 ──────────────────────────────────────────────────────
    # 从统一参数数组中提取各模型参数

    sigma_prior = full[0]
    eta_obs_init = full[1]
    lambda_frac_obs_init = full[2]
    eta_obs_explore = full[3]
    lambda_frac_obs_explore = full[4]
    beta_v = full[5]
    beta_u = full[6]
    beta_d = full[7]
    beta_side = full[8]
    beta_switch = full[9]
    beta_class1 = full[10]
    beta_class2 = full[11]
    beta_class3 = full[12]

    # ── 2. 初始化存储数组 ────────────────────────────────────────────────
    # mu/sigma: 每个 trial 的 14 节点信念状态（动态更新）
    # mu_feat/sigma_feat/dist_feat: 每个 (trial, step, node) 的特征快照
    # current_fix/current_fix_before: 当前注视位置与上一步注视位置

    n_trials, t_max = fix_padded.shape
    mu = np.empty((n_trials, NODE_COUNT), dtype=np.float64)
    sigma = np.empty((n_trials, NODE_COUNT), dtype=np.float64)
    mu_feat = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)
    sigma_feat = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)
    dist_feat = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)
    current_fix_before = np.zeros((n_trials, t_max), dtype=np.int64)
    current_fix = np.zeros(n_trials, dtype=np.int64)
    noise_sq_init = np.empty(NODE_COUNT, dtype=np.float64)

    # ── 3. 预计算初始观测噪声 ─────────────────────────────────────────────
    # 初始化阶段的 endpoint 观测噪声方差。
    for node_idx in range(NODE_COUNT):
        noise_sq_init[node_idx] = _obs_noise_sq_endpoint_numba(
            dist_to_nodes,
            0,
            node_idx,
            eta_obs_init,
            lambda_frac_obs_init,
            dmax,
            SIGMA_MAX_CAP,
        )

    # ── 4. 先验初始化 + 初始贝叶斯更新 ────────────────────────────────────
    # 对每个 trial 的 14 个节点：
    #   先设定先验 N(mu_prior, sigma_prior²)
    #   然后用该 trial 的节点奖励作为观测，执行一次贝叶斯更新
    #   更新后的 mu 是 prior 和 observation 的精度的加权平均
    #
    #   更新公式（高斯共轭先验）：
    #     σ²_new = 1 / (1/σ²_prior + 1/σ²_obs)
    #     μ_new = σ²_new * (μ_prior/σ²_prior + reward/σ²_obs)

    for trial_idx in range(n_trials):
        for node_idx in range(NODE_COUNT):
            mu[trial_idx, node_idx] = EXPLORE_FIXED_MU_PRIOR
            sigma[trial_idx, node_idx] = sigma_prior

        for node_idx in range(NODE_COUNT):
            prior_sq = sigma[trial_idx, node_idx] * sigma[trial_idx, node_idx]
            obs_sq = noise_sq_init[node_idx]
            obs_value = node_rewards[trial_idx, node_idx]
            if observation_mode_code == _OBS_SAMPLED_MEAN:
                obs_value += np.sqrt(obs_sq) * obs_z_init[trial_idx, node_idx]
            sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
            mu[trial_idx, node_idx] = sigma_sq_new * (
                mu[trial_idx, node_idx] / prior_sq + obs_value / obs_sq
            )
            sigma[trial_idx, node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))

    # ── 5. 逐时间步迭代 ──────────────────────────────────────────────────
    # 在每个有效时间步上：
    #   a. 记录上一步的注视位置（用于 switch 偏置计算）
    #   b. 保存当前信念特征快照（mu_feat, sigma_feat, dist_feat）
    #   c. 用当前注视节点的观测噪声更新所有 14 个节点的信念
    #   d. 更新当前注视位置
    #
    # 观测噪声随距离按 endpoint 形式单调增大。

    for step_idx in range(t_max):
        for trial_idx in range(n_trials):
            if not active_mask[trial_idx, step_idx]:
                continue
            current_fix_before[trial_idx, step_idx] = current_fix[trial_idx]
            for node_idx in range(NODE_COUNT):
                mu_feat[trial_idx, step_idx, node_idx] = mu[trial_idx, node_idx]
                sigma_feat[trial_idx, step_idx, node_idx] = sigma[trial_idx, node_idx]
                dist_feat[trial_idx, step_idx, node_idx] = dist_to_nodes[current_fix[trial_idx], node_idx]

            fixation_node = fix_padded[trial_idx, step_idx]
            for node_idx in range(NODE_COUNT):
                prior_sq = sigma[trial_idx, node_idx] * sigma[trial_idx, node_idx]
                obs_sq = _obs_noise_sq_endpoint_numba(
                    dist_to_nodes,
                    fixation_node,
                    node_idx,
                    eta_obs_explore,
                    lambda_frac_obs_explore,
                    dmax,
                    SIGMA_MAX_CAP,
                )
                if prior_sq < 1e-16:
                    prior_sq = 1e-16
                if obs_sq < 1e-16:
                    obs_sq = 1e-16
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += np.sqrt(obs_sq) * obs_z_explore[trial_idx, step_idx, node_idx]
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[trial_idx, node_idx] = sigma_sq_new * (
                    mu[trial_idx, node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[trial_idx, node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))
            current_fix[trial_idx] = fixation_node

    # ── 6. 特征归一化准备 ────────────────────────────────────────────────
    # 根据 normalization_code 准备归一化统计量：
    #   - raw: 不归一化（global_std 保持为 1）
    #   - stepwise_zscore: 在后续每个步长单独计算 14 节点的 mean/std
    #   - global_scaling: 此处预先计算所有 (trial, step, node) 的全局 mean/std
    #     注意：global_scaling 的循环与下方 logit 计算复用相同遍历结构，
    #     但此处只是为获取全局统计量，实际归一化在下方进行

    global_mean = np.zeros(3, dtype=np.float64)
    global_std = np.ones(3, dtype=np.float64)
    if normalization_code == _NORM_GLOBAL_SCALING:
        count = 0
        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        for trial_idx in range(n_trials):
            for step_idx in range(t_max):
                if not active_mask[trial_idx, step_idx]:
                    continue
                for node_idx in range(NODE_COUNT):
                    sum0 += mu_feat[trial_idx, step_idx, node_idx]
                    sum1 += sigma_feat[trial_idx, step_idx, node_idx]
                    sum2 += dist_feat[trial_idx, step_idx, node_idx]
                    count += 1
        if count > 0:
            global_mean[0] = sum0 / count
            global_mean[1] = sum1 / count
            global_mean[2] = sum2 / count
            var0 = 0.0
            var1 = 0.0
            var2 = 0.0
            for trial_idx in range(n_trials):
                for step_idx in range(t_max):
                    if not active_mask[trial_idx, step_idx]:
                        continue
                    for node_idx in range(NODE_COUNT):
                        d0 = mu_feat[trial_idx, step_idx, node_idx] - global_mean[0]
                        d1 = sigma_feat[trial_idx, step_idx, node_idx] - global_mean[1]
                        d2 = dist_feat[trial_idx, step_idx, node_idx] - global_mean[2]
                        var0 += d0 * d0
                        var1 += d1 * d1
                        var2 += d2 * d2
            global_std[0] = np.sqrt(var0 / count)
            global_std[1] = np.sqrt(var1 / count)
            global_std[2] = np.sqrt(var2 / count)

    # ── 7. 计算 logits 与累计 NLL ────────────────────────────────────────
    # 对每个有效时间步的每次注视：
    #   a. 按归一化模式生成 14 节点的 mu_vec, sigma_vec, dist_vec
    #   b. 线性组合得分：logit = β_v*mu + β_u*sigma - β_d*dist
    #   c. 按需叠加偏置：β_side * left_mask
    #                     β_switch * 是否与上一步注视在不同侧
    #                     β_class[class_index]
    #   d. 用 softmax 计算目标节点的对数概率，累加到 negll
    #
    #   NLL 贡献 = log(∑_j exp(logit_j)) - logit_target
    #            = log(∑_j exp(logit_j - max_logit)) + max_logit - logit_target

    negll = 0.0
    mu_vec = np.empty(NODE_COUNT, dtype=np.float64)
    sigma_vec = np.empty(NODE_COUNT, dtype=np.float64)
    dist_vec = np.empty(NODE_COUNT, dtype=np.float64)
    logits = np.empty(NODE_COUNT, dtype=np.float64)
    switch_mask = np.empty(NODE_COUNT, dtype=np.float64)

    for trial_idx in range(n_trials):
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue

            # ── 7a. 特征归一化 ────────────────────────────────────────────
            if normalization_code == _NORM_RAW:
                for node_idx in range(NODE_COUNT):
                    mu_vec[node_idx] = mu_feat[trial_idx, step_idx, node_idx]
                    sigma_vec[node_idx] = sigma_feat[trial_idx, step_idx, node_idx]
                    dist_vec[node_idx] = dist_feat[trial_idx, step_idx, node_idx]
            elif normalization_code == _NORM_STEPWISE_ZSCORE:
                # 对当前步长下 14 个节点的 mu/sigma/dist 分别做 z-score 归一化
                mu_mean, mu_std = _compute_mean_std_1d_numba(mu_feat[trial_idx, step_idx])
                sigma_mean, sigma_std = _compute_mean_std_1d_numba(sigma_feat[trial_idx, step_idx])
                dist_mean, dist_std = _compute_mean_std_1d_numba(dist_feat[trial_idx, step_idx])
                for node_idx in range(NODE_COUNT):
                    if mu_std <= ZSCORE_EPS:
                        mu_vec[node_idx] = 0.0
                    else:
                        mu_vec[node_idx] = (mu_feat[trial_idx, step_idx, node_idx] - mu_mean) / mu_std
                    if sigma_std <= ZSCORE_EPS:
                        sigma_vec[node_idx] = 0.0
                    else:
                        sigma_vec[node_idx] = (sigma_feat[trial_idx, step_idx, node_idx] - sigma_mean) / sigma_std
                    if dist_std <= ZSCORE_EPS:
                        dist_vec[node_idx] = 0.0
                    else:
                        dist_vec[node_idx] = (dist_feat[trial_idx, step_idx, node_idx] - dist_mean) / dist_std
            else:
                # global_scaling: 使用预计算的全局均值和标准差
                for node_idx in range(NODE_COUNT):
                    if global_std[0] <= ZSCORE_EPS:
                        mu_vec[node_idx] = 0.0
                    else:
                        mu_vec[node_idx] = (mu_feat[trial_idx, step_idx, node_idx] - global_mean[0]) / global_std[0]
                    if global_std[1] <= ZSCORE_EPS:
                        sigma_vec[node_idx] = 0.0
                    else:
                        sigma_vec[node_idx] = (sigma_feat[trial_idx, step_idx, node_idx] - global_mean[1]) / global_std[1]
                    if global_std[2] <= ZSCORE_EPS:
                        dist_vec[node_idx] = 0.0
                    else:
                        dist_vec[node_idx] = (dist_feat[trial_idx, step_idx, node_idx] - global_mean[2]) / global_std[2]

            # ── 7b. 线性组合得分 ──────────────────────────────────────────
            for node_idx in range(NODE_COUNT):
                logits[node_idx] = beta_v * mu_vec[node_idx] + beta_u * sigma_vec[node_idx] - beta_d * dist_vec[node_idx]
                if use_side:
                    logits[node_idx] += beta_side * side_left_mask[node_idx]

            # ── 7c. 左右切换偏置 ───────────────────────────────────────────
            # 如果节点与上一步注视节点在不同侧，则加上 switch 偏置
            # 注意：current_fixation=0 表示初始状态（尚未有注视位置），此时不计算 switch
            if use_switch:
                current_fixation = current_fix_before[trial_idx, step_idx]
                if current_fixation != 0:
                    current_left = side_left_mask[current_fixation - 1]
                    for node_idx in range(NODE_COUNT):
                        if side_left_mask[node_idx] != current_left:
                            switch_mask[node_idx] = 1.0
                        else:
                            switch_mask[node_idx] = 0.0
                        logits[node_idx] += beta_switch * switch_mask[node_idx]

            # ── 7d. 节点类别偏置 ───────────────────────────────────────────
            if use_class:
                for node_idx in range(NODE_COUNT):
                    if class_index[node_idx] == 0:
                        logits[node_idx] += beta_class1
                    elif class_index[node_idx] == 1:
                        logits[node_idx] += beta_class2
                    elif class_index[node_idx] == 2:
                        logits[node_idx] += beta_class3

            # ── 7e. Softmax 交叉熵 ─────────────────────────────────────────
            # NLL 计算公式：
            #   negll += -log(softmax(logits)[target])
            # 使用 log-sum-exp 技巧避免数值溢出：
            #   log(∑exp(l_j)) = log(∑exp(l_j - max)) + max
            #   -log(p_target) = log(∑exp(l_j)) - l_target
            max_logit = logits[0]
            for node_idx in range(1, NODE_COUNT):
                if logits[node_idx] > max_logit:
                    max_logit = logits[node_idx]
            sum_exp = 0.0
            for node_idx in range(NODE_COUNT):
                sum_exp += np.exp(logits[node_idx] - max_logit)
            negll += np.log(sum_exp) + max_logit - logits[target_index[trial_idx, step_idx]]

    return negll


# ═══════════════════════════════════════════════════════════════════════════════
# Stopping 阶段 Numba 内核
# ═══════════════════════════════════════════════════════════════════════════════
# 停止阶段建模：在每个时间步，决策值 D_t 超过阈值 θ_stop 时停止探索。
# 用 sigmoid 函数将 (D_t - θ_stop) 映射到停止概率，然后计算二分类交叉熵。

@njit(cache=True)
def _negll_stopping_batch_numba_kernel(
    theta_stop: float,
    beta_s: float,
    d_padded: np.ndarray,
    active_mask: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Stopping 阶段批量负对数似然（Numba 内核）。
    
    停止决策建模为每个时间步的二分类问题：label=1 表示在该步停止。
    使用 sigmoid 映射：p(stop) = sigmoid(β_s * (D_t - θ_stop))。
    
    Parameters
    ----------
    theta_stop : float
        停止阈值参数。
    beta_s : float
        sigmoid 斜率（逆温度）参数。
    d_padded : np.ndarray, shape (n_trials, l_max)
        padding 后的决策值序列 D_t。
    active_mask : np.ndarray, shape (n_trials, l_max)
        标记有效步长的布尔掩码。
    labels : np.ndarray, shape (n_trials, l_max)
        二分类标签（1=在该步停止）。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    n_trials, l_max = d_padded.shape
    negll = 0.0
    for trial_idx in range(n_trials):
        for step_idx in range(l_max):
            if not active_mask[trial_idx, step_idx]:
                continue
            # 计算停止概率 p = sigmoid(β_s * (D_t - θ_stop))
            prob = _sigmoid_numba(beta_s * (d_padded[trial_idx, step_idx] - theta_stop))
            # 数值稳定性保护：将概率裁剪到 [1e-12, 1-1e-12]
            if prob < 1e-12:
                prob = 1e-12
            elif prob > 1.0 - 1e-12:
                prob = 1.0 - 1e-12
            label = labels[trial_idx, step_idx]
            # 二分类交叉熵：NLL = -[y*log(p) + (1-y)*log(1-p)]
            negll -= label * np.log(prob) + (1.0 - label) * np.log1p(-prob)
    return negll


# ═══════════════════════════════════════════════════════════════════════════════
# Choice 阶段 Numba 内核
# ═══════════════════════════════════════════════════════════════════════════════
# 选择阶段建模：在每个 trial 结束时，基于 8 条合法路径的最终信念
# （mu_path, sigma_path），通过 softmax 选择其中一条路径。
# 特征为每条路径上 3 个节点的信念均值。

@njit(cache=True)
def _negll_choice_batch_numba_kernel(
    beta_choice_v: float,
    beta_choice_u: float,
    final_mu_path: np.ndarray,
    final_sigma_path: np.ndarray,
    chosen_indices: np.ndarray,
    normalization_code: int,
) -> float:
    """Choice 阶段批量负对数似然（Numba 内核）。
    
    对每条合法路径计算线性得分：
        score = β_choice_v * μ_path + β_choice_u * σ_path
    然后用 softmax 将得分转为概率分布，计算所选路径的交叉熵。
    
    Parameters
    ----------
    beta_choice_v : float
        value (mu) 的权重系数。
    beta_choice_u : float
        uncertainty (sigma) 的权重系数。
    final_mu_path : np.ndarray, shape (n_trials, 8)
        每个 trial 最终时刻 8 条路径的期望值。
    final_sigma_path : np.ndarray, shape (n_trials, 8)
        每个 trial 最终时刻 8 条路径的不确定性。
    chosen_indices : np.ndarray, shape (n_trials,)
        每个 trial 实际选择的路径索引 (0..7)。
    normalization_code : int
        归一化模式编码（0=raw, 1=stepwise_zscore, 2=global_scaling）。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    n_trials, n_paths = final_mu_path.shape
    negll = 0.0
    mu_vec = np.empty(n_paths, dtype=np.float64)
    sigma_vec = np.empty(n_paths, dtype=np.float64)
    logits = np.empty(n_paths, dtype=np.float64)

    # 如果是 global_scaling，先计算全局统计量（跨所有 trial 和 path）
    global_mu_mean = 0.0
    global_mu_std = 1.0
    global_sigma_mean = 0.0
    global_sigma_std = 1.0
    if normalization_code == _NORM_GLOBAL_SCALING:
        global_mu_mean, global_mu_std = _compute_mean_std_all_numba(final_mu_path)
        global_sigma_mean, global_sigma_std = _compute_mean_std_all_numba(final_sigma_path)

    for trial_idx in range(n_trials):
        # ── 特征归一化 ────────────────────────────────────────────────────
        if normalization_code == _NORM_RAW:
            for path_idx in range(n_paths):
                mu_vec[path_idx] = final_mu_path[trial_idx, path_idx]
                sigma_vec[path_idx] = final_sigma_path[trial_idx, path_idx]
        elif normalization_code == _NORM_STEPWISE_ZSCORE:
            mu_mean, mu_std = _compute_mean_std_1d_numba(final_mu_path[trial_idx])
            sigma_mean, sigma_std = _compute_mean_std_1d_numba(final_sigma_path[trial_idx])
            for path_idx in range(n_paths):
                if mu_std <= ZSCORE_EPS:
                    mu_vec[path_idx] = 0.0
                else:
                    mu_vec[path_idx] = (final_mu_path[trial_idx, path_idx] - mu_mean) / mu_std
                if sigma_std <= ZSCORE_EPS:
                    sigma_vec[path_idx] = 0.0
                else:
                    sigma_vec[path_idx] = (final_sigma_path[trial_idx, path_idx] - sigma_mean) / sigma_std
        else:
            for path_idx in range(n_paths):
                if global_mu_std <= ZSCORE_EPS:
                    mu_vec[path_idx] = 0.0
                else:
                    mu_vec[path_idx] = (final_mu_path[trial_idx, path_idx] - global_mu_mean) / global_mu_std
                if global_sigma_std <= ZSCORE_EPS:
                    sigma_vec[path_idx] = 0.0
                else:
                    sigma_vec[path_idx] = (final_sigma_path[trial_idx, path_idx] - global_sigma_mean) / global_sigma_std

        # ── 线性得分与 Softmax ────────────────────────────────────────────
        # logit = β_v * mu_vec + β_u * sigma_vec
        # NLL = log(∑exp(logit_j)) - logit[chosen_index]
        # 使用 log-sum-exp 技巧保证数值稳定
        max_logit = -1e300
        for path_idx in range(n_paths):
            logits[path_idx] = beta_choice_v * mu_vec[path_idx] + beta_choice_u * sigma_vec[path_idx]
            if logits[path_idx] > max_logit:
                max_logit = logits[path_idx]
        sum_exp = 0.0
        for path_idx in range(n_paths):
            sum_exp += np.exp(logits[path_idx] - max_logit)
        negll += np.log(sum_exp) + max_logit - logits[chosen_indices[trial_idx]]
    return negll


# ═══════════════════════════════════════════════════════════════════════════════
# 数据准备函数
# ═══════════════════════════════════════════════════════════════════════════════
# 这些函数将 trial 级字典列表转换为 numpy 批量数组，供 Numba 内核消费。
# 包括 padding 对齐、mask 生成、参数命名规范化等功能。
#   prepare_exploration_data:  探索阶段 trial 列表 → 批量数组
#   prepare_stopping_data:     停止阶段 belief 轨迹 → padding 数组
#   prepare_choice_data:       选择阶段 trial+belief → 路径 belief 矩阵

def _expand_explore_params_from_array(
    param_array: np.ndarray,
    prepared: dict[str, Any],
) -> np.ndarray:
    """把动态 exploration 参数展开成统一内部顺序。
    
    将外部传入的模型族参数（由 model_spec 决定哪些参数存在）映射到
    _EXPLORATION_PARAM_ORDER 定义的完整 13 参数向量。缺失的偏置项置零。
    
    Parameters
    ----------
    param_array : np.ndarray
        外部参数数组，长度取决于 model_spec 的 update_mode 和 enabled_biases。
    prepared : dict
        包含 "model_spec" 和 "param_keys" 的数据字典。
    
    Returns
    -------
    np.ndarray
        长度为 13 的完整参数向量，按 _EXPLORATION_PARAM_ORDER 排列。
    """
    spec = normalize_model_spec(prepared["model_spec"])
    params = np.zeros(len(_EXPLORATION_PARAM_ORDER), dtype=np.float64)
    param_dict = dict(
        zip(
            prepared["param_keys"],
            np.asarray(param_array, dtype=np.float64).tolist(),
            strict=True,
        )
    )

    # 处理 sigma_prior：可学习或固定值
    if spec["sigma_prior_mode"] == "learn":
        params[0] = float(param_dict["sigma_prior"])
    else:
        params[0] = float(spec["sigma_prior_value"])
    # 根据 update_mode 填充 endpoint 观测噪声参数
    #   single:      init 和 explore 共享同一对 (eta_obs, lambda_frac_obs)
    #   init_sigma:  共享 lambda_frac_obs，但 eta_obs 分开
    #   separate:    完全独立的 (eta_obs, lambda_frac_obs) 对
    if spec["update_mode"] == "single":
        params[1] = float(param_dict["eta_obs"])
        params[2] = float(param_dict["lambda_frac_obs"])
        params[3] = float(param_dict["eta_obs"])
        params[4] = float(param_dict["lambda_frac_obs"])
    elif spec["update_mode"] == "init_sigma":
        params[1] = float(param_dict["eta_obs_init"])
        params[2] = float(param_dict["lambda_frac_obs"])
        params[3] = float(param_dict["eta_obs_explore"])
        params[4] = float(param_dict["lambda_frac_obs"])
    else:
        params[1] = float(param_dict["eta_obs_init"])
        params[2] = float(param_dict["lambda_frac_obs_init"])
        params[3] = float(param_dict["eta_obs_explore"])
        params[4] = float(param_dict["lambda_frac_obs_explore"])

    # 连续权重参数
    params[5] = float(param_dict["beta_v"])
    params[6] = float(param_dict["beta_u"])
    params[7] = float(param_dict["beta_d"])
    # 离散偏置参数（如果 model_spec 未启用则置零）
    params[8] = float(param_dict.get("beta_side", 0.0))
    params[9] = float(param_dict.get("beta_switch", 0.0))
    params[10] = float(param_dict.get("beta_class1", 0.0))
    params[11] = float(param_dict.get("beta_class2", 0.0))
    params[12] = float(param_dict.get("beta_class3", 0.0))
    return params


def prepare_exploration_data(
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
    param_keys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """把 exploration 阶段的 trial 列表预处理成可重复复用的批量数组。
    
    处理内容：
      - 从 geom 字典提取距离矩阵、路径索引、左右侧标记、节点类别
      - 将变长注视序列用 0-padding 对齐到最长长度 t_max
      - 生成 active_mask 标记有效注视步长
      - 生成 target_index（0-based 节点索引）用于交叉熵
    
    Parameters
    ----------
    trials : list[dict]
        每个 dict 包含 "fixation_seq", "node_rewards", "trial_id" 等字段。
    geom : dict
        几何信息字典，包含 dist_matrix, path_indices, side_left_mask 等。
    model_spec : dict or None
        模型族规格。
    param_keys : list[str] or None
        参数名称列表，用于后续参数展开时对齐。
    
    Returns
    -------
    dict
        包含全部预处理数据的字典，可直接传入 _negll_exploration_batch_numba_kernel。
    """
    spec = normalize_model_spec(model_spec)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    if dist_matrix.shape != (15, 15):
        raise ValueError(f"dist_matrix must have shape (15, 15), got {dist_matrix.shape}.")

    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape (8, 3), got {path_indices.shape}.")

    n_trials = len(trials)
    fixation_lengths = [len(as_fixation_list(trial["fixation_seq"])) for trial in trials]
    t_max = max(fixation_lengths, default=0)

    node_rewards = np.empty((n_trials, NODE_COUNT), dtype=np.float64)
    fix_padded = np.zeros((n_trials, t_max), dtype=np.int64)
    target_index = np.zeros((n_trials, t_max), dtype=np.int64)
    active_mask = np.zeros((n_trials, t_max), dtype=bool)
    trial_ids = np.empty(n_trials, dtype=np.int64)
    obs_z_init = np.zeros((n_trials, NODE_COUNT), dtype=np.float64)
    obs_z_explore = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)

    for trial_idx, trial in enumerate(trials):
        rewards = as_float64_vector(trial["node_rewards"], NODE_COUNT, "node_rewards")
        fixation_seq = as_fixation_list(trial["fixation_seq"])
        node_rewards[trial_idx] = rewards
        trial_ids[trial_idx] = int(trial["trial_id"])
        for step_idx, fixation_node in enumerate(fixation_seq):
            fix_padded[trial_idx, step_idx] = int(fixation_node)
            target_index[trial_idx, step_idx] = int(fixation_node) - 1
            active_mask[trial_idx, step_idx] = True

    if spec.get("observation_mode", "expected") == "sampled_mean":
        noise_scale = 1.0 / np.sqrt(float(spec.get("observation_samples", 1)))
        for trial_idx in range(n_trials):
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [int(spec.get("observation_seed", 0)), int(trial_ids[trial_idx])]
                )
            )
            obs_z_init[trial_idx] = rng.normal(
                loc=0.0,
                scale=noise_scale,
                size=NODE_COUNT,
            )
            for step_idx in range(t_max):
                if active_mask[trial_idx, step_idx]:
                    obs_z_explore[trial_idx, step_idx] = rng.normal(
                        loc=0.0,
                        scale=noise_scale,
                        size=NODE_COUNT,
                    )

    return {
        "node_rewards": node_rewards,
        "fix_padded": fix_padded,
        "active_mask": active_mask,
        "target_index": target_index,
        "obs_z_init": obs_z_init,
        "obs_z_explore": obs_z_explore,
        # dist_matrix[:, 1:15]: 从 15 个位置（含中心 O）到 14 个节点的距离
        # 索引 0 对应中心 O，1..14 对应节点
        "dist_to_nodes": np.asarray(dist_matrix[:, 1:15], dtype=np.float64),
        "dmax": float(np.max(dist_matrix)),
        "side_left_mask": np.asarray(geom["side_left_mask"], dtype=np.float64),
        "position_class_index": np.asarray(geom["position_class_index"], dtype=np.int64),
        "path_indices": path_indices,
        "trial_ids": trial_ids,
        "model_spec": spec,
        "observation_mode_code": _observation_mode_code(spec.get("observation_mode", "expected")),
        "param_keys": tuple(param_keys or ()),
    }


def prepare_stopping_data(belief_trajs: list[dict]) -> dict[str, Any]:
    """把 stopping 阶段需要的 D_t 序列整理成 padding + mask 形式。
    
    从每个 trial 的信念轨迹（mu_path_traj, sigma_path_traj）中
    通过 compute_D_seq 计算决策值序列 D_t，然后 padding 对齐。
    每个 trial 的 label 在最后一步为 1（标记停止），其余为 0。
    
    Parameters
    ----------
    belief_trajs : list[dict]
        每个 dict 包含 "mu_path_traj" 和 "sigma_path_traj" 字段。
    
    Returns
    -------
    dict
        包含 D_padded, active_mask, labels, trial_ids。
    """
    d_seq_list = [
        compute_D_seq(traj["mu_path_traj"], traj["sigma_path_traj"]) for traj in belief_trajs
    ]
    n_trials = len(d_seq_list)
    lengths = [int(d_seq.shape[0]) for d_seq in d_seq_list]
    l_max = max(lengths, default=0)

    d_padded = np.zeros((n_trials, l_max), dtype=np.float64)
    active_mask = np.zeros((n_trials, l_max), dtype=bool)
    labels = np.zeros((n_trials, l_max), dtype=np.int64)
    trial_ids = np.arange(n_trials, dtype=np.int64)

    for trial_idx, d_seq in enumerate(d_seq_list):
        d_values = np.asarray(d_seq, dtype=np.float64)
        if d_values.ndim != 1 or d_values.size == 0:
            raise ValueError(f"D_seq must be a non-empty 1D array, got {d_values.shape}.")
        length = d_values.shape[0]
        d_padded[trial_idx, :length] = d_values
        active_mask[trial_idx, :length] = True
        # 停止标签：每个 trial 只在最后一步标记为停止（label=1）
        labels[trial_idx, length - 1] = 1

    return {
        "D_padded": d_padded,
        "active_mask": active_mask,
        "labels": labels,
        "trial_ids": trial_ids,
    }


def prepare_choice_data(
    trials: list[dict],
    belief_trajs: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    """把 choice 阶段整理成最终路径 belief 的矩阵形式。
    
    从每个 trial 的信念轨迹中提取最后一步的 8 条路径信念（mu_path, sigma_path），
    并与该 trial 选择的路径组合成 (特征矩阵, 标签索引) 数据对。
    
    Parameters
    ----------
    trials : list[dict]
        每个 dict 包含 "chosen_path" 和 "trial_id" 字段。
    belief_trajs : list[dict]
        与 trials 同索引的信念轨迹，包含 "mu_path_traj" 和 "sigma_path_traj"。
    geom : dict
        包含 "legal_paths"（可选，默认为 LEGAL_PATHS）。
    model_spec : dict or None
        模型族规格。
    
    Returns
    -------
    dict
        包含 final_mu_path, final_sigma_path, chosen_indices, trial_ids, model_spec。
    """
    spec = normalize_model_spec(model_spec)
    if len(trials) != len(belief_trajs):
        raise ValueError(
            "trials and belief_trajs must have the same length, "
            f"got {len(trials)} and {len(belief_trajs)}."
        )

    legal_paths = list(geom.get("legal_paths", LEGAL_PATHS))
    path_to_index = {path: idx for idx, path in enumerate(legal_paths)}

    n_trials = len(trials)
    final_mu_path = np.empty((n_trials, PATH_COUNT), dtype=np.float64)
    final_sigma_path = np.empty((n_trials, PATH_COUNT), dtype=np.float64)
    chosen_indices = np.empty(n_trials, dtype=np.int64)
    trial_ids = np.empty(n_trials, dtype=np.int64)

    for trial_idx, (trial, traj) in enumerate(zip(trials, belief_trajs, strict=True)):
        mu_path_traj = np.asarray(traj["mu_path_traj"], dtype=np.float64)
        sigma_path_traj = np.asarray(traj["sigma_path_traj"], dtype=np.float64)
        if mu_path_traj.ndim != 2 or mu_path_traj.shape[1] != PATH_COUNT:
            raise ValueError(
                f"mu_path_traj must have shape (T+1, 8), got {mu_path_traj.shape}."
            )
        if sigma_path_traj.shape != mu_path_traj.shape:
            raise ValueError(
                "sigma_path_traj must have the same shape as mu_path_traj, "
                f"got {sigma_path_traj.shape} and {mu_path_traj.shape}."
            )

        normalized_path = normalize_path(trial["chosen_path"])
        if normalized_path not in path_to_index:
            raise ValueError(f"chosen_path {normalized_path} is not a legal path.")

        final_mu_path[trial_idx] = as_float64_vector(
            mu_path_traj[-1],
            PATH_COUNT,
            "mu_path_traj[-1]",
        )
        final_sigma_path[trial_idx] = as_float64_vector(
            sigma_path_traj[-1],
            PATH_COUNT,
            "sigma_path_traj[-1]",
        )
        chosen_indices[trial_idx] = path_to_index[normalized_path]
        trial_ids[trial_idx] = int(trial["trial_id"])

    return {
        "final_mu_path": final_mu_path,
        "final_sigma_path": final_sigma_path,
        "chosen_indices": chosen_indices,
        "trial_ids": trial_ids,
        "model_spec": spec,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 并行化基础设施
# ═══════════════════════════════════════════════════════════════════════════════
# _validate_backend:  验证后端的有效性（目前仅支持 numba）
# _chunk_bounds:      将 n_trials 均匀分割为 n_jobs 个区间
# _slice_prepared:    从 prepared 字典中按区间切片子集
# _negll_*_chunk:     单个块的 NLL 计算包装（供 Parallel 调用）
# negll_*_batch:      统一入口：单块直接计算，多块用 joblib 并行求和

def _validate_backend(backend: str) -> str:
    """验证后端是否有效，并确保 numba 已安装。"""
    backend_name = str(backend).lower()
    if backend_name not in {"numba"}:
        raise ValueError(f"backend must be 'numba', got {backend!r}.")
    if not NUMBA_AVAILABLE:
        raise ImportError("NLL computation requires numba to be installed.")
    return backend_name


def _chunk_bounds(n_trials: int, n_jobs: int) -> list[tuple[int, int]]:
    """将 n_trials 个 trial 划分到 n_jobs 个并行块。
    
    使用 np.linspace 确保块大小尽可能均匀，返回 [(start, end), ...] 区间列表。
    每个区间为左闭右开 [start, end)。
    """
    if n_trials <= 0:
        return []
    n_chunks = min(max(1, int(n_jobs)), n_trials)
    bounds = np.linspace(0, n_trials, n_chunks + 1, dtype=np.int64)
    return [
        (int(bounds[idx]), int(bounds[idx + 1]))
        for idx in range(n_chunks)
        if int(bounds[idx]) < int(bounds[idx + 1])
    ]


def _slice_prepared(
    prepared: dict[str, Any],
    start: int,
    end: int,
    row_keys: set[str],
) -> dict[str, Any]:
    """从 prepared 字典中切片出 [start:end) 的 trial 子集。
    
    Parameters
    ----------
    prepared : dict
        预处理数据字典。
    start : int
        起始 trial 索引。
    end : int
        结束 trial 索引（不含）。
    row_keys : set of str
        哪些键的值需要按 trial 维度切片（其他键原样保留）。
    
    Returns
    -------
    dict
        切片后的子集字典。
    """
    chunk: dict[str, Any] = {}
    for key, value in prepared.items():
        if key in row_keys:
            chunk[key] = np.asarray(value[start:end])
        else:
            chunk[key] = value
    return chunk


# ═══════════════════════════════════════════════════════════════════════════════
# 单块 NLL 计算入口（供内部与并行使用）
# ═══════════════════════════════════════════════════════════════════════════════

def negll_exploration_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 exploration 批量负对数似然。
    
    将外部参数数组展开为完整参数向量后调用 Numba 内核。
    """
    _validate_backend("numba")
    full = _expand_explore_params_from_array(param_array, prepared)
    spec = normalize_model_spec(prepared["model_spec"])
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    return float(
        _negll_exploration_batch_numba_kernel(
            np.asarray(full, dtype=np.float64),
            np.asarray(prepared["node_rewards"], dtype=np.float64),
            np.asarray(prepared["fix_padded"], dtype=np.int64),
            np.asarray(prepared["active_mask"], dtype=np.bool_),
            np.asarray(prepared["target_index"], dtype=np.int64),
            np.asarray(prepared["obs_z_init"], dtype=np.float64),
            np.asarray(prepared["obs_z_explore"], dtype=np.float64),
            np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
            float(prepared["dmax"]),
            np.asarray(prepared["side_left_mask"], dtype=np.float64),
            np.asarray(prepared["position_class_index"], dtype=np.int64),
            _normalization_code(spec["normalization"]),
            int(
                prepared.get(
                    "observation_mode_code",
                    _observation_mode_code(spec.get("observation_mode", "expected")),
                )
            ),
            bool(use_side),
            bool(use_switch),
            bool(use_class),
        )
    )


def negll_stopping_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 stopping 批量负对数似然。"""
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    return float(
        _negll_stopping_batch_numba_kernel(
            float(params[0]),
            float(params[1]),
            np.asarray(prepared["D_padded"], dtype=np.float64),
            np.asarray(prepared["active_mask"], dtype=np.bool_),
            np.asarray(prepared["labels"], dtype=np.float64),
        )
    )


def negll_choice_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 choice 批量负对数似然。"""
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    spec = normalize_model_spec(prepared["model_spec"])
    return float(
        _negll_choice_batch_numba_kernel(
            float(params[0]),
            float(params[1]),
            np.asarray(prepared["final_mu_path"], dtype=np.float64),
            np.asarray(prepared["final_sigma_path"], dtype=np.float64),
            np.asarray(prepared["chosen_indices"], dtype=np.int64),
            _normalization_code(spec["normalization"]),
        )
    )


# ── 块级包装函数：供 joblib Parallel 调用 ──────────────────────────────────

def _negll_exploration_chunk(
    param_array: np.ndarray,
    chunk_prepared: dict[str, Any],
) -> float:
    """Compute exploration NLL for a single chunk (numba backend only)."""
    return negll_exploration_batch_numba(param_array, chunk_prepared)


def _negll_stopping_chunk(
    param_array: np.ndarray,
    chunk_prepared: dict[str, Any],
) -> float:
    """Compute stopping NLL for a single chunk (numba backend only)."""
    return negll_stopping_batch_numba(param_array, chunk_prepared)


def _negll_choice_chunk(
    param_array: np.ndarray,
    chunk_prepared: dict[str, Any],
) -> float:
    """Compute choice NLL for a single chunk (numba backend only)."""
    return negll_choice_batch_numba(param_array, chunk_prepared)


# ═══════════════════════════════════════════════════════════════════════════════
# 并行批量 NLL 入口（面向优化器的主要 API）
# ═══════════════════════════════════════════════════════════════════════════════
# 这些是优化器调用的顶层函数。当 n_jobs > 1 且 trial 数量足够时，
# 使用 joblib.Parallel 将 trial 切块后并行计算各块 NLL，然后求和。
# 单块情况下直接调用内部函数以避免不必要的进程开销。

def negll_exploration_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
    n_jobs: int = 1,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> float:
    """exploration 阶段统一入口：numba 后端，支持块级并行。
    
    Parameters
    ----------
    param_array : np.ndarray
        当前参数值，长度由 model_spec 决定。
    prepared : dict
        prepare_exploration_data 返回的数据字典。
    backend : str
        后端名称，目前仅支持 "numba"。
    n_jobs : int
        并行工作的进程数（1 表示不并行）。
    parallel_backend : str
        joblib 的后端类型（如 "loky", "threading"）。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["node_rewards"].shape[0] <= 1:
        return _negll_exploration_chunk(params, prepared)

    row_keys = {
        "node_rewards",
        "fix_padded",
        "active_mask",
        "target_index",
        "obs_z_init",
        "obs_z_explore",
        "trial_ids",
    }
    bounds = _chunk_bounds(int(prepared["node_rewards"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=parallel_backend)(
        delayed(_negll_exploration_chunk)(
            params,
            _slice_prepared(prepared, start, end, row_keys),
        )
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


def negll_stopping_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
    n_jobs: int = 1,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> float:
    """stopping 阶段统一入口：numba 后端，支持块级并行。
    
    Parameters
    ----------
    param_array : np.ndarray
        [theta_stop, beta_s]。
    prepared : dict
        prepare_stopping_data 返回的数据字典。
    backend : str
        后端名称。
    n_jobs : int
        并行进程数。
    parallel_backend : str
        joblib 后端类型。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["D_padded"].shape[0] <= 1:
        return _negll_stopping_chunk(params, prepared)

    row_keys = {"D_padded", "active_mask", "labels", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["D_padded"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=parallel_backend)(
        delayed(_negll_stopping_chunk)(
            params,
            _slice_prepared(prepared, start, end, row_keys),
        )
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


def negll_choice_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
    n_jobs: int = 1,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> float:
    """choice 阶段统一入口：numba 后端，支持块级并行。
    
    Parameters
    ----------
    param_array : np.ndarray
        [beta_choice_v, beta_choice_u]。
    prepared : dict
        prepare_choice_data 返回的数据字典。
    backend : str
        后端名称。
    n_jobs : int
        并行进程数。
    parallel_backend : str
        joblib 后端类型。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["final_mu_path"].shape[0] <= 1:
        return _negll_choice_chunk(params, prepared)

    row_keys = {"final_mu_path", "final_sigma_path", "chosen_indices", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["final_mu_path"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=parallel_backend)(
        delayed(_negll_choice_chunk)(
            params,
            _slice_prepared(prepared, start, end, row_keys),
        )
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


# ── Per-trial NLL convenience wrappers (replaces removed loss.py) ──────
# 这些包装函数保持与已删除的 src/uncertainty/model/loss.py 相同的 API，用于:
#   1. 测试用例的向后兼容
#   2. 临时评估脚本
#   3. 单 trial 调试
# 新代码应使用 prepare_*_data + negll_*_batch 的组合。

def negll_exploration_trial_wrapper(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> float:
    """Convenience: compute exploration NLL using the batch numba backend.

    Maintains the same API as the removed src/uncertainty/model/loss.py negll_exploration()
    for backward compatibility with tests and ad-hoc evaluation.
    
    Parameters
    ----------
    explore_params : dict
        探索阶段参数字典，键名由 model_spec 决定。
    trials : list[dict]
        trial 字典列表。
    geom : dict
        几何信息字典。
    model_spec : dict or None
        模型族规格。
    
    Returns
    -------
    float
        负对数似然值。
    """
    spec = normalize_model_spec(model_spec)
    explore_keys = exploration_param_keys(spec)
    prepared = prepare_exploration_data(trials, geom, model_spec=spec, param_keys=explore_keys)
    param_array = np.array([float(explore_params[k]) for k in explore_keys], dtype=np.float64)
    return negll_exploration_batch(param_array, prepared)


def negll_stopping_trial_wrapper(
    stop_params: dict,
    D_seq_list: list[np.ndarray],
) -> float:
    """Convenience: compute stopping NLL using the batch numba backend.

    Maintains the same API as the removed src/uncertainty/model/loss.py negll_stopping().
    
    Parameters
    ----------
    stop_params : dict
        停止阶段参数字典，包含 "theta_stop" 和 "beta_s"。
    D_seq_list : list of np.ndarray
        各 trial 的决策值序列 D_t。
    
    Returns
    -------
    float
        负对数似然值。
    """
    from .params import STOP_BOUNDS
    STOP_KEYS_LOCAL = list(STOP_BOUNDS.keys())  # ["theta_stop", "beta_s"]

    d_padded, active_mask, labels = _prepare_stopping_arrays(D_seq_list)
    prepared = {
        "D_padded": d_padded,
        "active_mask": active_mask,
        "labels": labels,
        "trial_ids": np.arange(len(D_seq_list), dtype=np.int64),
    }
    param_array = np.array([float(stop_params[k]) for k in STOP_KEYS_LOCAL], dtype=np.float64)
    return negll_stopping_batch(param_array, prepared)


def _prepare_stopping_arrays(D_seq_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Internal: convert D_seq list to padded arrays matching prepare_stopping_data format.
    
    Parameters
    ----------
    D_seq_list : list of np.ndarray
        各 trial 的 D_t 序列。
    
    Returns
    -------
    tuple
        (d_padded, active_mask, labels)。
    """
    lengths = [int(d_seq.shape[0]) for d_seq in D_seq_list]
    l_max = max(lengths, default=0)
    n_trials = len(D_seq_list)
    d_padded = np.zeros((n_trials, l_max), dtype=np.float64)
    active_mask = np.zeros((n_trials, l_max), dtype=bool)
    labels = np.zeros((n_trials, l_max), dtype=np.int64)
    for trial_idx, d_seq in enumerate(D_seq_list):
        d_values = np.asarray(d_seq, dtype=np.float64)
        length = d_values.shape[0]
        d_padded[trial_idx, :length] = d_values
        active_mask[trial_idx, :length] = True
        labels[trial_idx, length - 1] = 1
    return d_padded, active_mask, labels


def negll_choice_trial_wrapper(
    choice_params: dict,
    final_states: list[tuple[np.ndarray, np.ndarray]],
    chosen_indices: list[int],
    model_spec: dict | None = None,
) -> float:
    """Convenience: compute choice NLL using the batch numba backend.

    Maintains the same API as the removed src/uncertainty/model/loss.py negll_choice().
    
    Parameters
    ----------
    choice_params : dict
        选择阶段参数字典，包含 "beta_choice_v" 和 "beta_choice_u"。
    final_states : list of tuple
        各 trial 的 (mu_path, sigma_path) 最终信念。
    chosen_indices : list of int
        各 trial 选择的路径索引。
    model_spec : dict or None
        模型族规格。
    
    Returns
    -------
    float
        负对数似然值。
    """
    from .params import CHOICE_BOUNDS
    CHOICE_KEYS_LOCAL = list(CHOICE_BOUNDS.keys())  # ["beta_choice_v", "beta_choice_u"]
    spec = normalize_model_spec(model_spec)

    n_trials = len(final_states)
    final_mu_path = np.empty((n_trials, PATH_COUNT), dtype=np.float64)
    final_sigma_path = np.empty((n_trials, PATH_COUNT), dtype=np.float64)
    for trial_idx, (mu_path, sigma_path) in enumerate(final_states):
        final_mu_path[trial_idx] = as_float64_vector(mu_path, PATH_COUNT, "mu_path")
        final_sigma_path[trial_idx] = as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")

    prepared = {
        "final_mu_path": final_mu_path,
        "final_sigma_path": final_sigma_path,
        "chosen_indices": np.array(chosen_indices, dtype=np.int64),
        "trial_ids": np.arange(n_trials, dtype=np.int64),
        "model_spec": spec,
    }
    param_array = np.array([float(choice_params[k]) for k in CHOICE_KEYS_LOCAL], dtype=np.float64)
    return negll_choice_batch(param_array, prepared)


# 停止/选择参数的键列表，直接从边界字典生成，保证与 constants 中的定义同步
STOP_KEYS = list(STOP_BOUNDS.keys())
CHOICE_KEYS = list(CHOICE_BOUNDS.keys())


def _default_parallel_jobs() -> int:
    """Return the number of available CPU cores, minimum 1."""
    # 获取CPU核心数用于并行计算，至少为1
    return max(1, os.cpu_count() or 1)


# --- exploration 参数键的动态生成 ---
# exploration 参数键不是固定的，而是根据 model_spec 中的 update_mode 和 enabled_biases
# 动态决定。例如 separate 模式会比 single 模式多出 init/explore 两套 endpoint 参数。
# 这里同时生成默认参数和边界，供后续拟合函数使用。

def get_explore_keys(model_spec: dict | None = None) -> list[str]:
    """根据 model_spec 动态生成 exploration 参数键。"""
    return exploration_param_keys(model_spec)


# 用默认 model_spec 预生成键列表和边界，保证模块级常量一致
EXPLORE_KEYS = get_explore_keys(DEFAULT_MODEL_SPEC)
EXPLORE_BOUNDS = {key: EXPLORE_BOUNDS_BASE[key] for key in EXPLORE_KEYS}


def get_default_explore_params(model_spec: dict | None = None) -> dict[str, float]:
    """根据 model_spec 生成 exploration 默认参数。"""
    spec = normalize_model_spec(model_spec)
    eta_init, lambda_frac_init = sigma0_sigma_max_to_eta_lambda_frac(0.2, 2.5, SIGMA_MAX_CAP)
    eta_explore, lambda_frac_explore = sigma0_sigma_max_to_eta_lambda_frac(0.2, 2.5, SIGMA_MAX_CAP)
    # 基础参数：先验标准差和三个软最大温度的初始猜测
    params: dict[str, float] = {
        "sigma_prior": float(spec["sigma_prior_value"]),
        "beta_v": 1,
        "beta_u": 0.5,
        "beta_d": 0.5,
    }
    # 根据更新模式补充不同的噪声/学习率参数
    if spec["update_mode"] == "single":
        params.update(
            {
                "eta_obs": eta_explore,
                "lambda_frac_obs": lambda_frac_explore,
            }
        )
    elif spec["update_mode"] == "init_sigma":
        params.update(
            {
                "eta_obs_init": eta_init,
                "eta_obs_explore": eta_explore,
                "lambda_frac_obs": lambda_frac_explore,
            }
        )
    else:
        # separate 模式：初始化和探索阶段各自有独立的 endpoint 参数
        params.update(
            {
                "eta_obs_init": eta_init,
                "lambda_frac_obs_init": lambda_frac_init,
                "eta_obs_explore": eta_explore,
                "lambda_frac_obs_explore": lambda_frac_explore,
            }
        )

    # 根据启用的偏置项补充相应的参数
    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        params["beta_side"] = 0.3
    if "switch" in enabled:
        params["beta_switch"] = -0.8
    if "class" in enabled:
        params["beta_class1"] = 2.1
        params["beta_class2"] = 1.4
        params["beta_class3"] = 1
    return params


# ===========================================================================
# 参数打包/解包工具函数
# 优化器处理的是 numpy 向量，但上层接口使用 dict。
# _pack / _unpack 负责两者之间的转换，保证键顺序一致。
# ===========================================================================

def _pack(params: dict, keys: list[str]) -> np.ndarray:
    """按给定顺序把参数 dict 打包成优化器使用的向量。"""
    return np.array([float(params[key]) for key in keys], dtype=np.float64)


def _unpack(x: np.ndarray, keys: list[str]) -> dict:
    """把优化器向量还原成文档接口使用的参数 dict。"""
    return dict(zip(keys, np.asarray(x, dtype=np.float64).tolist(), strict=True))


def _bounds_list(bounds_dict: dict, keys: list[str]) -> list[tuple[float, float]]:
    """按键顺序返回 `scipy.optimize` 所需的 bounds 列表。"""
    return [tuple(bounds_dict[key]) for key in keys]


# ===========================================================================
# L-BFGS-B 多起点 restart 策略
# 第一次用基准初值，后续 restart 在基准初值上叠加小量高斯噪声（抖动），
# 然后 clip 到有效边界内。这增加了逃离局部极小的概率。
# ===========================================================================

# ===========================================================================
# 第一阶段：Exploration 拟合
# 目标：找到最优的贝叶斯更新参数（观测噪声、学习率等）和
#       探索策略参数（value/uncertainty/distance 的软最大温度），
#       使得模型预测的注视序列与真实注视序列的负对数似然最小。
# 只使用注视到第一次选择（choice-1）之间的数据。
# ===========================================================================

def fit_exploration(
    trials: list[dict],
    geom: dict,
    init_explore_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """使用带显式边界的优化器拟合 exploration 参数。

    返回 (完整参数字典, 对数似然值)。
    对数似然由负对数似然取反得到（因此越大越好）。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # global_scaling 需要至少一个 trial 来计算全局 scaler，提前校验
    if spec["normalization"] == "global_scaling" and not trials:
        raise ValueError(
            "normalization='global_scaling' requires at least one trial "
            "to compute the global scaler."
        )
    keys = get_explore_keys(spec)
    bounds = _bounds_list(EXPLORE_BOUNDS_BASE, keys)
    x0_base = _pack(init_explore_params, keys)

    # 预处理数据：将 trial 原始数据转为批量计算所需格式，可复用
    prepared = (
        prepared_data
        if prepared_data is not None
        else prepare_exploration_data(trials, geom, model_spec=spec, param_keys=keys)
    )

    # 闭包目标函数：接收参数向量，返回负对数似然
    def objective(x: np.ndarray) -> float:
        return negll_exploration_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    # 调用统一优化入口
    best_x, best_val = _optimize_with_strategy(
        objective=objective,
        x0_base=x0_base,
        bounds=bounds,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name="exploration",
        lbfgsb_options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7},
    )
    # 返回完整参数字典（包含固定参数 + 默认值 + 优化结果）
    best_params = {
        **EXPLORE_FIXED_PARAMS,
        **get_default_explore_params(spec),
        **_unpack(best_x, keys),
    }
    best_params = add_observation_endpoint_derived_params(best_params, spec)
    return best_params, -best_val


# ===========================================================================
# 第二阶段准备：计算 belief 轨迹
# 给定拟合好的 exploration 参数，重放全部 trial 的前向过程，
# 得到每个时间步的信念状态 (value mean, value variance 等)。
# ===========================================================================

def compute_belief_trajectories(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> tuple[list[dict], dict[str, np.ndarray] | None]:
    """在给定 exploration 参数下重放全部 trial，得到 belief 轨迹。"""
    return run_trials_forward(explore_params, trials, geom, model_spec=model_spec)


# ===========================================================================
# 第二阶段：Stopping 拟合
# 目标：在已计算好的信念轨迹上，拟合 stopping 规则的参数。
# 确定参与者何时停止探索并做出选择的条件概率。
# ===========================================================================

def fit_stopping(
    belief_trajs: list[dict],
    init_stop_params: dict,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """在预先计算好的 belief 轨迹上拟合 stopping 规则。

    返回 (参数字典, 对数似然值)。
    """
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()
    prepared = prepared_data if prepared_data is not None else prepare_stopping_data(belief_trajs)
    bounds = _bounds_list(STOP_BOUNDS, STOP_KEYS)
    x0_base = _pack(init_stop_params, STOP_KEYS)

    def objective(x: np.ndarray) -> float:
        return negll_stopping_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    best_x, best_val = _optimize_with_strategy(
        objective=objective,
        x0_base=x0_base,
        bounds=bounds,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name="stopping",
        lbfgsb_options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
    )
    return _unpack(best_x, STOP_KEYS), -best_val


# ===========================================================================
# 第三阶段：Choice 拟合
# 目标：在每个 trial 的最终信念状态上，拟合选择参数。
# 确定参与者如何根据最终信念从三条路径中选择一条。
# ===========================================================================

def fit_choice(
    trials: list[dict],
    belief_trajs: list[dict],
    geom: dict,
    init_choice_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """在每个 trial 的最终 belief state 上拟合 2 个 choice 参数。

    返回 (参数字典, 对数似然值)。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()
    prepared = (
        prepared_data
        if prepared_data is not None
        else prepare_choice_data(trials, belief_trajs, geom, model_spec=spec)
    )
    bounds = _bounds_list(CHOICE_BOUNDS, CHOICE_KEYS)
    x0_base = _pack(init_choice_params, CHOICE_KEYS)

    def objective(x: np.ndarray) -> float:
        return negll_choice_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    best_x, best_val = _optimize_with_strategy(
        objective=objective,
        x0_base=x0_base,
        bounds=bounds,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name="choice",
        lbfgsb_options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
    )
    return _unpack(best_x, CHOICE_KEYS), -best_val


# ===========================================================================
# 完整三阶段管线
# fit_subject(): 对一个 subject 的所有 trial 执行完整的探索→停止→选择拟合
# 步骤：
#   1. 用原始注视数据拟合 exploration 参数
#   2. 用拟合好的 exploration 参数重放所有 trial，生成信念轨迹
#   3. 在信念轨迹上拟合 stopping 参数
#   4. 在最终信念状态上拟合 choice 参数
# 最终返回包含三阶段参数和对数似然的嵌套字典。
# ===========================================================================

def fit_subject(
    trials: list[dict],
    geom: dict,
    init_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    belief_save_path: str | None = None,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> dict:
    """执行完整的三阶段 subject-level 拟合流程。

    返回结构：
    {
      "explore": {"params": ..., "ll": ..., "global_scaler": ...},
      "stop":    {"params": ..., "ll": ...},
      "choice":  {"params": ..., "ll": ...},
    }
    其中 ll 为对数似然（越大越好）。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # 从完整的 init_params 中提取各阶段的初始参数
    explore_keys = get_explore_keys(spec)
    init_explore = {key: init_params[key] for key in explore_keys}
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    # ---- 第一阶段：Exploration ----
    explore_params, ll_explore = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=init_explore,
        model_spec=spec,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
    )

    # ---- 第二阶段准备：计算信念轨迹 ----
    belief_trajs, global_scaler = compute_belief_trajectories(
        explore_params, trials, geom, model_spec=spec,
    )
    # 可选的轨迹持久化
    if belief_save_path:
        save_belief_trajs(belief_trajs, belief_save_path)

    # ---- 第二阶段：Stopping ----
    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )

    # ---- 第三阶段：Choice ----
    choice_params, ll_choice = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice,
        model_spec=spec,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )

    return {
        "explore": {
            "params": explore_params,
            "ll": ll_explore,
            "global_scaler": global_scaler,
        },
        "stop": {"params": stop_params, "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }


def fit_subject_from_saved(
    trials: list[dict],
    geom: dict,
    belief_load_path: str,
    init_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> dict:
    """从已保存的 exploration 轨迹出发，重新拟合 stopping 和 choice。

    适用于 exploration 参数已固定、只需重新拟合后续阶段的场景。
    belief_trajs 从文件加载，不再重新运行前向计算。
    返回结构不含 "explore" 键。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # 从文件中加载预先计算好的信念轨迹
    belief_trajs = load_belief_trajs(belief_load_path)
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
    )
    choice_params, ll_choice = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice,
        model_spec=spec,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
    )

    return {
        "stop": {"params": stop_params, "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }
negll_exploration = negll_exploration_trial_wrapper
negll_stopping = negll_stopping_trial_wrapper
negll_choice = negll_choice_trial_wrapper

__all__ = [name for name in globals() if not name.startswith("__")]
