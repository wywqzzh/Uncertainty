# -*- coding: utf-8 -*-
"""Descriptive model generative logic.

Given parameters and observations, this module computes fixation, stopping and
choice probabilities, replays trials, and produces belief trajectories.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import multivariate_normal
from scipy.stats import qmc

from uncertainty.task import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT, as_fixation_list, validate_fixation_node
from uncertainty.model.primitives import (
    EXP_CLIP,
    additive_power_obs_noise_sq,
    as_float64_vector,
    bayesian_update_from_noise_sq,
    compute_path_stats,
    forget_unfixated_beliefs,
    observation_rng_for_trial,
    sampled_mean_observation_from_noise_sq,
)
from .params import (
    DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES,
    DEFAULT_LOOKAHEAD_CONFIDENCE_SEED,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    LOG_EPS,
    ZSCORE_EPS,
    bias_flags_from_spec,
    get_update_params,
    normalize_model_spec,
)


def _observation_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    update_params: tuple[float, float, float],
    sigma_max_cap: float = DESCRIPTIVE_SIGMA_MAX_CAP,
) -> np.ndarray:
    log_sigma_min, sigma_max_frac, gamma = update_params
    return additive_power_obs_noise_sq(
        fixation_node,
        dist_matrix,
        log_sigma_min,
        sigma_max_frac,
        gamma,
        sigma_max_cap,
    )


def softmax(x: np.ndarray) -> np.ndarray:
    """一维 logits 的数值稳定 softmax。

    计算: P_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))

    稳定性措施:
        - 先减去 max(x) 防止 exp 溢出
        - exp 输入裁剪到 EXP_CLIP (700)
        - 分母为 0 或非有限时抛出 FloatingPointError

    异常:
        ValueError — 输入不是 1D 或包含非有限值
        FloatingPointError — 分母不合法
    """
    array = np.asarray(x, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"softmax expects a 1D array, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("softmax input must be finite.")

    shifted = array - np.max(array)          # 减去 max，防止 exp 上溢
    exp_x = np.exp(np.clip(shifted, a_min=None, a_max=EXP_CLIP))  # 裁剪到 ≤ 700
    denom = exp_x.sum()
    if denom <= 0.0 or not np.isfinite(denom):
        raise FloatingPointError("softmax encountered an invalid normalization term.")
    return exp_x / denom


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """适用于标量和数组输入的数值稳定 sigmoid。

    计算: σ(x) = 1 / (1 + exp(-x))

    稳定性措施:
        - x ≥ 0 时使用 1/(1+exp(-x))，避免 exp(+大数)
        - x < 0 时使用 exp(x)/(1+exp(x))，避免 exp(+大数)

    返回:
        x 为标量时返回 float；x 为数组时返回同样 shape 的 ndarray
    """
    array = np.asarray(x, dtype=np.float64)
    positive = array >= 0.0
    out = np.empty_like(array)
    out[positive] = 1.0 / (1.0 + np.exp(-array[positive]))    # x>=0: 安全分支
    exp_x = np.exp(array[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)                     # x<0: 安全分支
    if np.isscalar(x):
        return float(out.item())
    return out


def safe_log(x: float | np.ndarray) -> float | np.ndarray:
    """在取对数前先将输入裁剪到 LOG_EPS=1e-300，防止 log(0) 产生 -inf。

    参数:
        x: 标量或数组

    返回:
        log(clip(x, 1e-300, ∞))
    """
    array = np.asarray(x, dtype=np.float64)
    clipped = np.clip(array, LOG_EPS, None)   # 下界 1e-300
    logged = np.log(clipped)
    if np.isscalar(x):
        return float(logged.item())
    return logged


def zscore_vector(values: np.ndarray) -> np.ndarray:
    """对一维向量做稳定 z-score 标准化。

    计算: z = (x - mean(x)) / std(x)

    稳定性措施:
        - 若 std(x) ≤ ZSCORE_EPS (1e-12)，即所有值近乎相等，返回全零向量
        - 使用总体标准差（ddof=0）

    异常:
        ValueError — 输入不是 1D
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"zscore_vector expects 1D input, got {array.shape}.")
    mean = float(np.mean(array))
    std = float(np.std(array))
    if std <= ZSCORE_EPS:          # 零方差保护：若所有值相同则返回全 0
        return np.zeros_like(array)
    return (array - mean) / std


def center_choice_feature(values: np.ndarray) -> np.ndarray:
    """Center one 14-candidate feature without changing softmax contrasts."""
    array = as_float64_vector(values, NODE_COUNT, "choice_feature")
    return (array - float(np.mean(array))).astype(np.float64)


def build_exploration_continuous_regressors(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    dist_matrix: np.ndarray,
) -> np.ndarray:
    """构造 exploration 阶段的原始连续特征矩阵。

    对下一眼 fixation，决策集合是 14 个任务节点。每个候选节点 i 有三列
    raw 特征：

    1. ``mu_i``：当前 belief 下该节点的 value；
    2. ``sigma_i``：当前 belief 下该节点的不确定性；
    3. ``distance(current_fixation, i)``：从当前位置跳到该节点的欧式距离。

    返回 shape 固定为 ``(14, 3)``，列顺序固定为 ``[mu, sigma, distance]``。
    后续归一化和打分都依赖这个列顺序，因此不能随意调整。
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    current_fixation = validate_fixation_node(current_fixation)
    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")

    # dist_matrix 的列 1..14 对应任务节点；列 0 是中心点 O，不作为候选 fixation。
    distances = np.asarray(dist_array[current_fixation, 1:15], dtype=np.float64)
    return np.column_stack([mu_array, sigma_array, distances]).astype(np.float64)


def build_choice_continuous_regressors(
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
) -> np.ndarray:
    """构造 choice 阶段的原始连续特征矩阵。

    最终选择的决策集合是 8 条合法路径。每条路径 p 有两列 raw 特征：

    1. ``mu_path[p]``：路径总 value；
    2. ``sigma_path[p]``：路径总 uncertainty。

    返回 shape 为 ``(8, 2)``，列顺序固定为 ``[path_mu, path_sigma]``。
    """
    mu_path_array = as_float64_vector(mu_path, PATH_COUNT, "mu_path")
    sigma_path_array = as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")
    return np.column_stack([mu_path_array, sigma_path_array]).astype(np.float64)


def _class_bias_vector(
    position_class_index: np.ndarray,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
) -> np.ndarray:
    """构造空间位置类别偏置向量。

    ``position_class_index`` 对 14 个节点给出类别编号。当前模型显式拟合
    class1/2/3 三个系数，剩余类别作为隐式 baseline，因此这里不会生成第四个
    参数。类别编号来自 ``geometry.py``，本函数只按既有编号映射成偏置项。
    """
    class_index = np.asarray(position_class_index, dtype=np.int64)
    if class_index.shape != (NODE_COUNT,):
        raise ValueError(
            f"position_class_index must have shape ({NODE_COUNT},), got {class_index.shape}."
        )
    raw_bias = (
        beta_class1 * (class_index == 0).astype(np.float64)
        + beta_class2 * (class_index == 1).astype(np.float64)
        + beta_class3 * (class_index == 2).astype(np.float64)
    )
    return center_choice_feature(raw_bias)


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
    *,
    beta_tree: float = 0.0,
    signed_tree_distance: np.ndarray | None = None,
) -> np.ndarray:
    """根据 ``model_spec`` 中启用的离散项构造 exploration bias。

    连续特征只覆盖 value、uncertainty 和距离。除此之外，当前描述性模型还
    支持四类离散偏好：

    - ``side``：左侧节点固定加 ``beta_side``；
    - ``switch``：候选节点与当前位置左右侧不同时加 ``beta_switch``；
    - ``class``：不同空间位置类别加 ``beta_class1/2/3``。
    - ``tree``：候选节点相对当前位置的 signed tree distance。

    ``enabled_biases`` 会决定哪些项实际进入模型。未启用的项即使参数字典中
    存在，也不会影响返回 bias，这一点对网格比较不同模型族很重要。
    """
    spec = normalize_model_spec(model_spec)
    use_side, use_switch, use_class, use_tree = bias_flags_from_spec(spec)
    current_fixation = validate_fixation_node(current_fixation)
    side_mask = as_float64_vector(side_left_mask, NODE_COUNT, "side_left_mask")
    bias = np.zeros(NODE_COUNT, dtype=np.float64)

    # Centered coding preserves the original pairwise logit differences.
    if use_side:
        bias += beta_side * (side_mask - 0.5)

    # switch: 中心点 O 没有左右侧，因此第一眼不产生 switch 偏置。
    if use_switch:
        if current_fixation == 0:
            switch_bias = np.zeros(NODE_COUNT, dtype=np.float64)
        else:
            current_left = side_mask[current_fixation - 1]
            switch_bias = (side_mask != current_left).astype(np.float64) - 0.5
        bias += beta_switch * switch_bias

    # class: 三个显式类别系数 + 一个隐式 baseline 类别。
    if use_class:
        bias += _class_bias_vector(
            position_class_index,
            beta_class1,
            beta_class2,
            beta_class3,
        )
    if use_tree:
        if signed_tree_distance is None:
            raise ValueError("signed_tree_distance is required when tree bias is enabled.")
        tree_matrix = np.asarray(signed_tree_distance, dtype=np.float64)
        if tree_matrix.shape != (NODE_COUNT + 1, NODE_COUNT):
            raise ValueError(
                "signed_tree_distance must have shape "
                f"({NODE_COUNT + 1}, {NODE_COUNT}), got {tree_matrix.shape}."
            )
        bias += float(beta_tree) * center_choice_feature(tree_matrix[current_fixation])
    return bias


def normalize_exploration_continuous(
    continuous: np.ndarray,
    normalization: str,
) -> np.ndarray:
    """归一化 exploration 连续特征。

    支持两种模式：

    - ``raw``：不归一化，直接使用原始 ``[mu, sigma, distance]``；
    - ``stepwise_zscore``：每个时间步内，在 14 个候选节点之间逐列 z-score。

    这里不改变列顺序，不改变输入矩阵的语义；只改变尺度。
    """
    mode = str(normalization).lower()
    array = np.asarray(continuous, dtype=np.float64)
    if array.shape != (NODE_COUNT, 3):
        raise ValueError(f"continuous must have shape ({NODE_COUNT}, 3), got {array.shape}.")
    if mode == "raw":
        return array
    if mode == "stepwise_zscore":
        out = np.empty_like(array)
        # 每一列都在当前 14 个候选节点构成的决策集合内标准化。
        for col_idx in range(array.shape[1]):
            out[:, col_idx] = zscore_vector(array[:, col_idx])
        return out
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def normalize_choice_continuous(
    continuous: np.ndarray,
    normalization: str,
) -> np.ndarray:
    """归一化 choice 连续特征。

    choice 的决策集合是 8 条合法路径，因此 ``stepwise_zscore`` 是在当前
    trial 的 8 条路径内逐列标准化。返回 shape 始终为 ``(8, 2)``。
    """
    mode = str(normalization).lower()
    array = np.asarray(continuous, dtype=np.float64)
    if array.shape != (PATH_COUNT, 2):
        raise ValueError(f"continuous must have shape ({PATH_COUNT}, 2), got {array.shape}.")
    if mode == "raw":
        return array
    if mode == "stepwise_zscore":
        out = np.empty_like(array)
        # choice 阶段只有 path_mu 与 path_sigma 两列，分别在 8 条路径内 z-score。
        for col_idx in range(array.shape[1]):
            out[:, col_idx] = zscore_vector(array[:, col_idx])
        return out
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def fixation_scores_from_regressors(
    continuous: np.ndarray,
    bias: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
    *,
    use_distance: bool = True,
) -> np.ndarray:
    """由归一化后的特征和离散 bias 计算 exploration logits。

    线性打分公式为：

        S_i = beta_v * feature_mu_i
            + beta_u * feature_sigma_i
            - beta_d * feature_distance_i
            + bias_i

    距离项前使用负号，因此 ``beta_d >= 0`` 时更远的候选节点得分更低。
    本函数只返回 logits，不做 softmax，便于测试和 NLL 内核复用。
    """
    cont = np.asarray(continuous, dtype=np.float64)
    bias_array = as_float64_vector(bias, NODE_COUNT, "bias")
    if cont.shape != (NODE_COUNT, 3):
        raise ValueError(f"continuous must have shape ({NODE_COUNT}, 3), got {cont.shape}.")
    distance = (
        center_choice_feature(cont[:, 2])
        if use_distance
        else np.zeros(NODE_COUNT, dtype=np.float64)
    )
    return (
        beta_v * cont[:, 0]
        + beta_u * cont[:, 1]
        - beta_d * distance
        + bias_array
    ).astype(np.float64)


def fixation_prob_from_features(
    continuous: np.ndarray,
    bias: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
    *,
    use_distance: bool = True,
) -> np.ndarray:
    """由已构造好的特征直接计算下一眼 fixation 概率。

    这是一个低层 helper：调用方需要先完成 raw 特征构造、归一化和 bias 构造。
    返回 ``softmax(logits)``，shape 为 ``(14,)``，和为 1。
    """
    return softmax(
        fixation_scores_from_regressors(
            continuous,
            bias,
            beta_v,
            beta_u,
            beta_d,
            use_distance=use_distance,
        )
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
    *,
    beta_tree: float = 0.0,
    signed_tree_distance: np.ndarray | None = None,
) -> np.ndarray:
    """从当前节点层 belief 直接计算 exploration logits。

    这是高层便利入口，内部顺序固定为：

    1. ``build_exploration_continuous_regressors`` 构造 raw 连续特征；
    2. ``normalize_exploration_continuous`` 按 ``model_spec`` 归一化；
    3. ``build_exploration_bias_vector`` 构造离散偏置；
    4. ``fixation_scores_from_regressors`` 计算 logits。

    该函数不做 softmax，因此可用于需要 logits 的诊断和测试。
    """
    spec = normalize_model_spec(model_spec)
    cont_raw = build_exploration_continuous_regressors(
        mu, sigma, current_fixation, dist_matrix,
    )
    cont_norm = normalize_exploration_continuous(cont_raw, spec["normalization"])
    bias = build_exploration_bias_vector(
        current_fixation, side_left_mask, position_class_index,
        beta_side, beta_switch, beta_class1, beta_class2, beta_class3, spec,
        beta_tree=beta_tree,
        signed_tree_distance=signed_tree_distance,
    )
    return fixation_scores_from_regressors(
        cont_norm,
        bias,
        beta_v,
        beta_u,
        beta_d,
        use_distance=spec.get("use_distance", True),
    )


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
    *,
    beta_tree: float = 0.0,
    signed_tree_distance: np.ndarray | None = None,
) -> np.ndarray:
    """从当前节点层 belief 直接计算下一眼 fixation 概率。

    与 ``fixation_scores`` 使用完全相同的特征构造路径，只是在最后额外执行
    softmax。返回 ``ndarray(14,)``，每个元素对应节点 1..14 的概率。
    """
    return softmax(
        fixation_scores(
            mu, sigma, current_fixation, dist_matrix,
            side_left_mask, position_class_index,
            beta_v, beta_u, beta_d,
            beta_side, beta_switch,
            beta_class1, beta_class2, beta_class3,
            model_spec=model_spec,
            beta_tree=beta_tree,
            signed_tree_distance=signed_tree_distance,
        )
    )


def _expected_max_constant_normal(constant: float, mean: float, std: float) -> float:
    """Return ``E[max(constant, X)]`` for ``X ~ Normal(mean, std**2)``."""
    constant_value = float(constant)
    mean_value = float(mean)
    std_value = float(std)
    if not np.isfinite(constant_value) or not np.isfinite(mean_value):
        raise ValueError("constant and mean must be finite.")
    if not np.isfinite(std_value) or std_value < 0.0:
        raise ValueError(f"std must be finite and non-negative, got {std}.")
    if std_value <= ZSCORE_EPS:
        return max(constant_value, mean_value)
    z_value = (mean_value - constant_value) / std_value
    cdf = 0.5 * (1.0 + math.erf(z_value / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z_value * z_value) / math.sqrt(2.0 * math.pi)
    return constant_value + (mean_value - constant_value) * cdf + std_value * pdf


@lru_cache(maxsize=16)
def focal_confidence_integration_rule(
    n_samples: int,
    seed: int,
    quadrature_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return deterministic node samples and Gauss-Hermite integration weights."""
    sample_count = int(n_samples)
    seed_value = int(seed)
    order = int(quadrature_order)
    if sample_count < 16 or sample_count & (sample_count - 1):
        raise ValueError("n_samples must be a power of two and at least 16.")
    if seed_value < 0:
        raise ValueError("seed must be non-negative.")
    if order < 3 or order > 15 or order % 2 == 0:
        raise ValueError("quadrature_order must be an odd integer within [3, 15].")

    sobol = qmc.Sobol(d=NODE_COUNT, scramble=True, seed=seed_value)
    unit_samples = sobol.random_base2(int(math.log2(sample_count)))
    standard_normal = ndtri(
        np.clip(unit_samples, np.finfo(np.float64).eps, 1.0 - np.finfo(np.float64).eps)
    ).astype(np.float64)
    gh_nodes, gh_weights = np.polynomial.hermite.hermgauss(order)
    gh_weights = gh_weights / math.sqrt(math.pi)
    standard_normal.setflags(write=False)
    gh_nodes = np.asarray(gh_nodes, dtype=np.float64)
    gh_weights = np.asarray(gh_weights, dtype=np.float64)
    gh_nodes.setflags(write=False)
    gh_weights.setflags(write=False)
    return standard_normal, gh_nodes, gh_weights


def path_optimal_probabilities(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    standard_normal: np.ndarray,
) -> np.ndarray:
    """Estimate path-optimal probabilities from common node-level samples."""
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    paths = np.asarray(path_indices, dtype=np.int64)
    if paths.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {paths.shape}.")
    z_nodes = np.asarray(standard_normal, dtype=np.float64)
    if z_nodes.ndim != 2 or z_nodes.shape[1] != NODE_COUNT or z_nodes.shape[0] < 1:
        raise ValueError(
            f"standard_normal must have shape (K, {NODE_COUNT}), got {z_nodes.shape}."
        )
    node_samples = mu_array[None, :] + sigma_array[None, :] * z_nodes
    path_samples = node_samples[:, paths].sum(axis=2)
    winners = np.argmax(path_samples, axis=1)
    return (
        np.bincount(winners, minlength=PATH_COUNT).astype(np.float64)
        / float(z_nodes.shape[0])
    )


def path_selection_confidence(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    standard_normal: np.ndarray,
) -> float:
    """Estimate the posterior probability of correctly selecting the best path."""
    return float(
        np.max(path_optimal_probabilities(mu, sigma, path_indices, standard_normal))
    )


def path_optimal_probabilities_mvn(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
) -> np.ndarray:
    """Compute exact path-optimal probabilities by MVN difference CDFs."""
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    paths = np.asarray(path_indices, dtype=np.int64)
    if paths.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {paths.shape}.")

    incidence = np.zeros((PATH_COUNT, NODE_COUNT), dtype=np.float64)
    for path_idx, path in enumerate(paths):
        incidence[path_idx, path] = 1.0
    path_mean = incidence @ mu_array
    path_cov = (incidence * np.square(sigma_array, dtype=np.float64)) @ incidence.T
    probabilities = np.empty(PATH_COUNT, dtype=np.float64)
    for path_idx in range(PATH_COUNT):
        others = [idx for idx in range(PATH_COUNT) if idx != path_idx]
        contrast = np.zeros((PATH_COUNT - 1, PATH_COUNT), dtype=np.float64)
        for row, other_idx in enumerate(others):
            contrast[row, path_idx] = 1.0
            contrast[row, other_idx] = -1.0
        diff_mean = contrast @ path_mean
        diff_cov = contrast @ path_cov @ contrast.T
        diff_cov = 0.5 * (diff_cov + diff_cov.T)
        try:
            prob = multivariate_normal(
                mean=-diff_mean,
                cov=diff_cov,
                allow_singular=True,
            ).cdf(np.zeros(PATH_COUNT - 1, dtype=np.float64))
        except np.linalg.LinAlgError:
            jitter = 1e-12 * max(1.0, float(np.max(np.diag(diff_cov))))
            prob = multivariate_normal(
                mean=-diff_mean,
                cov=diff_cov + np.eye(PATH_COUNT - 1) * jitter,
                allow_singular=True,
            ).cdf(np.zeros(PATH_COUNT - 1, dtype=np.float64))
        probabilities[path_idx] = float(prob)
    probabilities = np.clip(probabilities, 0.0, 1.0)
    total = float(np.sum(probabilities))
    if np.isfinite(total) and total > 0.0:
        probabilities /= total
    if not np.all(np.isfinite(probabilities)):
        raise FloatingPointError("MVN path probabilities are non-finite.")
    return probabilities


def path_selection_confidence_mvn(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
) -> float:
    """Return max_p P(path p is optimal) using MVN difference CDFs."""
    return float(np.max(path_optimal_probabilities_mvn(mu, sigma, path_indices)))


def path_pairwise_dominance_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
) -> np.ndarray:
    """Return each path's mean pairwise dominance probability."""
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    paths = np.asarray(path_indices, dtype=np.int64)
    if paths.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {paths.shape}.")

    incidence = np.zeros((PATH_COUNT, NODE_COUNT), dtype=np.float64)
    for path_idx, path in enumerate(paths):
        incidence[path_idx, path] = 1.0
    path_mean = incidence @ mu_array
    path_cov = (incidence * np.square(sigma_array, dtype=np.float64)) @ incidence.T
    diff_mean = path_mean[:, None] - path_mean[None, :]
    diag = np.diag(path_cov)
    diff_var = diag[:, None] + diag[None, :] - 2.0 * path_cov
    scores = np.zeros(PATH_COUNT, dtype=np.float64)
    for path_idx in range(PATH_COUNT):
        total = 0.0
        for other_idx in range(PATH_COUNT):
            if other_idx == path_idx:
                continue
            var = max(float(diff_var[path_idx, other_idx]), 0.0)
            mean = float(diff_mean[path_idx, other_idx])
            if var <= 1e-14:
                probability = 1.0 if mean > 0.0 else (0.0 if mean < 0.0 else 0.5)
            else:
                probability = float(ndtr(mean / math.sqrt(var)))
            total += probability
        scores[path_idx] = total / float(PATH_COUNT - 1)
    if not np.all(np.isfinite(scores)):
        raise FloatingPointError("Pairwise path confidence scores are non-finite.")
    return scores


def path_selection_confidence_pairwise(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
) -> float:
    """Return max path mean pairwise dominance probability."""
    return float(np.max(path_pairwise_dominance_scores(mu, sigma, path_indices)))


def path_optimal_probabilities_qmc_diff(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    standard_normal: np.ndarray,
) -> np.ndarray:
    """Estimate P(path p is optimal) using one 7-D difference QMC draw set."""
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    paths = np.asarray(path_indices, dtype=np.int64)
    if paths.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {paths.shape}.")
    samples = np.asarray(standard_normal, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] < PATH_COUNT - 1:
        raise ValueError(
            "standard_normal must have shape (K, d) with d >= PATH_COUNT - 1."
        )
    if samples.shape[0] < 1:
        raise ValueError("standard_normal must contain at least one sample.")

    incidence = np.zeros((PATH_COUNT, NODE_COUNT), dtype=np.float64)
    for path_idx, path in enumerate(paths):
        incidence[path_idx, path] = 1.0
    path_mean = incidence @ mu_array
    path_cov = (incidence * np.square(sigma_array, dtype=np.float64)) @ incidence.T
    diff_mean = path_mean[: PATH_COUNT - 1] - path_mean[PATH_COUNT - 1]
    diff_cov = (
        path_cov[: PATH_COUNT - 1, : PATH_COUNT - 1]
        - path_cov[: PATH_COUNT - 1, PATH_COUNT - 1][:, None]
        - path_cov[PATH_COUNT - 1, : PATH_COUNT - 1][None, :]
        + path_cov[PATH_COUNT - 1, PATH_COUNT - 1]
    )
    diff_cov = 0.5 * (diff_cov + diff_cov.T)
    scale = max(1.0, float(np.max(np.diag(diff_cov))))
    try:
        chol = np.linalg.cholesky(diff_cov + np.eye(PATH_COUNT - 1) * (1e-12 * scale))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(diff_cov)
        chol = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)))
    diff_samples = diff_mean[None, :] + samples[:, : PATH_COUNT - 1] @ chol.T
    values = np.concatenate(
        [diff_samples, np.zeros((diff_samples.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    winners = np.argmax(values, axis=1)
    probabilities = (
        np.bincount(winners, minlength=PATH_COUNT).astype(np.float64)
        / float(winners.size)
    )
    if not np.all(np.isfinite(probabilities)):
        raise FloatingPointError("QMC difference path probabilities are non-finite.")
    return probabilities


def path_selection_confidence_qmc_diff(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    standard_normal: np.ndarray,
) -> float:
    """Return max path optimal probability estimated by 7-D QMC differences."""
    probabilities = path_optimal_probabilities_qmc_diff(
        mu,
        sigma,
        path_indices,
        standard_normal,
    )
    return float(np.max(probabilities))


def focal_lookahead_confidence_q_values(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    explore_params: dict,
    model_spec: dict | None = None,
) -> np.ndarray:
    """Compute expected post-observation path-selection confidence for each action."""
    spec = normalize_model_spec(model_spec)
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if dist_matrix.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_matrix.shape}."
        )
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {path_indices.shape}.")

    confidence_method = str(spec.get("lookahead_confidence_method", "sobol"))
    if confidence_method in {"sobol", "qmc_diff"}:
        standard_normal, gh_nodes, gh_weights = focal_confidence_integration_rule(
            int(spec["lookahead_confidence_samples"]),
            int(spec["lookahead_confidence_seed"]),
            int(spec["lookahead_quadrature_order"]),
        )
    elif confidence_method in {"mvn_cdf", "pairwise_closed"}:
        _, gh_nodes, gh_weights = focal_confidence_integration_rule(
            DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES,
            DEFAULT_LOOKAHEAD_CONFIDENCE_SEED,
            int(spec["lookahead_quadrature_order"]),
        )
        standard_normal = np.empty((0, NODE_COUNT), dtype=np.float64)
    else:
        raise ValueError(f"Unknown lookahead_confidence_method {confidence_method!r}.")
    update_params = get_update_params(explore_params, "explore", spec)
    observation_samples = (
        int(spec.get("observation_samples", 1))
        if spec.get("observation_mode", "expected") == "sampled_mean"
        else 1
    )
    use_forgetting = bool(spec.get("forgetting", False))
    q_values = np.empty(NODE_COUNT, dtype=np.float64)
    if confidence_method == "mvn_cdf":
        baseline_confidence = path_selection_confidence_mvn(
            mu_array,
            sigma_array,
            path_indices,
        )
    elif confidence_method == "pairwise_closed":
        baseline_confidence = path_selection_confidence_pairwise(
            mu_array,
            sigma_array,
            path_indices,
        )
    elif confidence_method == "qmc_diff":
        baseline_confidence = path_selection_confidence_qmc_diff(
            mu_array,
            sigma_array,
            path_indices,
            standard_normal,
        )
    else:
        baseline_confidence = path_selection_confidence(
            mu_array,
            sigma_array,
            path_indices,
            standard_normal,
        )

    for fixation_idx in range(NODE_COUNT):
        fixation_node = fixation_idx + 1
        temporary_mu = mu_array.copy()
        temporary_sigma = sigma_array.copy()
        if use_forgetting:
            temporary_mu, temporary_sigma = forget_unfixated_beliefs(
                mu_array,
                sigma_array,
                fixation_node,
                float(explore_params["mu_prior"]),
                float(explore_params["sigma_prior"]),
                float(explore_params["retention"]),
            )

        noise_sq = _observation_noise_sq(
            fixation_node,
            dist_matrix,
            update_params,
            float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
        )
        effective_noise_sq = max(float(noise_sq[fixation_idx]) / observation_samples, 1e-16)
        prior_sq = max(float(sigma_array[fixation_idx]) ** 2, 1e-16)
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / effective_noise_sq)
        posterior_mean_std = math.sqrt(max(prior_sq - posterior_sq, 0.0))
        temporary_sigma[fixation_idx] = math.sqrt(max(posterior_sq, 1e-16))

        q_value = 0.0
        for node, weight in zip(gh_nodes, gh_weights, strict=True):
            temporary_mu[fixation_idx] = (
                mu_array[fixation_idx]
                + math.sqrt(2.0) * posterior_mean_std * float(node)
            )
            if confidence_method == "mvn_cdf":
                confidence = path_selection_confidence_mvn(
                    temporary_mu,
                    temporary_sigma,
                    path_indices,
                )
            elif confidence_method == "pairwise_closed":
                confidence = path_selection_confidence_pairwise(
                    temporary_mu,
                    temporary_sigma,
                    path_indices,
                )
            elif confidence_method == "qmc_diff":
                confidence = path_selection_confidence_qmc_diff(
                    temporary_mu,
                    temporary_sigma,
                    path_indices,
                    standard_normal,
                )
            else:
                confidence = path_selection_confidence(
                    temporary_mu,
                    temporary_sigma,
                    path_indices,
                    standard_normal,
                )
            q_value += float(weight) * confidence
        if not use_forgetting or float(explore_params.get("retention", 1.0)) >= 1.0:
            q_value = max(q_value, baseline_confidence)
        q_values[fixation_idx] = q_value

    if not np.all(np.isfinite(q_values)):
        raise FloatingPointError("Focal confidence lookahead produced non-finite Q values.")
    return q_values


def focal_lookahead_q_values(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    explore_params: dict,
    model_spec: dict | None = None,
) -> np.ndarray:
    """Compute one-step focal-lookahead values for all fixation actions.

    Expected-reward values use the analytic normal maximum. Path-confidence
    values use deterministic Sobol node samples and Gauss-Hermite integration.
    The input belief is never mutated.
    """
    spec = normalize_model_spec(model_spec)
    if spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        return focal_lookahead_confidence_q_values(
            mu,
            sigma,
            geom,
            explore_params,
            spec,
        )
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    if dist_matrix.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_matrix.shape}."
        )
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {path_indices.shape}.")

    update_params = get_update_params(explore_params, "explore", spec)
    observation_samples = (
        int(spec.get("observation_samples", 1))
        if spec.get("observation_mode", "expected") == "sampled_mean"
        else 1
    )
    use_forgetting = bool(spec.get("forgetting", False))
    q_values = np.empty(NODE_COUNT, dtype=np.float64)

    for fixation_idx in range(NODE_COUNT):
        fixation_node = fixation_idx + 1
        temporary_mu = mu_array.copy()
        if use_forgetting:
            temporary_mu, _ = forget_unfixated_beliefs(
                mu_array,
                sigma_array,
                fixation_node,
                float(explore_params["mu_prior"]),
                float(explore_params["sigma_prior"]),
                float(explore_params["retention"]),
            )

        noise_sq = _observation_noise_sq(
            fixation_node,
            dist_matrix,
            update_params,
            float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
        )
        effective_noise_sq = max(float(noise_sq[fixation_idx]) / observation_samples, 1e-16)
        prior_sq = max(float(sigma_array[fixation_idx]) ** 2, 1e-16)
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / effective_noise_sq)
        posterior_mean_std = math.sqrt(max(prior_sq - posterior_sq, 0.0))

        temporary_path_mu = temporary_mu[path_indices].sum(axis=1)
        contains = np.any(path_indices == fixation_idx, axis=1)
        if not np.any(contains) or np.all(contains):
            raise ValueError(f"Node {fixation_node} must occur in some but not all legal paths.")
        containing_mean = float(np.max(temporary_path_mu[contains]))
        excluding_value = float(np.max(temporary_path_mu[~contains]))
        q_values[fixation_idx] = _expected_max_constant_normal(
            excluding_value,
            containing_mean,
            posterior_mean_std,
        )

    if not np.all(np.isfinite(q_values)):
        raise FloatingPointError("Focal lookahead produced non-finite Q values.")
    return q_values


def focal_lookahead_scores(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geom: dict,
    explore_params: dict,
    model_spec: dict | None = None,
) -> np.ndarray:
    """Compute focal-lookahead fixation logits without changing true belief."""
    spec = normalize_model_spec(model_spec)
    current = validate_fixation_node(current_fixation)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    current_path_mu, _ = compute_path_stats(mu, sigma, path_indices)
    if spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        standard_normal, _, _ = focal_confidence_integration_rule(
            int(spec.get("lookahead_confidence_samples", DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES)),
            int(spec.get("lookahead_confidence_seed", DEFAULT_LOOKAHEAD_CONFIDENCE_SEED)),
            int(spec["lookahead_quadrature_order"]),
        )
        confidence_method = spec.get("lookahead_confidence_method", "sobol")
        if confidence_method == "mvn_cdf":
            baseline = path_selection_confidence_mvn(mu, sigma, path_indices)
        elif confidence_method == "pairwise_closed":
            baseline = path_selection_confidence_pairwise(mu, sigma, path_indices)
        elif confidence_method == "qmc_diff":
            baseline = path_selection_confidence_qmc_diff(
                mu,
                sigma,
                path_indices,
                standard_normal,
            )
        else:
            baseline = path_selection_confidence(
                mu,
                sigma,
                path_indices,
                standard_normal,
            )
    else:
        baseline = float(np.max(current_path_mu))
    advantages = focal_lookahead_q_values(
        mu, sigma, geom, explore_params, spec
    ) - baseline
    distances = np.asarray(geom["dist_matrix"], dtype=np.float64)[current, 1:15]
    if spec["normalization"] == "stepwise_zscore":
        advantages = zscore_vector(advantages)
        distances = zscore_vector(distances)
    elif spec["normalization"] != "raw":
        raise ValueError(f"Unknown normalization mode {spec['normalization']!r}.")
    distances = center_choice_feature(distances)

    bias = build_exploration_bias_vector(
        current,
        np.asarray(geom["side_left_mask"], dtype=np.float64),
        np.asarray(geom["position_class_index"], dtype=np.int64),
        float(explore_params.get("beta_side", 0.0)),
        float(explore_params.get("beta_switch", 0.0)),
        float(explore_params.get("beta_class1", 0.0)),
        float(explore_params.get("beta_class2", 0.0)),
        float(explore_params.get("beta_class3", 0.0)),
        spec,
        beta_tree=float(explore_params.get("beta_tree", 0.0)),
        signed_tree_distance=np.asarray(geom["signed_tree_distance"], dtype=np.float64),
    )
    return (
        float(explore_params["beta_q"]) * advantages
        - float(explore_params.get("beta_d", 0.0)) * distances
        + bias
    ).astype(np.float64)


def exploration_fixation_prob(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geom: dict,
    explore_params: dict,
    model_spec: dict | None = None,
) -> np.ndarray:
    """Dispatch fixation probabilities to the configured exploration policy."""
    spec = normalize_model_spec(model_spec)
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        return softmax(
            focal_lookahead_scores(
                mu,
                sigma,
                current_fixation,
                geom,
                explore_params,
                spec,
            )
        )
    return fixation_prob(
        mu,
        sigma,
        current_fixation,
        np.asarray(geom["dist_matrix"], dtype=np.float64),
        np.asarray(geom["side_left_mask"], dtype=np.float64),
        np.asarray(geom["position_class_index"], dtype=np.int64),
        float(explore_params["beta_v"]),
        float(explore_params["beta_u"]),
        float(explore_params.get("beta_d", 0.0)),
        float(explore_params.get("beta_side", 0.0)),
        float(explore_params.get("beta_switch", 0.0)),
        float(explore_params.get("beta_class1", 0.0)),
        float(explore_params.get("beta_class2", 0.0)),
        float(explore_params.get("beta_class3", 0.0)),
        model_spec=spec,
        beta_tree=float(explore_params.get("beta_tree", 0.0)),
        signed_tree_distance=np.asarray(geom["signed_tree_distance"], dtype=np.float64),
    )


def decision_certainty(mu_path: np.ndarray, sigma_path: np.ndarray) -> float:
    """计算 stopping 阶段使用的决策确定度统计量 ``D_t``。

    先找当前 belief 下路径 value 最高的路径和次高路径，然后计算：

        D_t = (mu_best - mu_second) / sqrt(sigma_best^2 + sigma_second^2 + 1e-8)

    当最优路径相对次优路径的均值优势越大、两者不确定性越小，``D_t`` 越大；
    后续 ``stop_probability`` 会把它映射为停止探索的概率。
    """
    mu_path_array = as_float64_vector(mu_path, PATH_COUNT, "mu_path")
    sigma_path_array = as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")
    if np.any(sigma_path_array <= 0.0):
        raise ValueError("sigma_path must contain strictly positive values.")

    # 只比较均值最高的两条路径；其它路径不直接进入当前 D_t 定义。
    sorted_idx = np.argsort(mu_path_array)[::-1]
    lead_idx = int(sorted_idx[0])
    runner_up_idx = int(sorted_idx[1])
    delta = mu_path_array[lead_idx] - mu_path_array[runner_up_idx]
    denom = np.sqrt(
        sigma_path_array[lead_idx] ** 2
        + sigma_path_array[runner_up_idx] ** 2
        + 1e-8
    )
    return float(delta / denom)


def stop_probability(D_t: float, theta_stop: float, beta_s: float) -> float:
    """把决策确定度 ``D_t`` 映射为停止探索概率。

    ``theta_stop`` 是停止阈值，``beta_s`` 是 sigmoid 斜率。当前主 CLI 默认
    没有重新接入 stopping 拟合，但该函数仍保留给分阶段拟合、仿真和测试使用。
    """
    if beta_s <= 0.0:
        raise ValueError(f"beta_s must be positive, got {beta_s}.")
    return float(sigmoid(beta_s * (float(D_t) - float(theta_stop))))


def choice_logits_from_regressors(
    continuous: np.ndarray,
    beta_choice_v: float,
    beta_choice_u: float,
) -> np.ndarray:
    """由归一化路径特征计算最终 choice logits。

    线性打分公式为：

        S_p = beta_choice_v * feature_path_mu_p
            + beta_choice_u * feature_path_sigma_p

    返回 logits 而不是概率，便于测试和批量 NLL 内核复用。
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
) -> np.ndarray:
    """计算最终 8 条合法路径的选择概率。

    输入是最终时刻的路径层 belief。内部流程与 exploration 类似：

    1. 构造 raw 路径特征 ``[mu_path, sigma_path]``；
    2. 按 ``model_spec["normalization"]`` 归一化；
    3. 线性打分并 softmax。

    ``beta_choice_v`` 被约束为非负，表示路径 value 越高不应降低选择倾向；
    ``beta_choice_u`` 允许正负，用来刻画偏好或回避不确定性的行为。
    """
    if beta_choice_v < 0.0:
        raise ValueError("beta_choice_v must be non-negative.")

    spec = normalize_model_spec(model_spec)
    cont_raw = build_choice_continuous_regressors(mu_path, sigma_path)
    cont_norm = normalize_choice_continuous(cont_raw, spec["normalization"])
    return softmax(choice_logits_from_regressors(cont_norm, beta_choice_v, beta_choice_u))




def _init_belief_expected(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    explore_params: dict,
    model_spec: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构造强制中央注视之后的节点层初始信念 (μ_i^{(0)}, σ_i^{(0)})。

    Args:
        node_rewards: ndarray(14,) — 14 个节点的真实奖励。
        dist_matrix: ndarray(15, 15) — 欧式距离矩阵。
        explore_params: dict — 包含 mu_prior, sigma_prior 及初始化噪声参数。
        model_spec: dict or None — 控制 update_mode 的模型族配置。

    Returns:
        (mu0, sigma0): 均为 ndarray(14,) float64，初始化后的 belief。

    Note:
        流程：先验(mu_prior, sigma_prior) → 以中央 O (fixation_node=0)
        做一次贝叶斯更新 → 返回更新后的后验作为 t=0 初始信念。
    """
    spec = normalize_model_spec(model_spec)
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")

    mu0 = np.full(NODE_COUNT, mu_prior, dtype=np.float64)
    sigma0 = np.full(NODE_COUNT, sigma_prior, dtype=np.float64)

    update_params = get_update_params(explore_params, "init", spec)
    noise_sq = _observation_noise_sq(
        0,
        dist_matrix,
        update_params,
        float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
    )
    return bayesian_update_from_noise_sq(
        mu0,
        sigma0,
        rewards,
        noise_sq,
    )




def _get_update_params(
    explore_params: dict,
    stage: str,
    model_spec: dict | None = None,
) -> tuple[float, float, float]:
    """根据 model_spec 和阶段名称返回 additive-power 观测噪声参数。

    阶段:
        "init"    — 初始化阶段（中央注视 O 的贝叶斯更新）
        "explore" — 探索阶段（自由注视的贝叶斯更新）

    参数化取决于 model_spec["update_mode"]:
        single      → 两阶段共用端点参数
        init_sigma  → sigma_min 分开，sigma_max fraction 共用
        separate    → 两阶段端点参数完全独立

    参数:
        explore_params: dict — 探索参数字典
        stage: str — "init" 或 "explore"
        model_spec: 模型族配置

    返回:
        (log_sigma_min: float, sigma_max_frac: float, gamma: float)
    """
    return get_update_params(explore_params, stage, model_spec)


def init_belief(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    explore_params: dict,
    model_spec: dict | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """兼容包装：委托 ``belief.init_belief`` 构造初始信念。

    流程:
        1. 设置统一先验: μ_i = μ_prior(=3.5), σ_i = σ_prior
        2. center_observation 模式以中央白点 O 做一次贝叶斯更新；
           prior_only 模式直接返回统一先验
        3. 返回自由探索开始前的 belief

    这是在探索开始前唯一一次的初始化更新。中央 O 仅在此处使用。

    参数:
        node_rewards: ndarray(14,) — 14 个节点的真实奖励
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        explore_params: dict — 包含 μ_prior, σ_prior 和初始化噪声参数
        model_spec: 控制 update_mode

    返回:
        mu0: ndarray(14,) float64 — 初始化后的 value 估计
        sigma0: ndarray(14,) float64 — 初始化后的 uncertainty
    """
    spec = normalize_model_spec(model_spec)
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")
    if spec["initialization_mode"] == "prior_only":
        return (
            np.full(NODE_COUNT, mu_prior, dtype=np.float64),
            np.full(NODE_COUNT, sigma_prior, dtype=np.float64),
        )
    if spec.get("observation_mode", "expected") == "expected":
        return _init_belief_expected(node_rewards, dist_matrix, explore_params, spec)
    if rng is None:
        raise ValueError("sampled_mean observation_mode requires an rng.")

    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu0 = np.full(NODE_COUNT, mu_prior, dtype=np.float64)
    sigma0 = np.full(NODE_COUNT, sigma_prior, dtype=np.float64)
    update_params = _get_update_params(explore_params, "init", spec)
    noise_sq = _observation_noise_sq(
        0,
        dist_matrix,
        update_params,
        float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
    )
    observation = sampled_mean_observation_from_noise_sq(
        rewards,
        noise_sq,
        n_samples=spec.get("observation_samples", 1),
        rng=rng,
    )
    return bayesian_update_from_noise_sq(
        mu0,
        sigma0,
        observation,
        noise_sq,
        observation_samples=int(spec.get("observation_samples", 1)),
    )


def _observation_for_update(
    rewards: np.ndarray,
    noise_sq: np.ndarray,
    model_spec: dict,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """返回本次贝叶斯更新使用的观测向量。

    ``expected`` 是历史默认路径，直接返回真实奖励 ``r``，表示对 noisy
    observation 取期望后的确定性 belief 回放。``sampled_mean`` 则在每次
    fixation 内抽取 M 次 noisy observation 的均值；M 由
    ``model_spec["observation_samples"]`` 控制。
    """
    if model_spec.get("observation_mode", "expected") == "expected":
        return rewards
    if rng is None:
        raise ValueError("sampled_mean observation_mode requires an rng.")
    return sampled_mean_observation_from_noise_sq(
        rewards,
        noise_sq,
        n_samples=model_spec.get("observation_samples", 1),
        rng=rng,
    )


def run_trial_forward_raw(
    explore_params: dict,
    node_rewards: np.ndarray,
    fixation_seq: list[int],
    geom: dict,
    model_spec: dict | None = None,
    trial_id: int | None = None,
) -> dict:
    """对单个 trial 执行 teacher-forcing 前向回放，缓存 raw 连续 regressor。

    这是 "raw 趟" —— 不涉及归一化和概率计算，只做贝叶斯更新并记录
    每步更新前（预测时刻）的 raw 连续特征。

    流程:
        1. init_belief() → 初始信念 (t=0)
        2. 对 fixation_seq 中的每一步:
           a. 在当前信念下提取 raw 特征 (3列) 并缓存
           b. 以当前真实注视节点做贝叶斯更新
           c. 更新路径层信念
        3. 返回完整的 (mu, sigma, mu_path, sigma_path) 轨迹 + raw 特征缓存

    参数:
        explore_params: dict — 探索参数
        node_rewards: ndarray(14,) — 真实奖励
        fixation_seq: list[int] — 真实注视序列
        geom: dict — 几何常量
        model_spec: 控制 update_mode

    返回:
        dict:
            "mu_traj":          ndarray(T+1, 14) — 每步（初始化+每次更新后）的 μ
            "sigma_traj":       ndarray(T+1, 14) — 每步的 σ
            "mu_path_traj":     ndarray(T+1, 8)  — 每步的路径 μ
            "sigma_path_traj":  ndarray(T+1, 8)  — 每步的路径 σ
            "raw_reg_traj":     ndarray(T, 14, 3) — 每步预测时的 raw 特征
            "current_fix_before": ndarray(T,) int64 — 每步预测时的当前位置
            "fixation_seq":     list[int] — 注视序列
            "model_spec":       dict — 规范化后的 model_spec

    注意:
        - 轨迹长度 = len(fixation_seq) + 1（第 0 行是初始化后、第一次探索前）
        - raw_reg_traj 记录的是更新前的特征（用于预测下一个注视）
        - current_fix_before[i] 是第 i 步预测时的当前位置
          （第 0 步 predict 时 position=0=O，第 i 步 predict 时 position=第 i-1 次 fixated node）
    """
    spec = normalize_model_spec(model_spec)
    rewards = as_float64_vector(node_rewards, 14, "node_rewards")
    fixation_nodes = as_fixation_list(fixation_seq)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    observation_rng = None
    if spec.get("observation_mode", "expected") == "sampled_mean":
        rng_trial_id = 0 if trial_id is None else int(trial_id)
        observation_rng = observation_rng_for_trial(spec.get("observation_seed", 0), rng_trial_id)

    total_steps = len(fixation_nodes)   # T = 注视序列长度

    # ── t=0: 初始化 ──────────────────────────────────────────────
    mu, sigma = init_belief(
        rewards,
        dist_matrix,
        explore_params,
        spec,
        rng=observation_rng,
    )
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    update_params_explore = _get_update_params(
        explore_params, "explore", spec,
    )

    # ── 预分配轨迹数组 ────────────────────────────────────────────
    # 轨迹长度 = T + 1（行 0 是初始化后，行 1..T 是每次更新后）
    mu_traj = np.empty((total_steps + 1, NODE_COUNT), dtype=np.float64)
    sigma_traj = np.empty((total_steps + 1, NODE_COUNT), dtype=np.float64)
    mu_path_traj = np.empty((total_steps + 1, PATH_COUNT), dtype=np.float64)
    sigma_path_traj = np.empty((total_steps + 1, PATH_COUNT), dtype=np.float64)
    # raw regressor 轨迹: 每步预测前一个 (14,3) 矩阵
    raw_reg_traj = np.empty((total_steps, NODE_COUNT, 3), dtype=np.float64)
    current_fix_before = np.empty(total_steps, dtype=np.int64)

    # 记录 t=0（初始化后）
    mu_traj[0] = mu
    sigma_traj[0] = sigma
    mu_path_traj[0] = mu_path
    sigma_path_traj[0] = sigma_path

    # ── 逐步 teacher-forcing 重放 ──────────────────────────────────
    current_fixation = 0   # 初始化为中央 O
    for step_idx, fixation_node in enumerate(fixation_nodes):
        # (a) 记录当前信念下的 raw 特征（预测时刻）
        current_fix_before[step_idx] = current_fixation
        raw_reg_traj[step_idx] = build_exploration_continuous_regressors(
            mu, sigma, current_fixation, dist_matrix,
        )
        # (b) 以真实注视节点做贝叶斯更新
        noise_sq = _observation_noise_sq(
            fixation_node,
            dist_matrix,
            update_params_explore,
            float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
        )
        observation = _observation_for_update(
            rewards,
            noise_sq,
            spec,
            observation_rng,
        )
        mu, sigma = bayesian_update_from_noise_sq(
            mu,
            sigma,
            observation,
            noise_sq,
            observation_samples=(
                int(spec.get("observation_samples", 1))
                if spec.get("observation_mode", "expected") == "sampled_mean"
                else 1
            ),
        )
        if spec.get("forgetting", False):
            mu, sigma = forget_unfixated_beliefs(
                mu,
                sigma,
                fixation_node,
                float(explore_params["mu_prior"]),
                float(explore_params["sigma_prior"]),
                float(explore_params["retention"]),
            )
        # (c) 更新路径层信念
        mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
        mu_traj[step_idx + 1] = mu
        sigma_traj[step_idx + 1] = sigma
        mu_path_traj[step_idx + 1] = mu_path
        sigma_path_traj[step_idx + 1] = sigma_path
        current_fixation = fixation_node

    return {
        "mu_traj": mu_traj,
        "sigma_traj": sigma_traj,
        "mu_path_traj": mu_path_traj,
        "sigma_path_traj": sigma_path_traj,
        "raw_reg_traj": raw_reg_traj,
        "current_fix_before": current_fix_before,
        "fixation_seq": list(fixation_nodes),
        "model_spec": spec,
    }


def finalize_trial_fix_prob_seq(
    raw_forward: dict,
    explore_params: dict,
    geom: dict,
    model_spec: dict | None = None,
) -> list[np.ndarray]:
    """基于 raw 连续 regressor 生成注视概率序列。

    对每个时间步:
        1. 取 raw regressor (14,3)
        2. 按 model_spec["normalization"] 做归一化
           - "stepwise_zscore" → 在当前步的 14 节点内 z-score
           - "raw"             → 不归一化
        3. 从 explore_params 取偏置 β
        4. 构建偏置向量
        5. 计算注视概率 (softmax)

    参数:
        raw_forward: dict — run_trial_forward_raw() 的输出
        explore_params: dict — 探索参数
        geom: dict — 几何常量
        model_spec: 控制归一化模式和偏置激活

    返回:
        list[ndarray] — 长度 T，每个元素 shape=(14,) 的注视概率分布
    """
    spec = normalize_model_spec(model_spec)
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        prediction_start = 1 if spec["first_fixation_mode"] == "condition" else 0
        return [
            exploration_fixation_prob(
                np.asarray(raw_forward["mu_traj"][step_idx], dtype=np.float64),
                np.asarray(raw_forward["sigma_traj"][step_idx], dtype=np.float64),
                int(raw_forward["current_fix_before"][step_idx]),
                geom,
                explore_params,
                spec,
            )
            for step_idx in range(prediction_start, len(raw_forward["fixation_seq"]))
        ]
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)
    beta_side = float(explore_params.get("beta_side", 0.0))
    beta_switch = float(explore_params.get("beta_switch", 0.0))
    beta_class1 = float(explore_params.get("beta_class1", 0.0))
    beta_class2 = float(explore_params.get("beta_class2", 0.0))
    beta_class3 = float(explore_params.get("beta_class3", 0.0))
    beta_v = float(explore_params["beta_v"])
    beta_u = float(explore_params["beta_u"])
    beta_d = float(explore_params.get("beta_d", 0.0))
    beta_tree = float(explore_params.get("beta_tree", 0.0))
    signed_tree_distance = np.asarray(geom["signed_tree_distance"], dtype=np.float64)

    prediction_start = 1 if spec["first_fixation_mode"] == "condition" else 0
    fix_prob_seq: list[np.ndarray] = []
    for step_idx in range(prediction_start, len(raw_forward["fixation_seq"])):
        cont_raw = np.asarray(raw_forward["raw_reg_traj"][step_idx], dtype=np.float64)
        # ── 归一化 ──
        cont_norm = normalize_exploration_continuous(cont_raw, spec["normalization"])
        # ── 偏置 ──
        bias = build_exploration_bias_vector(
            int(raw_forward["current_fix_before"][step_idx]),
            side_left_mask, position_class_index,
            beta_side, beta_switch,
            beta_class1, beta_class2, beta_class3,
            spec,
            beta_tree=beta_tree,
            signed_tree_distance=signed_tree_distance,
        )
        # ── softmax 概率 ──
        fix_prob_seq.append(
            fixation_prob_from_features(
                cont_norm,
                bias,
                beta_v,
                beta_u,
                beta_d,
                use_distance=spec.get("use_distance", True),
            )
        )
    return fix_prob_seq


def run_trials_forward(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> list[dict]:
    """批量前向回放：对所有 trial 生成信念轨迹。

    ``stepwise_zscore`` 在每个决策步独立归一化；``raw`` 直接使用原始特征。

    参数:
        explore_params: dict — 探索参数
        trials: list[dict] — trial 列表
        geom: dict — 几何常量
        model_spec: 控制归一化模式和参数化

    返回:
        belief_trajs: list[dict] — 每个元素包含:
            "mu_traj", "sigma_traj"           — 节点层信念轨迹
            "mu_path_traj", "sigma_path_traj" — 路径层信念轨迹
            "fix_prob_seq"                    — 注视概率序列
    """
    spec = normalize_model_spec(model_spec)

    # ── raw 前向 ──
    raw_outputs = [
        run_trial_forward_raw(
            explore_params=explore_params,
            node_rewards=trial["node_rewards"],
            fixation_seq=trial["fixation_seq"],
            geom=geom,
            model_spec=spec,
            trial_id=int(trial.get("trial_id", trial_idx)),
        )
        for trial_idx, trial in enumerate(trials)
    ]

    # ── 生成注视概率 ──
    belief_trajs: list[dict] = []
    for trial, raw_out in zip(trials, raw_outputs, strict=True):
        fix_prob_seq = finalize_trial_fix_prob_seq(
            raw_out, explore_params, geom,
            model_spec=spec,
        )
        belief_trajs.append(
            {
                "trial_id": int(trial["trial_id"]),
                "mu_traj": raw_out["mu_traj"],
                "sigma_traj": raw_out["sigma_traj"],
                "mu_path_traj": raw_out["mu_path_traj"],
                "sigma_path_traj": raw_out["sigma_path_traj"],
                "fix_prob_seq": fix_prob_seq,
                "prediction_state_offset": (
                    1 if spec["first_fixation_mode"] == "condition" else 0
                ),
            }
        )
    return belief_trajs


def save_belief_trajs(belief_trajs: list[dict], path: str) -> None:
    """将信念轨迹序列化保存为压缩 joblib 文件。

    只保存核心信念数组（mu_traj, sigma_traj, mu_path_traj, sigma_path_traj），
    不含 fix_prob_seq（fix_prob_seq 可在需要时由 finalize_trial_fix_prob_seq 重新生成）。

    参数:
        belief_trajs: list[dict] — run_trials_forward() 的输出
        path: str — 保存路径（自动创建所需父目录）
    """
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "belief_trajs": [
            {
                "trial_id": int(traj["trial_id"]),
                "mu_traj": np.asarray(traj["mu_traj"], dtype=np.float64),
                "sigma_traj": np.asarray(traj["sigma_traj"], dtype=np.float64),
                "mu_path_traj": np.asarray(traj["mu_path_traj"], dtype=np.float64),
                "sigma_path_traj": np.asarray(traj["sigma_path_traj"], dtype=np.float64),
            }
            for traj in belief_trajs
        ],
        "trial_ids": [int(traj["trial_id"]) for traj in belief_trajs],
        "n_trials": int(len(belief_trajs)),
    }
    joblib.dump(payload, save_path, compress=3)


def load_belief_trajs(path: str) -> list[dict]:
    """加载由 save_belief_trajs() 保存的信念轨迹。

    参数:
        path: str — .joblib 文件路径

    返回:
        list[dict] — 每个元素包含 mu_traj、sigma_traj、mu_path_traj、sigma_path_traj
    """
    payload = joblib.load(Path(path))
    if not isinstance(payload, dict):
        raise TypeError(f"belief traj file must contain a dict, got {type(payload).__name__}.")
    belief_trajs = payload.get("belief_trajs")
    if not isinstance(belief_trajs, list):
        raise ValueError("belief traj file is missing key 'belief_trajs'.")
    return [
        {
            "trial_id": int(traj["trial_id"]),
            "mu_traj": np.asarray(traj["mu_traj"], dtype=np.float64),
            "sigma_traj": np.asarray(traj["sigma_traj"], dtype=np.float64),
            "mu_path_traj": np.asarray(traj["mu_path_traj"], dtype=np.float64),
            "sigma_path_traj": np.asarray(traj["sigma_path_traj"], dtype=np.float64),
        }
        for traj in belief_trajs
    ]


def compute_D_seq(mu_path_traj: np.ndarray, sigma_path_traj: np.ndarray) -> np.ndarray:
    """为单个 trial 计算完整的 stopping 特征序列 D_0, D_1, ..., D_T。

    对信念轨迹的每个时间步，调用 decision_certainty() 计算 D_t。
    轨迹 shape=(T+1, 8)，每行是 8 条路径的 belief。

    参数:
        mu_path_traj: ndarray(T+1, 8) — 路径 value 轨迹
        sigma_path_traj: ndarray(T+1, 8) — 路径 uncertainty 轨迹

    返回:
        ndarray(T+1,) float64 — D 值序列
    """
    mu_path_array = np.asarray(mu_path_traj, dtype=np.float64)
    sigma_path_array = np.asarray(sigma_path_traj, dtype=np.float64)
    if mu_path_array.ndim != 2 or mu_path_array.shape[1] != PATH_COUNT:
        raise ValueError(
            f"mu_path_traj must have shape (T+1, {PATH_COUNT}), got {mu_path_array.shape}."
        )
    if sigma_path_array.shape != mu_path_array.shape:
        raise ValueError(
            "sigma_path_traj must have the same shape as mu_path_traj, "
            f"got {sigma_path_array.shape} and {mu_path_array.shape}."
        )
    T1 = mu_path_array.shape[0]
    # Vectorised: find best and runner-up path at every time step.
    # argsort descending along path axis → shape (T+1, 8)
    sorted_idx = np.argsort(mu_path_array, axis=1)[:, ::-1]
    lead_mu = mu_path_array[np.arange(T1), sorted_idx[:, 0]]
    runner_mu = mu_path_array[np.arange(T1), sorted_idx[:, 1]]
    lead_sigma = sigma_path_array[np.arange(T1), sorted_idx[:, 0]]
    runner_sigma = sigma_path_array[np.arange(T1), sorted_idx[:, 1]]
    delta = lead_mu - runner_mu
    denom = np.sqrt(lead_sigma ** 2 + runner_sigma ** 2 + 1e-8)
    return (delta / denom).astype(np.float64)

__all__ = [
    "build_choice_continuous_regressors",
    "build_exploration_bias_vector",
    "build_exploration_continuous_regressors",
    "choice_logits_from_regressors",
    "choice_prob",
    "center_choice_feature",
    "compute_D_seq",
    "decision_certainty",
    "finalize_trial_fix_prob_seq",
    "exploration_fixation_prob",
    "focal_confidence_integration_rule",
    "focal_lookahead_confidence_q_values",
    "focal_lookahead_q_values",
    "focal_lookahead_scores",
    "fixation_prob",
    "fixation_prob_from_features",
    "fixation_scores",
    "fixation_scores_from_regressors",
    "init_belief",
    "load_belief_trajs",
    "normalize_choice_continuous",
    "normalize_exploration_continuous",
    "path_optimal_probabilities",
    "path_selection_confidence",
    "path_selection_confidence_mvn",
    "path_optimal_probabilities_mvn",
    "path_optimal_probabilities_qmc_diff",
    "path_pairwise_dominance_scores",
    "path_selection_confidence_pairwise",
    "path_selection_confidence_qmc_diff",
    "run_trial_forward_raw",
    "run_trials_forward",
    "safe_log",
    "save_belief_trajs",
    "sigmoid",
    "softmax",
    "stop_probability",
    "zscore_vector",
]
