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


def obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """计算当前 fixation 对全部 14 个任务节点的距离衰减观测噪声方差。"""
    fixation_node = validate_fixation_node(fixation_node)
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")

    d_sq = np.square(dist_array[fixation_node, 1:15], dtype=np.float64)
    exp_term = np.exp(np.clip(alpha_obs * d_sq, a_min=None, a_max=EXP_CLIP))
    noise_sq = (float(sigma_min) ** 2) * exp_term
    return np.clip(noise_sq, 1e-16, None)


def bayesian_update(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """执行一次由 fixation event 触发的全局贝叶斯更新。"""
    mu_array =     as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array =     as_float64_vector(sigma, NODE_COUNT, "sigma")
    reward_array =     as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    noise_sq = obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs)
    prior_sq = np.clip(np.square(sigma_array, dtype=np.float64), 1e-16, None)
    sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / noise_sq)
    mu_new = sigma_sq_new * (mu_array / prior_sq + reward_array / noise_sq)
    sigma_new = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))
    return mu_new.astype(np.float64), sigma_new.astype(np.float64)


def compute_path_stats(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """将节点层 belief 聚合成 8 条合法路径的路径层 belief。"""
    mu_array =     as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array =     as_float64_vector(sigma, NODE_COUNT, "sigma")
    path_idx = np.asarray(path_indices, dtype=np.int64)
    if path_idx.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {path_idx.shape}.")
    if np.any(path_idx < 0) or np.any(path_idx > 13):
        raise ValueError("path_indices must stay within node array bounds [0, 13].")

    mu_path = mu_array[path_idx].sum(axis=1)
    var_path = np.square(sigma_array[path_idx], dtype=np.float64).sum(axis=1)
    sigma_path = np.sqrt(np.clip(var_path, 1e-16, None))
    return mu_path.astype(np.float64), sigma_path.astype(np.float64)


def build_exploration_continuous_regressors(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    dist_matrix: np.ndarray,
) -> np.ndarray:
    """构造 exploration 的 raw 连续 regressor: mu / sigma / distance。"""
    mu_array =     as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array =     as_float64_vector(sigma, NODE_COUNT, "sigma")
    current_fixation = validate_fixation_node(current_fixation)
    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")
    distances = np.asarray(dist_array[current_fixation, 1:15], dtype=np.float64)
    return np.column_stack([mu_array, sigma_array, distances]).astype(np.float64)


def build_choice_continuous_regressors(
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
) -> np.ndarray:
    """构造 choice 的 raw 连续 regressor: mu_path / sigma_path。"""
    mu_path_array =     as_float64_vector(mu_path, PATH_COUNT, "mu_path")
    sigma_path_array =     as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")
    return np.column_stack([mu_path_array, sigma_path_array]).astype(np.float64)


def _class_bias_vector(
    position_class_index: np.ndarray,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
) -> np.ndarray:
    class_index = np.asarray(position_class_index, dtype=np.int64)
    if class_index.shape != (NODE_COUNT,):
        raise ValueError(
            f"position_class_index must have shape ({NODE_COUNT},), got {class_index.shape}."
        )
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
    """根据 model_spec 构造离散 bias 向量。"""
    spec = normalize_model_spec(model_spec)
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    current_fixation = validate_fixation_node(current_fixation)
    side_mask =     as_float64_vector(side_left_mask, NODE_COUNT, "side_left_mask")
    bias = np.zeros(NODE_COUNT, dtype=np.float64)

    if use_side:
        bias += beta_side * side_mask
    if use_switch:
        if current_fixation == 0:
            switch_bias = np.zeros(NODE_COUNT, dtype=np.float64)
        else:
            current_left = side_mask[current_fixation - 1]
            switch_bias = (side_mask != current_left).astype(np.float64)
        bias += beta_switch * switch_bias
    if use_class:
        bias += _class_bias_vector(
            position_class_index,
            beta_class1,
            beta_class2,
            beta_class3,
        )
    return bias


def normalize_exploration_continuous(
    continuous: np.ndarray,
    normalization: str,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """对 exploration 的连续 regressor 应用指定归一化策略。"""
    mode = str(normalization).lower()
    array = np.asarray(continuous, dtype=np.float64)
    if array.shape != (NODE_COUNT, 3):
        raise ValueError(f"continuous must have shape ({NODE_COUNT}, 3), got {array.shape}.")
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


def normalize_choice_continuous(
    continuous: np.ndarray,
    normalization: str,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
) -> np.ndarray:
    """对 choice 的连续 regressor 应用指定归一化策略。"""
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


def fixation_scores_from_regressors(
    continuous: np.ndarray,
    bias: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
) -> np.ndarray:
    """从已构造的连续/离散 regressor 计算 exploration logits。"""
    cont = np.asarray(continuous, dtype=np.float64)
    bias_array =     as_float64_vector(bias, NODE_COUNT, "bias")
    if cont.shape != (NODE_COUNT, 3):
        raise ValueError(f"continuous must have shape ({NODE_COUNT}, 3), got {cont.shape}.")
    return (
        beta_v * cont[:, 0]
        + beta_u * cont[:, 1]
        - beta_d * cont[:, 2]
        + bias_array
    ).astype(np.float64)


def fixation_prob_from_features(
    continuous: np.ndarray,
    bias: np.ndarray,
    beta_v: float,
    beta_u: float,
    beta_d: float,
) -> np.ndarray:
    """从 feature 级表示直接生成下一注视概率。"""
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
    """高层 API：从 belief 直接生成 exploration logits。"""
    spec = normalize_model_spec(model_spec)
    cont_raw = build_exploration_continuous_regressors(
        mu,
        sigma,
        current_fixation,
        dist_matrix,
    )
    cont_norm = normalize_exploration_continuous(
        cont_raw,
        spec["normalization"],
        global_mean=global_mean,
        global_std=global_std,
    )
    bias = build_exploration_bias_vector(
        current_fixation,
        side_left_mask,
        position_class_index,
        beta_side,
        beta_switch,
        beta_class1,
        beta_class2,
        beta_class3,
        spec,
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
    """高层 API：从 belief 直接生成 exploration 概率。"""
    return softmax(
        fixation_scores(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
            side_left_mask,
            position_class_index,
            beta_v,
            beta_u,
            beta_d,
            beta_side,
            beta_switch,
            beta_class1,
            beta_class2,
            beta_class3,
            model_spec=model_spec,
            global_mean=global_mean,
            global_std=global_std,
        )
    )


def decision_certainty(mu_path: np.ndarray, sigma_path: np.ndarray) -> float:
    """计算 stopping 使用的路径可分性统计量。"""
    mu_path_array =     as_float64_vector(mu_path, PATH_COUNT, "mu_path")
    sigma_path_array =     as_float64_vector(sigma_path, PATH_COUNT, "sigma_path")
    if np.any(sigma_path_array <= 0.0):
        raise ValueError("sigma_path must contain strictly positive values.")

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
    """计算时刻 t 在 belief 更新后的停止概率。"""
    if beta_s <= 0.0:
        raise ValueError(f"beta_s must be positive, got {beta_s}.")
    return float(sigmoid(beta_s * (float(D_t) - float(theta_stop))))


def choice_logits_from_regressors(
    continuous: np.ndarray,
    beta_choice_v: float,
    beta_choice_u: float,
) -> np.ndarray:
    """从 choice 连续 regressor 计算 8 条路径的 logits。"""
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
    """计算 8 条合法路径上的最终选择概率。"""
    if beta_choice_v < 0.0:
        raise ValueError("beta_choice_v must be non-negative.")

    spec = normalize_model_spec(model_spec)
    cont_raw = build_choice_continuous_regressors(mu_path, sigma_path)
    cont_norm = normalize_choice_continuous(
        cont_raw,
        spec["normalization"],
        global_mean=global_mean,
        global_std=global_std,
    )
    return softmax(choice_logits_from_regressors(cont_norm, beta_choice_v, beta_choice_u))
