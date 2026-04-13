from __future__ import annotations

import numpy as np

from .utils import EXP_CLIP, as_float64_vector, sigmoid, softmax, validate_fixation_node

_ZSCORE_EPS = 1e-12


def _zscore_vector(values: np.ndarray) -> np.ndarray:
    """Return a stable z-score transform for a 1D decision vector."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {array.shape}.")
    mean = float(np.mean(array))
    std = float(np.std(array))
    if std <= _ZSCORE_EPS:
        return np.zeros_like(array)
    return (array - mean) / std


def obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """计算当前 fixation 对全部 14 个任务节点的距离衰减观测噪声方差。

    对应文档公式：

        sigma_obs,j^2(f_t) = sigma_min^2 * exp(alpha * d(f_t, j)^2)

    其中 fixation_node 使用 15 位置几何索引空间：
    - 0 表示中央白点 O
    - 1~14 表示任务节点

    返回值只覆盖 14 个任务节点，所以会取 `dist_matrix[fixation_node, 1:15]`。
    """
    fixation_node = validate_fixation_node(fixation_node)
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (15, 15):
        raise ValueError(f"dist_matrix must have shape (15, 15), got {dist_array.shape}.")

    # 当 alpha * d^2 很大时，exp(.) 可能上溢。这里做 clip 的目的是在不改变
    # 实际建模意图的前提下，保证指数运算保持有限。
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
    """执行一次由 fixation event 触发的全局贝叶斯更新。

    该模型把一次 fixation 理解为“以当前注视位置为中心的场景级观测”，
    而不是只更新被直接注视到的单个节点，因此 14 个任务节点会被同时更新。

    对每个节点 j，实现的更新公式为：

        sigma_new^2 = (1 / sigma_old^2 + 1 / sigma_obs^2)^(-1)
        mu_new      = sigma_new^2 * (mu_old / sigma_old^2 + r_j / sigma_obs^2)

    其中 r_j 直接使用节点真实奖励值，这与 `model.md` 中的当前版本约定一致。
    """
    mu_array = as_float64_vector(mu, 14, "mu")
    sigma_array = as_float64_vector(sigma, 14, "sigma")
    reward_array = as_float64_vector(node_rewards, 14, "node_rewards")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    noise_sq = obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs)
    # 对外状态变量 sigma 用的是标准差，但闭式高斯更新公式使用的是方差，
    # 所以这里显式转换，避免在实现中混淆 sigma 和 sigma^2。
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
    """将节点层 belief 聚合成 8 条合法路径的路径层 belief。

    对每条合法路径 p=(i, j, k)，实现：

        mu_p      = mu_i + mu_j + mu_k
        sigma_p^2 = sigma_i^2 + sigma_j^2 + sigma_k^2
        sigma_p   = sqrt(sigma_p^2)

    这对应文档中的独立近似：路径 uncertainty 由路径上节点方差直接相加得到。
    """
    mu_array = as_float64_vector(mu, 14, "mu")
    sigma_array = as_float64_vector(sigma, 14, "sigma")
    path_idx = np.asarray(path_indices, dtype=np.int64)
    if path_idx.shape != (8, 3):
        raise ValueError(f"path_indices must have shape (8, 3), got {path_idx.shape}.")
    if np.any(path_idx < 0) or np.any(path_idx > 13):
        raise ValueError("path_indices must stay within node array bounds [0, 13].")

    mu_path = mu_array[path_idx].sum(axis=1)
    var_path = np.square(sigma_array[path_idx], dtype=np.float64).sum(axis=1)
    sigma_path = np.sqrt(np.clip(var_path, 1e-16, None))
    return mu_path.astype(np.float64), sigma_path.astype(np.float64)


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
) -> np.ndarray:
    """计算全部 14 个候选下一注视节点的 exploration 打分。

    对应公式：

        S_i^(t) = beta_v * mu_i^(t) + beta_u * sigma_i^(t) - beta_d * d(i_t, i)
                  + side_bias_i + class_bias_i

    其中 current_fixation 处在 15 位置几何索引空间里，而返回的打分顺序保持
    为文档规定的节点顺序 1..14。
    """
    mu_array = as_float64_vector(mu, 14, "mu")
    sigma_array = as_float64_vector(sigma, 14, "sigma")
    current_fixation = validate_fixation_node(current_fixation)
    # if beta_v < 0.0 or beta_d < 0.0:
    #     raise ValueError("beta_v and beta_d must be non-negative.")

    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (15, 15):
        raise ValueError(f"dist_matrix must have shape (15, 15), got {dist_array.shape}.")
    side_mask = as_float64_vector(side_left_mask, 14, "side_left_mask")
    class_index = np.asarray(position_class_index, dtype=np.int64)
    if class_index.shape != (14,):
        raise ValueError(
            f"position_class_index must have shape (14,), got {class_index.shape}."
        )
    if np.any(class_index < 0) or np.any(class_index > 3):
        raise ValueError("position_class_index must contain only values in [0, 3].")

    # 这里只对 14 个任务节点计算距离，因为当前版本的自由探索阶段不允许把 O
    # 作为下一次 fixation 的候选位置。
    distances = dist_array[current_fixation, 1:15]
    if current_fixation == 0:
        switch_bias = np.zeros(14, dtype=np.float64)
    else:
        current_left = side_mask[current_fixation - 1]
        switch_bias = (side_mask != current_left).astype(np.float64)
    class_bias = (
        beta_class1 * (class_index == 0).astype(np.float64)
        + beta_class2 * (class_index == 1).astype(np.float64)
        + beta_class3 * (class_index == 2).astype(np.float64)
    )
    mu_z = _zscore_vector(mu_array)
    sigma_z = _zscore_vector(sigma_array)
    distance_z = _zscore_vector(distances)
    scores = (
        beta_v * mu_z
        + beta_u * sigma_z
        - beta_d * distance_z
        + beta_side * side_mask
        + beta_switch * switch_bias
        + class_bias
    )
    return scores.astype(np.float64)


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
) -> np.ndarray:
    """将 exploration 打分转换为归一化的下一注视分布。

    对应公式：

        P(i_{t+1}=i) = softmax(S_i^(t))

    归一化范围是全部 14 个任务节点，并且允许回访，这与模型定义一致。
    """
    scores = fixation_scores(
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
    )
    return softmax(scores)


def decision_certainty(mu_path: np.ndarray, sigma_path: np.ndarray) -> float:
    """计算 stopping 模块使用的路径可分性统计量 D_t。

    令 lead 为当前 `mu_path` 最大的路径，runner-up 为第二大的路径，则：

        D_t = (mu_lead - mu_runner) / sqrt(sigma_lead^2 + sigma_runner^2)

    分母里加入一个很小的 epsilon，是为了避免两条路径方差都极小时出现除零问题。
    """
    mu_path_array = as_float64_vector(mu_path, 8, "mu_path")
    sigma_path_array = as_float64_vector(sigma_path, 8, "sigma_path")
    if np.any(sigma_path_array <= 0.0):
        raise ValueError("sigma_path must contain strictly positive values.")

    sorted_idx = np.argsort(mu_path_array)[::-1]
    lead_idx = int(sorted_idx[0])
    runner_up_idx = int(sorted_idx[1])
    delta = mu_path_array[lead_idx] - mu_path_array[runner_up_idx]
    denom = np.sqrt(
        sigma_path_array[lead_idx] ** 2 + sigma_path_array[runner_up_idx] ** 2 + 1e-8
    )
    return float(delta / denom)


def stop_probability(D_t: float, theta_stop: float, beta_s: float) -> float:
    """计算时刻 t 在 belief 更新后的停止概率。

    对应公式：

        P(y_t = 1) = sigmoid(beta_s * (D_t - theta_stop))
    """
    if beta_s <= 0.0:
        raise ValueError(f"beta_s must be positive, got {beta_s}.")
    return float(sigmoid(beta_s * (float(D_t) - float(theta_stop))))


def choice_prob(
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
    beta_choice_v: float,
    beta_choice_u: float,
) -> np.ndarray:
    """计算 8 条合法路径上的最终选择概率。

    对应文档公式：

        S_p = beta_choice_v * mu_p + beta_choice_u * sigma_p
        P(choose p) = softmax(S_p)
    """
    if beta_choice_v < 0.0:
        raise ValueError("beta_choice_v must be non-negative.")

    mu_path_array = as_float64_vector(mu_path, 8, "mu_path")
    sigma_path_array = as_float64_vector(sigma_path, 8, "sigma_path")
    mu_path_z = _zscore_vector(mu_path_array)
    sigma_path_z = _zscore_vector(sigma_path_array)
    scores = beta_choice_v * mu_path_z + beta_choice_u * sigma_path_z
    return softmax(scores)
