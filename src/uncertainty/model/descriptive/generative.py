# -*- coding: utf-8 -*-
"""Descriptive model generative logic.

Given parameters and observations, this module computes fixation, stopping and
choice probabilities, replays trials, and produces belief trajectories.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from uncertainty.task import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT, as_fixation_list, validate_fixation_node
from uncertainty.model.primitives import (
    EXP_CLIP,
    as_float64_vector,
    bayesian_update,
    compute_path_stats,
    observation_rng_for_trial,
    sampled_mean_observation,
)
from .params import ZSCORE_EPS, bias_flags_from_spec, get_update_params, normalize_model_spec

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


def zscore_matrix_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对二维矩阵逐列做 z-score，并返回拟合好的 mean/std 以便后续复用。

    参数:
        values: shape=(N, K) — N 个样本，K 个特征列

    返回:
        z: shape=(N, K) — 列标准化后的矩阵（对 std≤1e-12 的列输出全 0）
        mean: shape=(K,) — 每列的均值
        std: shape=(K,) — 每列的总体标准差

    异常:
        ValueError — 输入不是 2D
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {array.shape}.")
    mean = np.mean(array, axis=0)
    std = np.std(array, axis=0)
    safe_std = np.where(std <= ZSCORE_EPS, 1.0, std)  # 低方差列用 1.0 代替，避免除零
    z = (array - mean) / safe_std
    z[:, std <= ZSCORE_EPS] = 0.0                      # 低方差列强制输出 0
    return z, mean.astype(np.float64), std.astype(np.float64)


def apply_column_scaler(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """把预先拟合好的列级 scaler（mean/std）应用于新数据。

    用于 global_scaling 模式：在第一趟前向中拟合全局 mean/std，
    此后在第二趟前向或仿真中复用该 scaler。

    参数:
        values: shape=(N, K) 或 (K,) — 待缩放的数据
        mean: shape=(K,) — 预拟合的列均值
        std: shape=(K,) — 预拟合的列标准差

    返回:
        shape 与 values 相同的标准化后数组
    """
    array = np.asarray(values, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    safe_std = np.where(std_arr <= ZSCORE_EPS, 1.0, std_arr)  # 低标准差列用 1.0 除
    z = (array - mean_arr) / safe_std
    if array.ndim == 2:
        z[:, std_arr <= ZSCORE_EPS] = 0.0       # 二维：低方差列输出 0
    else:
        z[..., std_arr <= ZSCORE_EPS] = 0.0     # 一维：对应位置输出 0
    return z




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
    """根据 ``model_spec`` 中启用的离散项构造 exploration bias。

    连续特征只覆盖 value、uncertainty 和距离。除此之外，当前描述性模型还
    支持三类离散偏好：

    - ``side``：左侧节点固定加 ``beta_side``；
    - ``switch``：候选节点与当前位置左右侧不同时加 ``beta_switch``；
    - ``class``：不同空间位置类别加 ``beta_class1/2/3``。

    ``enabled_biases`` 会决定哪些项实际进入模型。未启用的项即使参数字典中
    存在，也不会影响返回 bias，这一点对网格比较不同模型族很重要。
    """
    spec = normalize_model_spec(model_spec)
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    current_fixation = validate_fixation_node(current_fixation)
    side_mask = as_float64_vector(side_left_mask, NODE_COUNT, "side_left_mask")
    bias = np.zeros(NODE_COUNT, dtype=np.float64)

    # side: 左侧节点=1，右侧节点=0，因此 beta_side 是左侧相对右侧的偏置。
    if use_side:
        bias += beta_side * side_mask

    # switch: 中心点 O 没有左右侧，因此第一眼不产生 switch 偏置。
    if use_switch:
        if current_fixation == 0:
            switch_bias = np.zeros(NODE_COUNT, dtype=np.float64)
        else:
            current_left = side_mask[current_fixation - 1]
            switch_bias = (side_mask != current_left).astype(np.float64)
        bias += beta_switch * switch_bias

    # class: 三个显式类别系数 + 一个隐式 baseline 类别。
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
    """归一化 exploration 连续特征。

    支持三种模式：

    - ``raw``：不归一化，直接使用原始 ``[mu, sigma, distance]``；
    - ``stepwise_zscore``：每个时间步内，在 14 个候选节点之间逐列 z-score；
    - ``global_scaling``：使用所有 trial-step-node 样本拟合出的全局 mean/std。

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
    """归一化 choice 连续特征。

    choice 的决策集合是 8 条合法路径，因此 ``stepwise_zscore`` 是在当前
    trial 的 8 条路径内逐列标准化；``global_scaling`` 则使用跨 trial 的
    全局路径特征 scaler。返回 shape 始终为 ``(8, 2)``。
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
    """由已构造好的特征直接计算下一眼 fixation 概率。

    这是一个低层 helper：调用方需要先完成 raw 特征构造、归一化和 bias 构造。
    返回 ``softmax(logits)``，shape 为 ``(14,)``，和为 1。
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
            global_mean=global_mean, global_std=global_std,
        )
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
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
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
    cont_norm = normalize_choice_continuous(
        cont_raw, spec["normalization"],
        global_mean=global_mean, global_std=global_std,
    )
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

    eta_obs_init, lambda_frac_obs_init = get_update_params(explore_params, "init", spec)

    return bayesian_update(
        mu0, sigma0,
        fixation_node=0,
        node_rewards=rewards,
        dist_matrix=dist_matrix,
        eta_obs=eta_obs_init,
        lambda_frac_obs=lambda_frac_obs_init,
    )




def _get_update_params(
    explore_params: dict,
    stage: str,
    model_spec: dict | None = None,
) -> tuple[float, float]:
    """根据 model_spec 和阶段名称返回观测噪声参数 (eta_obs, lambda_frac_obs)。

    阶段:
        "init"    — 初始化阶段（中央注视 O 的贝叶斯更新）
        "explore" — 探索阶段（自由注视的贝叶斯更新）

    参数化取决于 model_spec["update_mode"]:
        single      → 两阶段共用 eta_obs、lambda_frac_obs
        init_sigma  → eta_obs 分开，lambda_frac_obs 共用
        separate    → 两阶段完全独立（四参数）

    参数:
        explore_params: dict — 探索参数字典
        stage: str — "init" 或 "explore"
        model_spec: 模型族配置

    返回:
        (eta_obs: float, lambda_frac_obs: float)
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
        2. 以中央白点 O (fixation_node=0) 为注视位置，
           使用初始化阶段的参数 (σ_min_init, α_obs_init) 做一次贝叶斯更新
        3. 返回更新后的后验作为 t=0 初始信念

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
    if spec.get("observation_mode", "expected") == "expected":
        return _init_belief_expected(node_rewards, dist_matrix, explore_params, spec)
    if rng is None:
        raise ValueError("sampled_mean observation_mode requires an rng.")

    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")

    mu0 = np.full(NODE_COUNT, mu_prior, dtype=np.float64)
    sigma0 = np.full(NODE_COUNT, sigma_prior, dtype=np.float64)
    eta_obs_init, lambda_frac_obs_init = _get_update_params(explore_params, "init", spec)
    observation = sampled_mean_observation(
        rewards,
        fixation_node=0,
        dist_matrix=dist_matrix,
        eta_obs=eta_obs_init,
        lambda_frac_obs=lambda_frac_obs_init,
        n_samples=spec.get("observation_samples", 1),
        rng=rng,
    )
    return bayesian_update(
        mu0,
        sigma0,
        fixation_node=0,
        node_rewards=observation,
        dist_matrix=dist_matrix,
        eta_obs=eta_obs_init,
        lambda_frac_obs=lambda_frac_obs_init,
    )


def _observation_for_update(
    rewards: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    eta_obs: float,
    lambda_frac_obs: float,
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
    return sampled_mean_observation(
        rewards,
        fixation_node=fixation_node,
        dist_matrix=dist_matrix,
        eta_obs=eta_obs,
        lambda_frac_obs=lambda_frac_obs,
        n_samples=model_spec.get("observation_samples", 1),
        rng=rng,
    )


def _compute_global_scaler_from_trials(raw_feature_trajs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """在所有 trial-step-node 样本上拟合统一的列级 z-score scaler。

    用于 global_scaling 归一化模式的第一趟结束后的 scaler 拟合阶段。

    处理: 将全部 trial 的全部 (时间步, 节点) 样本拼接成一个 (总样本数, 3)
    的大矩阵，然后对每一列计算 mean 和 std。

    参数:
        raw_feature_trajs: list of ndarray(T, 14, 3) — 每个 trial 的 raw 连续特征

    返回:
        {"mean": ndarray(3,), "std": ndarray(3,)} — 三列特征的全局均值和标准差
    """
    if not raw_feature_trajs:
        raise ValueError("raw_feature_trajs must not be empty.")
    # 拼接所有 trial 的所有 (step, node) → (总样本数, 3)
    stacked = np.concatenate(
        [traj.reshape(-1, traj.shape[-1]) for traj in raw_feature_trajs if traj.size > 0],
        axis=0,
    )
    _, mean, std = zscore_matrix_columns(stacked)
    return {"mean": mean.astype(np.float64), "std": std.astype(np.float64)}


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
    eta_obs_explore, lambda_frac_obs_explore = _get_update_params(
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
        observation = _observation_for_update(
            rewards,
            fixation_node,
            dist_matrix,
            eta_obs_explore,
            lambda_frac_obs_explore,
            spec,
            observation_rng,
        )
        mu, sigma = bayesian_update(
            mu, sigma, fixation_node, observation, dist_matrix,
            eta_obs_explore, lambda_frac_obs_explore,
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
    global_scaler: dict[str, np.ndarray] | None = None,
) -> list[np.ndarray]:
    """基于 raw 连续 regressor 和 global scaler（如需要）生成注视概率序列。

    这是 global_scaling 模式的 "第二趟" 或单独调用时的概率计算步骤。

    对每个时间步:
        1. 取 raw regressor (14,3)
        2. 按 model_spec["normalization"] 做归一化
           - "stepwise_zscore" → 在当前步的 14 节点内 z-score
           - "global_scaling"  → 用预拟合的 global_scaler
           - "raw"             → 不归一化
        3. 从 explore_params 取偏置 β
        4. 构建偏置向量
        5. 计算注视概率 (softmax)

    参数:
        raw_forward: dict — run_trial_forward_raw() 的输出
        explore_params: dict — 探索参数
        geom: dict — 几何常量
        model_spec: 控制归一化模式和偏置激活
        global_scaler: {"mean": (3,), "std": (3,)} — global_scaling 模式的 scaler

    返回:
        list[ndarray] — 长度 T，每个元素 shape=(14,) 的注视概率分布
    """
    spec = normalize_model_spec(model_spec)
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)
    beta_side = float(explore_params.get("beta_side", 0.0))
    beta_switch = float(explore_params.get("beta_switch", 0.0))
    beta_class1 = float(explore_params.get("beta_class1", 0.0))
    beta_class2 = float(explore_params.get("beta_class2", 0.0))
    beta_class3 = float(explore_params.get("beta_class3", 0.0))
    beta_v = float(explore_params["beta_v"])
    beta_u = float(explore_params["beta_u"])
    beta_d = float(explore_params["beta_d"])

    fix_prob_seq: list[np.ndarray] = []
    for step_idx in range(len(raw_forward["fixation_seq"])):
        cont_raw = np.asarray(raw_forward["raw_reg_traj"][step_idx], dtype=np.float64)
        # ── 归一化 ──
        if spec["normalization"] == "global_scaling":
            if global_scaler is None:
                raise ValueError("global_scaling requires global_scaler.")
            cont_norm = normalize_exploration_continuous(
                cont_raw, "global_scaling",
                global_mean=global_scaler["mean"],
                global_std=global_scaler["std"],
            )
        else:
            cont_norm = normalize_exploration_continuous(
                cont_raw, spec["normalization"],
            )
        # ── 偏置 ──
        bias = build_exploration_bias_vector(
            int(raw_forward["current_fix_before"][step_idx]),
            side_left_mask, position_class_index,
            beta_side, beta_switch,
            beta_class1, beta_class2, beta_class3,
            spec,
        )
        # ── softmax 概率 ──
        fix_prob_seq.append(
            fixation_prob_from_features(cont_norm, bias, beta_v, beta_u, beta_d)
        )
    return fix_prob_seq


def run_trials_forward(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> tuple[list[dict], dict[str, np.ndarray] | None]:
    """批量前向回放：对所有 trial 生成信念轨迹。

    对于 global_scaling 归一化模式，采用两趟前向:
        第一趟: run_trial_forward_raw() 收集 raw 特征
                → _compute_global_scaler_from_trials() 拟合全局 scaler
        第二趟: finalize_trial_fix_prob_seq() 用 scaler 生成注视概率

    对于 stepwise_zscore / raw 模式，仅需一趟（每次单独归一化，无需全局 scaler）。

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
        global_scaler: dict | None — global_scaling 模式下的 scaler，其他模式为 None
    """
    spec = normalize_model_spec(model_spec)

    # ── 第一趟: raw 前向 ──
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

    # ── 如果需要 global_scaling，拟合全局 scaler ──
    global_scaler = None
    if spec["normalization"] == "global_scaling":
        raw_feature_trajs = [
            out["raw_reg_traj"] for out in raw_outputs
            if out["raw_reg_traj"].size > 0
        ]
        if raw_feature_trajs:
            global_scaler = _compute_global_scaler_from_trials(raw_feature_trajs)

    # ── 第二趟: 生成注视概率 ──
    belief_trajs: list[dict] = []
    for raw_out in raw_outputs:
        fix_prob_seq = finalize_trial_fix_prob_seq(
            raw_out, explore_params, geom,
            model_spec=spec, global_scaler=global_scaler,
        )
        belief_trajs.append(
            {
                "mu_traj": raw_out["mu_traj"],
                "sigma_traj": raw_out["sigma_traj"],
                "mu_path_traj": raw_out["mu_path_traj"],
                "sigma_path_traj": raw_out["sigma_path_traj"],
                "fix_prob_seq": fix_prob_seq,
            }
        )
    return belief_trajs, global_scaler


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
                "mu_traj": np.asarray(traj["mu_traj"], dtype=np.float64),
                "sigma_traj": np.asarray(traj["sigma_traj"], dtype=np.float64),
                "mu_path_traj": np.asarray(traj["mu_path_traj"], dtype=np.float64),
                "sigma_path_traj": np.asarray(traj["sigma_path_traj"], dtype=np.float64),
            }
            for traj in belief_trajs
        ],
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
    "apply_column_scaler",
    "build_choice_continuous_regressors",
    "build_exploration_bias_vector",
    "build_exploration_continuous_regressors",
    "choice_logits_from_regressors",
    "choice_prob",
    "compute_D_seq",
    "decision_certainty",
    "finalize_trial_fix_prob_seq",
    "fixation_prob",
    "fixation_prob_from_features",
    "fixation_scores",
    "fixation_scores_from_regressors",
    "init_belief",
    "load_belief_trajs",
    "normalize_choice_continuous",
    "normalize_exploration_continuous",
    "run_trial_forward_raw",
    "run_trials_forward",
    "safe_log",
    "save_belief_trajs",
    "sigmoid",
    "softmax",
    "stop_probability",
    "zscore_matrix_columns",
    "zscore_vector",
]
