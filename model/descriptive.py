# -*- coding: utf-8 -*-
"""描述性策略层：exploration、stopping、choice 的特征与概率。

这个模块描述“给定当前 belief，猴子的行为概率如何计算”：

- exploration：在 14 个候选节点之间计算下一眼 fixation 概率；
- stopping：用最优路径与次优路径的相对确定度计算停止概率；
- choice：在 8 条合法路径之间计算最终选择概率。

注意这里是 descriptive model，不是 optimal planning agent。函数只根据当前
belief 构造特征并套用已拟合参数，不向未来 look-ahead，也不改变 observation
或 belief update 的定义。
"""

from __future__ import annotations

import numpy as np

from .task import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT, validate_fixation_node
from .utils import (
    as_float64_vector,
    apply_column_scaler,
    bias_flags_from_spec,
    normalize_model_spec,
    sigmoid,
    softmax,
    zscore_vector,
)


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


__all__ = [
    "build_choice_continuous_regressors",
    "build_exploration_bias_vector",
    "build_exploration_continuous_regressors",
    "choice_logits_from_regressors",
    "choice_prob",
    "decision_certainty",
    "fixation_prob",
    "fixation_prob_from_features",
    "fixation_scores",
    "fixation_scores_from_regressors",
    "normalize_choice_continuous",
    "normalize_exploration_continuous",
    "stop_probability",
]
