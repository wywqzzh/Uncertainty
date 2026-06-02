# -*- coding: utf-8 -*-
"""观测模型：由注视位置决定各节点的观测噪声。

在当前 descriptive 模型中，猴子每次注视一个位置后，并不是只更新被注视
节点，而是对 14 个任务节点同步做一次高斯贝叶斯更新。不同节点的更新强度
由该节点到当前注视点的距离控制：

    sigma_obs,j^2 = sigma_min^2 * exp(alpha_obs * d(f, j)^2)

距离越近，观测噪声越小，belief 更新越强；距离越远，观测噪声越大，更新越弱。
本模块只负责这部分 observation kernel 和 ``update_mode`` 到参数名的映射，
不负责执行贝叶斯更新，也不负责拟合。
"""

from __future__ import annotations

import numpy as np

from .task import DIST_MATRIX_DIM, NODE_COUNT, validate_fixation_node
from .utils import EXP_CLIP, as_float64_vector, normalize_model_spec


def obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
    """计算一次 fixation 对所有 14 个任务节点产生的观测噪声方差。

    参数:
        fixation_node:
            当前注视位置。允许 ``0`` 表示中心白点 O（只用于初始化），
            也允许 ``1..14`` 表示实际任务节点。
        dist_matrix:
            ``build_geometry()`` 生成的 ``(15, 15)`` 欧式距离矩阵。
            行列 ``0`` 是中心点 O，行列 ``1..14`` 对应任务节点。
        sigma_min:
            当前阶段的最小观测标准差，必须为正。
        alpha_obs:
            距离衰减的指数系数，必须为正。

    返回:
        ``ndarray(14,)``，第 j 个元素是对任务节点 j+1 的观测噪声方差。

    说明:
        这里返回的是方差而不是标准差，因为后续贝叶斯更新直接在方差
        精度空间中计算。指数项会按 ``EXP_CLIP`` 裁剪以避免 overflow。
    """
    fixation_node = validate_fixation_node(fixation_node)
    if sigma_min <= 0.0:
        raise ValueError(f"sigma_min must be positive, got {sigma_min}.")
    if alpha_obs <= 0.0:
        raise ValueError(f"alpha_obs must be positive, got {alpha_obs}.")

    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")

    # 只取 1..14 这些任务节点到当前注视点的距离；中心点 O 不进入 trial belief。
    d_sq = np.square(dist_array[fixation_node, 1:15], dtype=np.float64)
    # 距离越远，观测噪声按 exp(alpha * d^2) 增大；裁剪只影响极端溢出保护。
    exp_term = np.exp(np.clip(alpha_obs * d_sq, a_min=None, a_max=EXP_CLIP))
    noise_sq = (float(sigma_min) ** 2) * exp_term
    # 后续会取 1 / noise_sq，因此保持严格正数下界。
    return np.clip(noise_sq, 1e-16, None)


def observation_rng_for_trial(base_seed: int, trial_id: int) -> np.random.Generator:
    """为单个 trial 构造 deterministic RNG，用作 common random numbers。

    ``sampled_mean`` 会把随机观测噪声折叠进固定的伪随机样本中。优化器在不同
    参数点上反复调用目标函数时，同一个 ``(base_seed, trial_id)`` 会得到同一串
    标准正态样本；变化的只是这些样本被当前 ``sigma_min/alpha_obs`` 缩放后的幅度。
    这样目标函数保持可重复，同时仍能表达“少量 noisy observation 的均值不等于真值”。
    """
    seed = int(base_seed)
    trial = int(trial_id)
    if seed < 0:
        raise ValueError(f"base_seed must be non-negative, got {seed}.")
    if trial < 0:
        raise ValueError(f"trial_id must be non-negative, got {trial}.")
    return np.random.default_rng(np.random.SeedSequence([seed, trial]))


def sampled_mean_observation(
    node_rewards: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成一次 ``sampled_mean`` 观测向量。

    对每个节点 j，单次感知观测为 ``o_j = r_j + eps_j``，
    ``eps_j ~ N(0, sigma_obs,j^2)``。如果一次 fixation 内采样 M 次再取均值，
    均值观测满足：

        ``mean(o_j) = r_j + z_j * sigma_obs,j / sqrt(M)``

    因此无需显式生成 ``(M, 14)`` 个样本，只需生成 14 个标准正态并按
    ``sigma_obs/sqrt(M)`` 缩放即可。M 越大，观测均值越接近 ``obs=r`` 的期望路径。
    """
    samples = int(n_samples)
    if samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {samples}.")
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    noise_std = np.sqrt(
        obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs),
        dtype=np.float64,
    )
    noise = rng.normal(loc=0.0, scale=1.0, size=NODE_COUNT).astype(np.float64)
    return rewards + noise_std * noise / np.sqrt(float(samples))


def get_update_params(
    explore_params: dict,
    stage: str,
    model_spec: dict | None = None,
) -> tuple[float, float]:
    """根据 ``model_spec["update_mode"]`` 返回指定阶段的观测参数。

    当前模型把 belief 更新分成两个阶段：

    - ``stage="init"``：探索开始前，中心白点 O 触发的一次初始化更新；
    - ``stage="explore"``：自由探索过程中，每次真实 fixation 触发的更新。

    ``update_mode`` 决定两个阶段是否共享参数：

    - ``single``：两阶段共用 ``sigma_min`` 和 ``alpha_obs``；
    - ``init_sigma``：两阶段使用不同 ``sigma_min``，共享 ``alpha_obs``；
    - ``separate``：两阶段各自拥有 ``sigma_min`` 和 ``alpha_obs``。

    返回值顺序固定为 ``(sigma_min, alpha_obs)``，供 forward/simulate 调用。
    """
    spec = normalize_model_spec(model_spec)
    update_mode = spec["update_mode"]

    # single: 初始化和探索完全共用同一套 observation kernel。
    if update_mode == "single":
        return float(explore_params["sigma_min"]), float(explore_params["alpha_obs"])

    # init_sigma: 只允许最小噪声在初始化/探索之间变化，距离衰减系数共用。
    if update_mode == "init_sigma":
        alpha_obs = float(explore_params["alpha_obs"])
        if stage == "init":
            return float(explore_params["sigma_min_init"]), alpha_obs
        if stage == "explore":
            return float(explore_params["sigma_min_explore"]), alpha_obs
        raise ValueError(f"Unknown update stage {stage!r}.")

    # separate: 初始化和探索拥有完全独立的 observation kernel。
    if update_mode == "separate":
        if stage == "init":
            return float(explore_params["sigma_min_init"]), float(explore_params["alpha_obs_init"])
        if stage == "explore":
            return float(explore_params["sigma_min_explore"]), float(explore_params["alpha_obs_explore"])
        raise ValueError(f"Unknown update stage {stage!r}.")
    raise ValueError(f"Unknown update_mode {update_mode!r}.")


__all__ = [
    "get_update_params",
    "obs_noise_sq",
    "observation_rng_for_trial",
    "sampled_mean_observation",
]
