# -*- coding: utf-8 -*-
"""Shared generative primitives for the task models.

This module contains the pieces that are genuinely shared by the descriptive
model and the optimal agent: numeric input validation, observation noise,
Bayesian belief updates, and path-level belief aggregation.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from uncertainty.task import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT, validate_fixation_node

EXP_CLIP = 700.0

def as_float64_vector(values: Iterable[float], size: int, name: str) -> np.ndarray:
    """将一维数值输入转换为 float64 ndarray，并强制校验期望的 shape=(size,) 和有限性。

    参数:
        values: 可迭代的数值序列
        size:   期望的向量长度
        name:   变量名（用于错误消息）

    返回:
        shape=(size,)、dtype=np.float64 的向量

    异常:
        ValueError — shape 不匹配 或 存在非有限值 (NaN/Inf)
    """
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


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


def bayesian_update(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """执行一次由 fixation 触发的全局高斯贝叶斯更新。

    输入的 ``mu`` 和 ``sigma`` 是节点层当前 belief，shape 均为 ``(14,)``。
    每次更新会同时作用到所有 14 个节点，只是每个节点的观测噪声不同：

        sigma_new^2 = 1 / (1 / sigma_old^2 + 1 / sigma_obs^2)
        mu_new      = sigma_new^2 * (mu_old / sigma_old^2 + reward / sigma_obs^2)

    当前 descriptive pipeline 使用真实 ``node_rewards`` 作为观测值，不额外
    采样 noisy observation；噪声只控制 belief 向真实 reward 靠近的强度。

    返回:
        ``(mu_new, sigma_new)``，均为 ``float64`` 的 ``ndarray(14,)``。
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    reward_array = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    # observation.py 根据注视位置和距离给出每个节点的观测方差。
    noise_sq = obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs)
    # 对外 sigma 表示标准差；贝叶斯更新在方差/精度空间中计算。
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
    """把节点层 belief 聚合为 8 条合法路径的 belief。

    ``path_indices`` 是 ``build_geometry()`` 生成的 0-based 路径索引，
    shape 固定为 ``(8, 3)``。每条路径包含 3 个节点：

        mu_path[p]    = sum(mu[path_nodes])
        sigma_path[p] = sqrt(sum(sigma[path_nodes]^2))

    这里假设节点 reward 的后验独立，因此路径方差是节点方差之和。
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    path_idx = np.asarray(path_indices, dtype=np.int64)
    if path_idx.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {path_idx.shape}.")
    if np.any(path_idx < 0) or np.any(path_idx > 13):
        raise ValueError("path_indices must stay within node array bounds [0, 13].")

    # 路径 value 是节点 value 的线性和；路径 uncertainty 用独立方差相加。
    mu_path = mu_array[path_idx].sum(axis=1)
    var_path = np.square(sigma_array[path_idx], dtype=np.float64).sum(axis=1)
    sigma_path = np.sqrt(np.clip(var_path, 1e-16, None))
    return mu_path.astype(np.float64), sigma_path.astype(np.float64)


def extract_final_beliefs(trials: list[dict], belief_trajs: list[dict]) -> list[dict]:
    """从每个 trial 的 belief 轨迹中抽取最终时刻 belief。

    脚本层在保存拟合结果时需要同时记录节点层和路径层的最终状态，
    供后续诊断、作图或 choice 阶段分析使用。本函数只做结构化提取：
    不重新计算 belief，也不改变轨迹内容。
    """
    final_beliefs: list[dict] = []
    for trial, traj in zip(trials, belief_trajs, strict=True):
        final_beliefs.append(
            {
                "trial_id": int(trial["trial_id"]),
                "mu": np.asarray(traj["mu_traj"][-1], dtype=np.float64),
                "sigma": np.asarray(traj["sigma_traj"][-1], dtype=np.float64),
                "mu_path": np.asarray(traj["mu_path_traj"][-1], dtype=np.float64),
                "sigma_path": np.asarray(traj["sigma_path_traj"][-1], dtype=np.float64),
            }
        )
    return final_beliefs


__all__ = [
    "EXP_CLIP",
    "as_float64_vector",
    "bayesian_update",
    "compute_path_stats",
    "extract_final_beliefs",
    "obs_noise_sq",
    "observation_rng_for_trial",
    "sampled_mean_observation",
]
