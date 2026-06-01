# -*- coding: utf-8 -*-
"""信念更新与路径层 belief 聚合。

本模块承接 observation kernel 的输出，负责把节点层 belief
``(mu, sigma)`` 沿真实观测数据更新，并派生 8 条合法路径的 value /
uncertainty。它不关心猴子下一眼会看哪里，也不关心最终选择概率；
这些 descriptive policy 逻辑放在 ``descriptive.py``。
"""

from __future__ import annotations

import numpy as np

from .observation import get_update_params, obs_noise_sq
from .task import NODE_COUNT, PATH_COUNT
from .utils import as_float64_vector, normalize_model_spec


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


def init_belief(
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

    sigma_min_init, alpha_obs_init = get_update_params(explore_params, "init", spec)

    return bayesian_update(
        mu0, sigma0,
        fixation_node=0,
        node_rewards=rewards,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
    )


__all__ = ["bayesian_update", "compute_path_stats", "extract_final_beliefs", "init_belief"]
