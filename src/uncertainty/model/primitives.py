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
# The generative model accepts the widest registered sensitivity range. Individual
# optimizers may still impose a stricter lower bound through a bound preset.
SIGMA0_MIN = 0.0001
SIGMA0_MAX = 10.0
SIGMA_MAX_CAP = 300.0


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


def endpoint_lambda(
    eta_obs: float,
    lambda_frac_obs: float,
    sigma_max_cap: float = SIGMA_MAX_CAP,
) -> float:
    """Compute the endpoint slope from optimized observation parameters."""
    eta = float(eta_obs)
    frac = float(lambda_frac_obs)
    cap = float(sigma_max_cap)
    if not np.isfinite(eta):
        raise ValueError(f"eta_obs must be finite, got {eta_obs}.")
    if not np.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"lambda_frac_obs must be in [0, 1], got {lambda_frac_obs}.")
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"sigma_max_cap must be positive and finite, got {sigma_max_cap}.")
    log_cap = float(np.log(cap))
    if eta >= log_cap:
        raise ValueError(
            "eta_obs must be smaller than log(sigma_max_cap), "
            f"got eta_obs={eta} and sigma_max_cap={cap}."
        )
    return frac * (log_cap - eta)


def endpoint_sigma0_sigma_max(
    eta_obs: float,
    lambda_frac_obs: float,
    sigma_max_cap: float = SIGMA_MAX_CAP,
) -> tuple[float, float]:
    """Convert optimized endpoint parameters to ``(sigma0, sigma_max)``."""
    eta = float(eta_obs)
    lambda_obs = endpoint_lambda(eta, lambda_frac_obs, sigma_max_cap)
    return float(np.exp(eta)), float(np.exp(eta + lambda_obs))


def sigma0_sigma_max_to_eta_lambda_frac(
    sigma0: float,
    sigma_max: float,
    sigma_max_cap: float = SIGMA_MAX_CAP,
) -> tuple[float, float]:
    """Convert interpretable endpoint sigmas to optimized parameters."""
    sigma0_value = float(sigma0)
    sigma_max_value = float(sigma_max)
    cap = float(sigma_max_cap)
    if not np.isfinite(sigma0_value) or sigma0_value < SIGMA0_MIN or sigma0_value > SIGMA0_MAX:
        raise ValueError(
            f"sigma0 must be finite and within [{SIGMA0_MIN}, {SIGMA0_MAX}], got {sigma0}."
        )
    if not np.isfinite(sigma_max_value) or sigma_max_value <= 0.0:
        raise ValueError(f"sigma_max must be positive and finite, got {sigma_max}.")
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"sigma_max_cap must be positive and finite, got {sigma_max_cap}.")
    if sigma_max_value < sigma0_value:
        raise ValueError(
            f"sigma_max must be >= sigma0, got sigma0={sigma0_value} and sigma_max={sigma_max_value}."
        )
    if sigma_max_value > cap:
        raise ValueError(f"sigma_max must be <= sigma_max_cap={cap}, got {sigma_max_value}.")
    eta = float(np.log(sigma0_value))
    denom = float(np.log(cap) - eta)
    if denom <= 0.0:
        raise ValueError(
            f"sigma0 must be smaller than sigma_max_cap={cap}, got sigma0={sigma0_value}."
        )
    lambda_frac = float((np.log(sigma_max_value) - eta) / denom)
    return eta, lambda_frac


def sigma_min_max_from_log_fraction(
    log_sigma_min: float,
    sigma_max_frac: float,
    sigma_max_cap: float,
) -> tuple[float, float]:
    """Convert constrained optimization parameters to noise endpoints."""
    log_min = float(log_sigma_min)
    frac = float(sigma_max_frac)
    cap = float(sigma_max_cap)
    if not np.isfinite(log_min):
        raise ValueError(f"log_sigma_min must be finite, got {log_sigma_min}.")
    if not np.isfinite(frac) or frac < 0.0 or frac > 1.0:
        raise ValueError(f"sigma_max_frac must be in [0, 1], got {sigma_max_frac}.")
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"sigma_max_cap must be positive and finite, got {sigma_max_cap}.")
    log_cap = float(np.log(cap))
    if log_min >= log_cap:
        raise ValueError(
            "log_sigma_min must be smaller than log(sigma_max_cap), "
            f"got log_sigma_min={log_min} and sigma_max_cap={cap}."
        )
    log_sigma_max = log_min + frac * (log_cap - log_min)
    return float(np.exp(log_min)), float(np.exp(log_sigma_max))


def sigma_min_max_to_log_fraction(
    sigma_min: float,
    sigma_max: float,
    sigma_max_cap: float,
) -> tuple[float, float]:
    """Convert interpretable additive-power endpoints to optimized parameters."""
    sigma_min_value = float(sigma_min)
    sigma_max_value = float(sigma_max)
    cap = float(sigma_max_cap)
    if (
        not np.isfinite(sigma_min_value)
        or sigma_min_value < SIGMA0_MIN
        or sigma_min_value > SIGMA0_MAX
    ):
        raise ValueError(
            f"sigma_min must be finite and within [{SIGMA0_MIN}, {SIGMA0_MAX}], "
            f"got {sigma_min}."
        )
    if not np.isfinite(sigma_max_value) or sigma_max_value < sigma_min_value:
        raise ValueError(
            "sigma_max must be finite and >= sigma_min, "
            f"got sigma_min={sigma_min_value} and sigma_max={sigma_max_value}."
        )
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"sigma_max_cap must be positive and finite, got {sigma_max_cap}.")
    if sigma_max_value > cap:
        raise ValueError(f"sigma_max must be <= sigma_max_cap={cap}, got {sigma_max_value}.")
    log_sigma_min = float(np.log(sigma_min_value))
    denominator = float(np.log(cap) - log_sigma_min)
    if denominator <= 0.0:
        raise ValueError(
            f"sigma_min must be smaller than sigma_max_cap={cap}, got {sigma_min_value}."
        )
    sigma_max_frac = float((np.log(sigma_max_value) - log_sigma_min) / denominator)
    return log_sigma_min, sigma_max_frac


def additive_power_obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    log_sigma_min: float,
    sigma_max_frac: float,
    gamma: float,
    sigma_max_cap: float,
) -> np.ndarray:
    """Return additive-power observation-noise variance for all task nodes."""
    fixation_node = validate_fixation_node(fixation_node)
    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), "
            f"got {dist_array.shape}."
        )
    dmax = float(np.max(dist_array))
    if not np.isfinite(dmax) or dmax <= 0.0:
        raise ValueError(f"dist_matrix must contain a positive finite maximum distance, got {dmax}.")
    gamma_value = float(gamma)
    if not np.isfinite(gamma_value) or gamma_value <= 0.0:
        raise ValueError(f"gamma must be positive and finite, got {gamma}.")

    sigma_min, sigma_max = sigma_min_max_from_log_fraction(
        log_sigma_min,
        sigma_max_frac,
        sigma_max_cap,
    )
    distance_ratio = np.asarray(dist_array[fixation_node, 1:15], dtype=np.float64) / dmax
    sigma_obs = sigma_min + (sigma_max - sigma_min) * np.power(
        distance_ratio,
        gamma_value,
        dtype=np.float64,
    )
    return np.clip(np.square(sigma_obs, dtype=np.float64), 1e-16, None)


def obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    eta_obs: float,
    lambda_frac_obs: float,
    sigma_max_cap: float = SIGMA_MAX_CAP,
) -> np.ndarray:
    """计算一次 fixation 对所有 14 个任务节点产生的观测噪声方差。

    参数:
        fixation_node:
            当前注视位置。允许 ``0`` 表示中心白点 O（只用于初始化），
            也允许 ``1..14`` 表示实际任务节点。
        dist_matrix:
            ``build_geometry()`` 生成的 ``(15, 15)`` 欧式距离矩阵。
            行列 ``0`` 是中心点 O，行列 ``1..14`` 对应任务节点。
        eta_obs:
            距离为 0 时观测标准差的对数，即 ``log(sigma0)``。
        lambda_frac_obs:
            endpoint 斜率在可用范围中的比例，必须在 ``[0, 1]``。
        sigma_max_cap:
            最大距离处观测标准差的硬上界。

    返回:
        ``ndarray(14,)``，第 j 个元素是对任务节点 j+1 的观测噪声方差。

    说明:
        这里返回的是方差而不是标准差，因为后续贝叶斯更新直接在方差
        精度空间中计算。指数项会按 ``EXP_CLIP`` 裁剪以避免 overflow。
    """
    fixation_node = validate_fixation_node(fixation_node)
    dist_array = np.asarray(dist_matrix, dtype=np.float64)
    if dist_array.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(f"dist_matrix must have shape ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM}), got {dist_array.shape}.")
    dmax = float(np.max(dist_array))
    if not np.isfinite(dmax) or dmax <= 0.0:
        raise ValueError(f"dist_matrix must contain a positive finite maximum distance, got {dmax}.")

    # 只取 1..14 这些任务节点到当前注视点的距离；中心点 O 不进入 trial belief。
    d_ratio = np.asarray(dist_array[fixation_node, 1:15], dtype=np.float64) / dmax
    lambda_obs = endpoint_lambda(eta_obs, lambda_frac_obs, sigma_max_cap)
    log_sigma = float(eta_obs) + lambda_obs * d_ratio
    noise_sq = np.exp(np.clip(2.0 * log_sigma, a_min=None, a_max=EXP_CLIP))
    # 后续会取 1 / noise_sq，因此保持严格正数下界。
    return np.clip(noise_sq, 1e-16, None)


def observation_rng_for_trial(base_seed: int, trial_id: int) -> np.random.Generator:
    """为单个 trial 构造 deterministic RNG，用作 common random numbers。

    ``sampled_mean`` 会把随机观测噪声折叠进固定的伪随机样本中。优化器在不同
    参数点上反复调用目标函数时，同一个 ``(base_seed, trial_id)`` 会得到同一串
    标准正态样本；变化的只是这些样本被当前 endpoint 噪声参数缩放后的幅度。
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
    eta_obs: float,
    lambda_frac_obs: float,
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
    noise_sq = obs_noise_sq(fixation_node, dist_matrix, eta_obs, lambda_frac_obs)
    return sampled_mean_observation_from_noise_sq(
        node_rewards,
        noise_sq,
        samples,
        rng,
    )


def sampled_mean_observation_from_noise_sq(
    node_rewards: np.ndarray,
    noise_sq: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a sampled-mean observation from precomputed noise variances."""
    samples = int(n_samples)
    if samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {samples}.")
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    variance = as_float64_vector(noise_sq, NODE_COUNT, "noise_sq")
    if np.any(variance <= 0.0):
        raise ValueError("noise_sq must contain strictly positive values.")
    noise_std = np.sqrt(variance, dtype=np.float64)
    noise = rng.normal(loc=0.0, scale=1.0, size=NODE_COUNT).astype(np.float64)
    return rewards + noise_std * noise / np.sqrt(float(samples))


def bayesian_update(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    eta_obs: float,
    lambda_frac_obs: float,
    observation_samples: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """执行一次由 fixation 触发的全局高斯贝叶斯更新。

    输入的 ``mu`` 和 ``sigma`` 是节点层当前 belief，shape 均为 ``(14,)``。
    每次更新会同时作用到所有 14 个节点，只是每个节点的观测噪声不同：

        sigma_eff^2 = sigma_obs^2 / M
        sigma_new^2 = 1 / (1 / sigma_old^2 + 1 / sigma_eff^2)
        mu_new      = sigma_new^2 * (mu_old / sigma_old^2 + reward / sigma_eff^2)

    ``observation_samples=M`` 表示传入的观测是 M 次独立 noisy observation
    的均值，因此其有效观测方差为单次观测方差的 ``1/M``。默认 ``M=1``
    保持单次观测更新行为。

    返回:
        ``(mu_new, sigma_new)``，均为 ``float64`` 的 ``ndarray(14,)``。
    """
    noise_sq = obs_noise_sq(fixation_node, dist_matrix, eta_obs, lambda_frac_obs)
    return bayesian_update_from_noise_sq(
        mu,
        sigma,
        node_rewards,
        noise_sq,
        observation_samples=observation_samples,
    )


def bayesian_update_from_noise_sq(
    mu: np.ndarray,
    sigma: np.ndarray,
    observation: np.ndarray,
    noise_sq: np.ndarray,
    observation_samples: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one Gaussian belief update using precomputed observation variance."""
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    observation_array = as_float64_vector(observation, NODE_COUNT, "observation")
    variance = as_float64_vector(noise_sq, NODE_COUNT, "noise_sq")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")
    if np.any(variance <= 0.0):
        raise ValueError("noise_sq must contain strictly positive values.")
    samples = int(observation_samples)
    if samples < 1:
        raise ValueError(f"observation_samples must be >= 1, got {observation_samples}.")

    effective_noise_sq = np.clip(variance / float(samples), 1e-16, None)
    # 对外 sigma 表示标准差；贝叶斯更新在方差/精度空间中计算。
    prior_sq = np.clip(np.square(sigma_array, dtype=np.float64), 1e-16, None)
    sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / effective_noise_sq)
    mu_new = sigma_sq_new * (
        mu_array / prior_sq + observation_array / effective_noise_sq
    )
    sigma_new = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))
    return mu_new.astype(np.float64), sigma_new.astype(np.float64)


def forget_unfixated_beliefs(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    mu_prior: float,
    sigma_prior: float,
    retention: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Forget evidence at every node except the currently fixated node.

    Forgetting interpolates natural Gaussian parameters (precision and
    precision-weighted mean) toward the trial prior.  The fixated node is
    returned exactly as updated by the observation.
    """
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    fixation = validate_fixation_node(fixation_node)
    if fixation == 0:
        raise ValueError("forgetting requires a real fixation node in [1, 14].")
    prior_mu = float(mu_prior)
    prior_sigma = float(sigma_prior)
    retention_value = float(retention)
    if not np.isfinite(prior_mu):
        raise ValueError(f"mu_prior must be finite, got {mu_prior}.")
    if not np.isfinite(prior_sigma) or prior_sigma <= 0.0:
        raise ValueError(f"sigma_prior must be positive and finite, got {sigma_prior}.")
    if (
        not np.isfinite(retention_value)
        or retention_value < 0.0
        or retention_value > 1.0
    ):
        raise ValueError(f"retention must be in [0, 1], got {retention}.")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    # Preserve exact endpoint behavior for regression tests and model nesting.
    if retention_value == 1.0:
        return mu_array.copy(), sigma_array.copy()

    mu_new = mu_array.copy()
    sigma_new = sigma_array.copy()
    unfixated = np.ones(NODE_COUNT, dtype=bool)
    unfixated[fixation - 1] = False
    if retention_value == 0.0:
        mu_new[unfixated] = prior_mu
        sigma_new[unfixated] = prior_sigma
        return mu_new, sigma_new

    tau_prior = 1.0 / (prior_sigma * prior_sigma)
    h_prior = prior_mu * tau_prior
    sigma_sq = np.square(sigma_array[unfixated], dtype=np.float64)
    tau = 1.0 / sigma_sq
    h = mu_array[unfixated] * tau
    tau_new = tau_prior + retention_value * (tau - tau_prior)
    h_new = h_prior + retention_value * (h - h_prior)
    if np.any(~np.isfinite(tau_new)) or np.any(tau_new <= 0.0):
        raise ValueError("forgetting produced non-positive or non-finite precision.")
    mu_new[unfixated] = h_new / tau_new
    sigma_new[unfixated] = np.sqrt(1.0 / tau_new)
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
        trial_id = int(trial["trial_id"])
        if int(traj.get("trial_id", -1)) != trial_id:
            raise ValueError(
                "trial and belief trajectory IDs do not match: "
                f"{trial_id} != {traj.get('trial_id')!r}."
            )
        final_beliefs.append(
            {
                "trial_id": trial_id,
                "mu": np.asarray(traj["mu_traj"][-1], dtype=np.float64),
                "sigma": np.asarray(traj["sigma_traj"][-1], dtype=np.float64),
                "mu_path": np.asarray(traj["mu_path_traj"][-1], dtype=np.float64),
                "sigma_path": np.asarray(traj["sigma_path_traj"][-1], dtype=np.float64),
            }
        )
    return final_beliefs


__all__ = [
    "EXP_CLIP",
    "SIGMA0_MAX",
    "SIGMA0_MIN",
    "SIGMA_MAX_CAP",
    "additive_power_obs_noise_sq",
    "as_float64_vector",
    "bayesian_update",
    "bayesian_update_from_noise_sq",
    "compute_path_stats",
    "endpoint_lambda",
    "endpoint_sigma0_sigma_max",
    "extract_final_beliefs",
    "forget_unfixated_beliefs",
    "obs_noise_sq",
    "observation_rng_for_trial",
    "sampled_mean_observation",
    "sampled_mean_observation_from_noise_sq",
    "sigma_min_max_from_log_fraction",
    "sigma_min_max_to_log_fraction",
    "sigma0_sigma_max_to_eta_lambda_frac",
]
