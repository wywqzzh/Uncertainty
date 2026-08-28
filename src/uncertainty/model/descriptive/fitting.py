# -*- coding: utf-8 -*-
"""Descriptive model fitting and negative log-likelihoods."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from joblib import Parallel, delayed

from uncertainty.task import LEGAL_PATHS, NODE_COUNT, PATH_COUNT, as_fixation_list, normalize_path
from uncertainty.model.optimization import DEFAULT_PARALLEL_BACKEND, OPTIMIZER_CHOICES, _optimize_with_strategy
from uncertainty.model.primitives import (
    as_float64_vector,
    sigma_min_max_to_log_fraction,
)
from .generative import (
    compute_D_seq,
    focal_confidence_integration_rule,
    load_belief_trajs,
    run_trials_forward,
    save_belief_trajs,
)
from .params import (
    CHOICE_BOUNDS,
    DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES,
    DEFAULT_LOOKAHEAD_CONFIDENCE_SEED,
    DEFAULT_MODEL_SPEC,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    EXPLORE_BOUNDS_BASE,
    EXPLORE_FIXED_MU_PRIOR,
    LOG_EPS,
    STOP_BOUNDS,
    ZSCORE_EPS,
    add_observation_noise_derived_params,
    bias_flags_from_spec,
    exploration_optimizer_bounds,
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
# _EXPLORATION_PARAM_ORDER：内部统一参数数组的固定排列顺序
# _NORM_*：归一化模式的整数编码，传入 Numba 内核以避免字符串比较

EXPLORE_FIXED_PARAMS = {
    "mu_prior": EXPLORE_FIXED_MU_PRIOR,
}

_EXPLORATION_PARAM_ORDER = (
    "sigma_prior",
    "log_sigma_min_obs_init",
    "sigma_max_frac_obs_init",
    "log_sigma_min_obs_explore",
    "sigma_max_frac_obs_explore",
    "gamma_obs",
    "beta_v",
    "beta_u",
    "beta_q",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "retention",
    "beta_tree",
    "beta_v_path",
    "beta_u_path",
)

_NORM_RAW = 0
_NORM_STEPWISE_ZSCORE = 1
_OBS_EXPECTED = 0
_OBS_SAMPLED_MEAN = 1
_POLICY_DIRECT = 0
_POLICY_LOOKAHEAD_FOCAL = 1
_LOOKAHEAD_EXPECTED_REWARD = 0
_LOOKAHEAD_SIGMA_CONFIDENCE = 1

QMC_DIFF_CONFIDENCE_KERNEL_NAME = "qmc_diff_v1"
MARGIN_CONFIDENCE_KERNEL_NAME = "margin_v1"
CONFIDENCE_STATE_BATCH_SIZE = 64

# ── 归一化模式编码 ──────────────────────────────────────────────────────────
# 将字符串归一化模式映射为整数编码，供 Numba 内核使用。

def _normalization_code(normalization: str) -> int:
    """将归一化模式字符串转换为整数编码。"""
    mode = str(normalization).lower()
    if mode == "raw":
        return _NORM_RAW
    if mode == "stepwise_zscore":
        return _NORM_STEPWISE_ZSCORE
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def _observation_mode_code(observation_mode: str) -> int:
    """将观测模式字符串转换为整数编码，供 Numba 内核使用。"""
    mode = str(observation_mode).lower()
    if mode == "expected":
        return _OBS_EXPECTED
    if mode == "sampled_mean":
        return _OBS_SAMPLED_MEAN
    raise ValueError(f"Unknown observation_mode {observation_mode!r}.")


def _exploration_policy_code(policy: str) -> int:
    """Encode the exploration policy for the Numba kernel."""
    name = str(policy).lower()
    if name == "direct":
        return _POLICY_DIRECT
    if name == "lookahead_focal":
        return _POLICY_LOOKAHEAD_FOCAL
    raise ValueError(f"Unknown exploration policy {policy!r}.")


def _lookahead_objective_code(objective: str) -> int:
    """Encode the lookahead objective for the Numba kernel."""
    name = str(objective).lower()
    if name == "expected_reward":
        return _LOOKAHEAD_EXPECTED_REWARD
    if name == "sigma_confidence":
        return _LOOKAHEAD_SIGMA_CONFIDENCE
    raise ValueError(f"Unknown lookahead objective {objective!r}.")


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
def _obs_noise_sq_additive_power_numba(
    dist_to_nodes: np.ndarray,
    fixation_node: int,
    node_idx: int,
    log_sigma_min: float,
    sigma_max_frac: float,
    gamma: float,
    dmax: float,
    sigma_max_cap: float,
) -> float:
    log_sigma_max = log_sigma_min + sigma_max_frac * (
        np.log(sigma_max_cap) - log_sigma_min
    )
    sigma_min = np.exp(log_sigma_min)
    sigma_max = np.exp(log_sigma_max)
    distance_ratio = dist_to_nodes[fixation_node, node_idx] / dmax
    sigma_obs = sigma_min + (sigma_max - sigma_min) * distance_ratio ** gamma
    out = sigma_obs * sigma_obs
    if out < 1e-16:
        out = 1e-16
    return out


@njit(cache=True)
def _fill_expected_reward_lookahead_advantages_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise_sq_explore: np.ndarray,
    path_indices: np.ndarray,
    path_contains: np.ndarray,
    sigma_prior: float,
    retention: float,
    use_forgetting: bool,
    observation_mode_code: int,
    observation_samples: int,
    forgotten_mu: np.ndarray,
    forgotten_path_mu: np.ndarray,
    advantages: np.ndarray,
) -> None:
    """Fill exact expected-reward one-step lookahead advantages."""
    current_best = -1e300
    for path_idx in range(path_indices.shape[0]):
        path_value = 0.0
        for path_node_idx in range(path_indices.shape[1]):
            path_value += mu[path_indices[path_idx, path_node_idx]]
        if path_value > current_best:
            current_best = path_value

    if use_forgetting and retention < 1.0:
        tau_prior = 1.0 / (sigma_prior * sigma_prior)
        h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
        for node_idx in range(NODE_COUNT):
            if retention <= 0.0:
                forgotten_mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
            else:
                sigma_sq = max(sigma[node_idx] * sigma[node_idx], 1e-16)
                tau = 1.0 / sigma_sq
                h = mu[node_idx] * tau
                tau_new = tau_prior + retention * (tau - tau_prior)
                h_new = h_prior + retention * (h - h_prior)
                forgotten_mu[node_idx] = h_new / tau_new
    else:
        for node_idx in range(NODE_COUNT):
            forgotten_mu[node_idx] = mu[node_idx]

    for path_idx in range(path_indices.shape[0]):
        path_value = 0.0
        for path_node_idx in range(path_indices.shape[1]):
            path_value += forgotten_mu[path_indices[path_idx, path_node_idx]]
        forgotten_path_mu[path_idx] = path_value

    sqrt_two = math.sqrt(2.0)
    sqrt_two_pi = math.sqrt(2.0 * math.pi)
    for candidate_idx in range(NODE_COUNT):
        fixation_node = candidate_idx + 1
        obs_sq = max(noise_sq_explore[fixation_node, candidate_idx], 1e-16)
        if observation_mode_code == _OBS_SAMPLED_MEAN:
            obs_sq = max(obs_sq / float(observation_samples), 1e-16)
        prior_sq = max(sigma[candidate_idx] * sigma[candidate_idx], 1e-16)
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
        posterior_mean_std = math.sqrt(max(prior_sq - posterior_sq, 0.0))

        containing_mean = -1e300
        excluding_value = -1e300
        candidate_delta = mu[candidate_idx] - forgotten_mu[candidate_idx]
        for path_idx in range(path_indices.shape[0]):
            if path_contains[candidate_idx, path_idx]:
                path_value = forgotten_path_mu[path_idx] + candidate_delta
                if path_value > containing_mean:
                    containing_mean = path_value
            elif forgotten_path_mu[path_idx] > excluding_value:
                excluding_value = forgotten_path_mu[path_idx]

        if posterior_mean_std <= ZSCORE_EPS:
            q_value = max(excluding_value, containing_mean)
        else:
            z_value = (containing_mean - excluding_value) / posterior_mean_std
            cdf = 0.5 * (1.0 + math.erf(z_value / sqrt_two))
            pdf = math.exp(-0.5 * z_value * z_value) / sqrt_two_pi
            q_value = (
                excluding_value
                + (containing_mean - excluding_value) * cdf
                + posterior_mean_std * pdf
            )
        advantages[candidate_idx] = q_value - current_best


@njit(cache=True)
def _cholesky_small_psd_numba(matrix: np.ndarray, chol: np.ndarray) -> None:
    """Small lower Cholesky with deterministic jitter for QMC differences."""
    n = matrix.shape[0]
    scale = 1.0
    for idx in range(n):
        if matrix[idx, idx] > scale:
            scale = matrix[idx, idx]
    jitter = 1e-12 * scale
    floor = 1e-14 * scale
    for row in range(n):
        for col in range(n):
            chol[row, col] = 0.0
    for row in range(n):
        for col in range(row + 1):
            value = matrix[row, col]
            if row == col:
                value += jitter
            for inner in range(col):
                value -= chol[row, inner] * chol[col, inner]
            if row == col:
                if value < floor:
                    value = floor
                chol[row, col] = math.sqrt(value)
            else:
                if chol[col, col] <= 0.0:
                    chol[row, col] = 0.0
                else:
                    chol[row, col] = value / chol[col, col]


@njit(cache=True)
def _fill_qmc_diff_moments_numba(
    mu: np.ndarray,
    sigma_sq: np.ndarray,
    diff_node_weights: np.ndarray,
    diff_mean: np.ndarray,
    diff_cov: np.ndarray,
) -> None:
    """Fill path-difference mean and covariance from independent node moments."""
    diff_dim = diff_node_weights.shape[0]
    for row in range(diff_dim):
        mean_value = 0.0
        for node_idx in range(NODE_COUNT):
            mean_value += diff_node_weights[row, node_idx] * mu[node_idx]
        diff_mean[row] = mean_value
        for col in range(diff_dim):
            cov_value = 0.0
            for node_idx in range(NODE_COUNT):
                cov_value += (
                    diff_node_weights[row, node_idx]
                    * diff_node_weights[col, node_idx]
                    * sigma_sq[node_idx]
                )
            diff_cov[row, col] = cov_value


@njit(cache=True)
def _qmc_diff_confidence_from_diff_moments_numba(
    diff_mean: np.ndarray,
    diff_cov: np.ndarray,
    standard_normal: np.ndarray,
    chol: np.ndarray,
    path_counts: np.ndarray,
) -> float:
    """Return max winner frequency from 7-D path-difference moments."""
    diff_dim = diff_mean.shape[0]
    _cholesky_small_psd_numba(diff_cov, chol)
    for path_idx in range(PATH_COUNT):
        path_counts[path_idx] = 0

    for sample_idx in range(standard_normal.shape[0]):
        best_idx = 0
        best_value = -1e300
        for row in range(diff_dim):
            value = diff_mean[row]
            for col in range(row + 1):
                value += chol[row, col] * standard_normal[sample_idx, col]
            if value > best_value:
                best_value = value
                best_idx = row
        if 0.0 > best_value:
            best_idx = PATH_COUNT - 1
        path_counts[best_idx] += 1

    largest_count = 0
    for path_idx in range(PATH_COUNT):
        if path_counts[path_idx] > largest_count:
            largest_count = path_counts[path_idx]
    return float(largest_count) / float(standard_normal.shape[0])


@njit(cache=True)
def _qmc_diff_confidence_from_node_belief_numba(
    mu: np.ndarray,
    sigma_sq: np.ndarray,
    diff_node_weights: np.ndarray,
    standard_normal: np.ndarray,
    diff_mean: np.ndarray,
    diff_cov: np.ndarray,
    chol: np.ndarray,
    path_counts: np.ndarray,
) -> float:
    """Return max winner frequency for path differences from node moments."""
    _fill_qmc_diff_moments_numba(mu, sigma_sq, diff_node_weights, diff_mean, diff_cov)
    return _qmc_diff_confidence_from_diff_moments_numba(
        diff_mean,
        diff_cov,
        standard_normal,
        chol,
        path_counts,
    )


@njit(cache=True)
def _fill_sigma_confidence_qmc_diff_advantages_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise_sq_explore: np.ndarray,
    diff_node_weights: np.ndarray,
    sigma_prior: float,
    retention: float,
    use_forgetting: bool,
    observation_mode_code: int,
    observation_samples: int,
    standard_normal: np.ndarray,
    original_sigma_sq: np.ndarray,
    forgotten_mu: np.ndarray,
    forgotten_sigma_sq: np.ndarray,
    forgotten_diff_mean: np.ndarray,
    forgotten_diff_cov: np.ndarray,
    candidate_diff_mean: np.ndarray,
    candidate_diff_cov: np.ndarray,
    chol: np.ndarray,
    path_counts: np.ndarray,
    advantages: np.ndarray,
) -> None:
    """Fill 14 sigma-confidence QMC-diff advantages for one belief."""
    for node_idx in range(NODE_COUNT):
        original_sigma_sq[node_idx] = max(sigma[node_idx] * sigma[node_idx], 1e-16)
    baseline = _qmc_diff_confidence_from_node_belief_numba(
        mu,
        original_sigma_sq,
        diff_node_weights,
        standard_normal,
        candidate_diff_mean,
        candidate_diff_cov,
        chol,
        path_counts,
    )

    tau_prior = 1.0 / (sigma_prior * sigma_prior)
    h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
    for node_idx in range(NODE_COUNT):
        if not use_forgetting or retention >= 1.0:
            forgotten_mu[node_idx] = mu[node_idx]
            forgotten_sigma_sq[node_idx] = original_sigma_sq[node_idx]
        elif retention <= 0.0:
            forgotten_mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
            forgotten_sigma_sq[node_idx] = sigma_prior * sigma_prior
        else:
            tau = 1.0 / original_sigma_sq[node_idx]
            h = mu[node_idx] * tau
            tau_new = tau_prior + retention * (tau - tau_prior)
            h_new = h_prior + retention * (h - h_prior)
            forgotten_mu[node_idx] = h_new / tau_new
            forgotten_sigma_sq[node_idx] = 1.0 / tau_new

    _fill_qmc_diff_moments_numba(
        forgotten_mu,
        forgotten_sigma_sq,
        diff_node_weights,
        forgotten_diff_mean,
        forgotten_diff_cov,
    )

    diff_dim = diff_node_weights.shape[0]
    for candidate_idx in range(NODE_COUNT):
        fixation_node = candidate_idx + 1
        obs_sq = max(noise_sq_explore[fixation_node, candidate_idx], 1e-16)
        if observation_mode_code == _OBS_SAMPLED_MEAN:
            obs_sq = max(obs_sq / float(observation_samples), 1e-16)
        prior_sq = original_sigma_sq[candidate_idx]
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
        delta_mu = mu[candidate_idx] - forgotten_mu[candidate_idx]
        delta_sigma_sq = max(posterior_sq, 1e-16) - forgotten_sigma_sq[candidate_idx]
        for row in range(diff_dim):
            row_weight = diff_node_weights[row, candidate_idx]
            candidate_diff_mean[row] = forgotten_diff_mean[row] + row_weight * delta_mu
            for col in range(diff_dim):
                candidate_diff_cov[row, col] = (
                    forgotten_diff_cov[row, col]
                    + row_weight * diff_node_weights[col, candidate_idx] * delta_sigma_sq
                )
        q_value = _qmc_diff_confidence_from_diff_moments_numba(
            candidate_diff_mean,
            candidate_diff_cov,
            standard_normal,
            chol,
            path_counts,
        )
        advantages[candidate_idx] = q_value - baseline


@njit(cache=True)
def _margin_path_confidence_numba(
    mu: np.ndarray,
    sigma_sq: np.ndarray,
    path_indices: np.ndarray,
    beta_v_path: float,
    beta_u_path: float,
) -> float:
    """Return max softmax probability over weighted path value-risk scores."""
    scores = np.empty(PATH_COUNT, dtype=np.float64)
    max_score = -1e300
    for path_idx in range(PATH_COUNT):
        path_mu = 0.0
        path_var = 0.0
        for path_node_idx in range(path_indices.shape[1]):
            node_idx = path_indices[path_idx, path_node_idx]
            path_mu += mu[node_idx]
            path_var += sigma_sq[node_idx]
        path_sigma = math.sqrt(max(path_var, 1e-16))
        score = beta_v_path * path_mu - beta_u_path * path_sigma
        scores[path_idx] = score
        if score > max_score:
            max_score = score

    sum_exp = 0.0
    for path_idx in range(PATH_COUNT):
        sum_exp += math.exp(scores[path_idx] - max_score)
    return 1.0 / sum_exp


@njit(cache=True)
def _fill_sigma_confidence_margin_advantages_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise_sq_explore: np.ndarray,
    path_indices: np.ndarray,
    sigma_prior: float,
    retention: float,
    use_forgetting: bool,
    observation_mode_code: int,
    observation_samples: int,
    original_sigma_sq: np.ndarray,
    temporary_mu: np.ndarray,
    temporary_sigma_sq: np.ndarray,
    advantages: np.ndarray,
    beta_v_path: float,
    beta_u_path: float,
) -> None:
    """Fill sigma-confidence advantages using path margin confidence."""
    for node_idx in range(NODE_COUNT):
        original_sigma_sq[node_idx] = max(sigma[node_idx] * sigma[node_idx], 1e-16)
    baseline = _margin_path_confidence_numba(
        mu,
        original_sigma_sq,
        path_indices,
        beta_v_path,
        beta_u_path,
    )

    tau_prior = 1.0 / (sigma_prior * sigma_prior)
    h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
    for candidate_idx in range(NODE_COUNT):
        for node_idx in range(NODE_COUNT):
            if node_idx == candidate_idx or not use_forgetting or retention >= 1.0:
                temporary_mu[node_idx] = mu[node_idx]
                temporary_sigma_sq[node_idx] = original_sigma_sq[node_idx]
            elif retention <= 0.0:
                temporary_mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
                temporary_sigma_sq[node_idx] = sigma_prior * sigma_prior
            else:
                tau = 1.0 / original_sigma_sq[node_idx]
                h = mu[node_idx] * tau
                tau_new = tau_prior + retention * (tau - tau_prior)
                h_new = h_prior + retention * (h - h_prior)
                temporary_mu[node_idx] = h_new / tau_new
                temporary_sigma_sq[node_idx] = 1.0 / tau_new

        fixation_node = candidate_idx + 1
        obs_sq = max(noise_sq_explore[fixation_node, candidate_idx], 1e-16)
        if observation_mode_code == _OBS_SAMPLED_MEAN:
            obs_sq = max(obs_sq / float(observation_samples), 1e-16)
        prior_sq = original_sigma_sq[candidate_idx]
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
        temporary_mu[candidate_idx] = mu[candidate_idx]
        temporary_sigma_sq[candidate_idx] = max(posterior_sq, 1e-16)
        advantages[candidate_idx] = (
            _margin_path_confidence_numba(
                temporary_mu,
                temporary_sigma_sq,
                path_indices,
                beta_v_path,
                beta_u_path,
            )
            - baseline
        )


@njit(cache=True)
def _prepare_confidence_prediction_states_numba(
    full: np.ndarray,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    active_mask: np.ndarray,
    target_index: np.ndarray,
    obs_z_init: np.ndarray,
    obs_z_explore: np.ndarray,
    dist_to_nodes: np.ndarray,
    dmax: float,
    sigma_max_cap: float,
    observation_mode_code: int,
    observation_samples: int,
    use_center_observation: bool,
    use_forgetting: bool,
    mu_states: np.ndarray,
    sigma_states: np.ndarray,
    current_fixations: np.ndarray,
    targets: np.ndarray,
    noise_sq_explore: np.ndarray,
) -> int:
    """Replay true fixations and store each pre-decision belief state."""
    sigma_prior = full[0]
    log_sigma_min_obs_init = full[1]
    sigma_max_frac_obs_init = full[2]
    log_sigma_min_obs_explore = full[3]
    sigma_max_frac_obs_explore = full[4]
    gamma_obs = full[5]
    retention = full[15]
    noise_sq_init = np.empty(NODE_COUNT, dtype=np.float64)
    for node_idx in range(NODE_COUNT):
        noise_sq_init[node_idx] = _obs_noise_sq_additive_power_numba(
            dist_to_nodes,
            0,
            node_idx,
            log_sigma_min_obs_init,
            sigma_max_frac_obs_init,
            gamma_obs,
            dmax,
            sigma_max_cap,
        )
    for fixation_idx in range(dist_to_nodes.shape[0]):
        for node_idx in range(NODE_COUNT):
            noise_sq_explore[fixation_idx, node_idx] = (
                _obs_noise_sq_additive_power_numba(
                    dist_to_nodes,
                    fixation_idx,
                    node_idx,
                    log_sigma_min_obs_explore,
                    sigma_max_frac_obs_explore,
                    gamma_obs,
                    dmax,
                    sigma_max_cap,
                )
            )

    mu = np.empty(NODE_COUNT, dtype=np.float64)
    sigma = np.empty(NODE_COUNT, dtype=np.float64)
    state_idx = 0
    n_trials, t_max = fix_padded.shape
    for trial_idx in range(n_trials):
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
            sigma[node_idx] = sigma_prior
        if use_center_observation:
            for node_idx in range(NODE_COUNT):
                prior_sq = sigma[node_idx] * sigma[node_idx]
                obs_sq = noise_sq_init[node_idx]
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += np.sqrt(obs_sq) * obs_z_init[trial_idx, node_idx]
                    obs_sq /= float(observation_samples)
                    if obs_sq < 1e-16:
                        obs_sq = 1e-16
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[node_idx] = sigma_sq_new * (
                    mu[node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))

        current_fixation = 0
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue
            if True:
                for node_idx in range(NODE_COUNT):
                    mu_states[state_idx, node_idx] = mu[node_idx]
                    sigma_states[state_idx, node_idx] = sigma[node_idx]
                current_fixations[state_idx] = current_fixation
                targets[state_idx] = target_index[trial_idx, step_idx]
                state_idx += 1

            fixation_node = fix_padded[trial_idx, step_idx]
            for node_idx in range(NODE_COUNT):
                prior_sq = max(sigma[node_idx] * sigma[node_idx], 1e-16)
                obs_sq = max(noise_sq_explore[fixation_node, node_idx], 1e-16)
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += (
                        np.sqrt(obs_sq)
                        * obs_z_explore[trial_idx, step_idx, node_idx]
                    )
                    obs_sq /= float(observation_samples)
                    obs_sq = max(obs_sq, 1e-16)
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[node_idx] = sigma_sq_new * (
                    mu[node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))
            if use_forgetting and retention < 1.0:
                tau_prior = 1.0 / (sigma_prior * sigma_prior)
                h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
                fixated_idx = fixation_node - 1
                for node_idx in range(NODE_COUNT):
                    if node_idx == fixated_idx:
                        continue
                    if retention <= 0.0:
                        mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
                        sigma[node_idx] = sigma_prior
                    else:
                        sigma_sq = sigma[node_idx] * sigma[node_idx]
                        tau = 1.0 / sigma_sq
                        h = mu[node_idx] * tau
                        tau_new = tau_prior + retention * (tau - tau_prior)
                        h_new = h_prior + retention * (h - h_prior)
                        mu[node_idx] = h_new / tau_new
                        sigma[node_idx] = np.sqrt(1.0 / tau_new)
            current_fixation = fixation_node
    return state_idx


# ═══════════════════════════════════════════════════════════════════════════════
# Exploration 阶段 Numba 内核
# ═══════════════════════════════════════════════════════════════════════════════
# 该内核在单个 Numba 编译函数内完成 exploration 阶段全部计算：
#   1. 使用固定先验对每个 trial 的 14 个节点初始化 belief(mu, sigma)
#   2. 按 initialization_mode 决定是否用中心观测做初始贝叶斯更新
#   3. 按时间步遍历注视序列，在每个步长：
#      a. 记录当前 belief 特征(mu, sigma)和距离特征(dist)
#      b. 用注视节点处的观测噪声进行贝叶斯更新
#   4. 对特征进行归一化（raw / stepwise_zscore）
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
    sigma_max_cap: float,
    path_indices: np.ndarray,
    side_left_mask: np.ndarray,
    class_index: np.ndarray,
    signed_tree_distance: np.ndarray,
    normalization_code: int,
    observation_mode_code: int,
    observation_samples: int,
    exploration_policy_code: int,
    lookahead_objective_code: int,
    use_center_observation: bool,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
    use_tree: bool,
    use_distance: bool,
    use_forgetting: bool,
) -> float:
    """Memory-efficient exploration NLL with trial-local belief state."""
    sigma_prior = full[0]
    log_sigma_min_obs_init = full[1]
    sigma_max_frac_obs_init = full[2]
    log_sigma_min_obs_explore = full[3]
    sigma_max_frac_obs_explore = full[4]
    gamma_obs = full[5]
    beta_v = full[6]
    beta_u = full[7]
    beta_q = full[8]
    beta_d = full[9]
    beta_side = full[10]
    beta_switch = full[11]
    beta_class1 = full[12]
    beta_class2 = full[13]
    beta_class3 = full[14]
    retention = full[15]
    beta_tree = full[16]
    beta_v_path = full[17]
    beta_u_path = full[18]

    n_trials, t_max = fix_padded.shape
    noise_sq_init = np.empty(NODE_COUNT, dtype=np.float64)
    noise_sq_explore = np.empty(
        (dist_to_nodes.shape[0], NODE_COUNT),
        dtype=np.float64,
    )
    for node_idx in range(NODE_COUNT):
        noise_sq_init[node_idx] = _obs_noise_sq_additive_power_numba(
            dist_to_nodes,
            0,
            node_idx,
            log_sigma_min_obs_init,
            sigma_max_frac_obs_init,
            gamma_obs,
            dmax,
            sigma_max_cap,
        )
    for fixation_idx in range(dist_to_nodes.shape[0]):
        for node_idx in range(NODE_COUNT):
            noise_sq_explore[fixation_idx, node_idx] = (
                _obs_noise_sq_additive_power_numba(
                    dist_to_nodes,
                    fixation_idx,
                    node_idx,
                    log_sigma_min_obs_explore,
                    sigma_max_frac_obs_explore,
                    gamma_obs,
                    dmax,
                    sigma_max_cap,
                )
            )

    mu = np.empty(NODE_COUNT, dtype=np.float64)
    sigma = np.empty(NODE_COUNT, dtype=np.float64)
    logits = np.empty(NODE_COUNT, dtype=np.float64)
    advantages = np.empty(NODE_COUNT, dtype=np.float64)
    path_contains = np.zeros((NODE_COUNT, path_indices.shape[0]), dtype=np.bool_)
    for path_idx in range(path_indices.shape[0]):
        for path_node_idx in range(path_indices.shape[1]):
            path_contains[path_indices[path_idx, path_node_idx], path_idx] = True
    forgotten_mu = np.empty(NODE_COUNT, dtype=np.float64)
    forgotten_path_mu = np.empty(path_indices.shape[0], dtype=np.float64)
    negll = 0.0

    for trial_idx in range(n_trials):
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
            sigma[node_idx] = sigma_prior

        if use_center_observation:
            for node_idx in range(NODE_COUNT):
                prior_sq = sigma[node_idx] * sigma[node_idx]
                obs_sq = noise_sq_init[node_idx]
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += np.sqrt(obs_sq) * obs_z_init[trial_idx, node_idx]
                    obs_sq /= float(observation_samples)
                    if obs_sq < 1e-16:
                        obs_sq = 1e-16
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[node_idx] = sigma_sq_new * (
                    mu[node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))

        current_fixation = 0
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue

            if True:
                mu_mean = 0.0
                mu_std = 0.0
                sigma_mean = 0.0
                sigma_std = 0.0
                advantage_mean = 0.0
                advantage_std = 0.0
                dist_mean = 0.0
                dist_std = 0.0
                if exploration_policy_code == _POLICY_LOOKAHEAD_FOCAL:
                    if lookahead_objective_code != _LOOKAHEAD_EXPECTED_REWARD:
                        return np.inf
                    _fill_expected_reward_lookahead_advantages_numba(
                        mu,
                        sigma,
                        noise_sq_explore,
                        path_indices,
                        path_contains,
                        sigma_prior,
                        retention,
                        use_forgetting,
                        observation_mode_code,
                        observation_samples,
                        forgotten_mu,
                        forgotten_path_mu,
                        advantages,
                    )
                if normalization_code == _NORM_STEPWISE_ZSCORE:
                    if exploration_policy_code == _POLICY_LOOKAHEAD_FOCAL:
                        advantage_mean, advantage_std = _compute_mean_std_1d_numba(
                            advantages
                        )
                    else:
                        mu_mean, mu_std = _compute_mean_std_1d_numba(mu)
                        sigma_mean, sigma_std = _compute_mean_std_1d_numba(sigma)
                    dist_mean, dist_std = _compute_mean_std_1d_numba(
                        dist_to_nodes[current_fixation]
                    )
                elif use_distance:
                    for node_idx in range(NODE_COUNT):
                        dist_mean += dist_to_nodes[current_fixation, node_idx]
                    dist_mean /= float(NODE_COUNT)

                class_mean = 0.0
                if use_class:
                    class_mean = (
                        2.0 * beta_class1
                        + 4.0 * beta_class2
                        + 4.0 * beta_class3
                    ) / float(NODE_COUNT)

                for node_idx in range(NODE_COUNT):
                    if normalization_code == _NORM_RAW:
                        if use_distance:
                            dist_value = (
                                dist_to_nodes[current_fixation, node_idx] - dist_mean
                            )
                        else:
                            dist_value = 0.0
                        mu_value = mu[node_idx]
                        sigma_value = sigma[node_idx]
                    else:
                        if mu_std <= ZSCORE_EPS:
                            mu_value = 0.0
                        else:
                            mu_value = (mu[node_idx] - mu_mean) / mu_std
                        if sigma_std <= ZSCORE_EPS:
                            sigma_value = 0.0
                        else:
                            sigma_value = (sigma[node_idx] - sigma_mean) / sigma_std
                        if not use_distance or dist_std <= ZSCORE_EPS:
                            dist_value = 0.0
                        else:
                            dist_value = (
                                dist_to_nodes[current_fixation, node_idx] - dist_mean
                            ) / dist_std

                    if exploration_policy_code == _POLICY_LOOKAHEAD_FOCAL:
                        if normalization_code == _NORM_STEPWISE_ZSCORE:
                            if advantage_std <= ZSCORE_EPS:
                                advantage_value = 0.0
                            else:
                                advantage_value = (
                                    advantages[node_idx] - advantage_mean
                                ) / advantage_std
                        else:
                            advantage_value = advantages[node_idx]
                        logit = beta_q * advantage_value - beta_d * dist_value
                    else:
                        logit = (
                            beta_v * mu_value
                            + beta_u * sigma_value
                            - beta_d * dist_value
                        )
                    if use_side:
                        logit += beta_side * (side_left_mask[node_idx] - 0.5)
                    if use_switch and current_fixation != 0:
                        current_left = side_left_mask[current_fixation - 1]
                        switch_value = -0.5
                        if side_left_mask[node_idx] != current_left:
                            switch_value = 0.5
                        logit += beta_switch * switch_value
                    if use_class:
                        if class_index[node_idx] == 0:
                            logit += beta_class1
                        elif class_index[node_idx] == 1:
                            logit += beta_class2
                        elif class_index[node_idx] == 2:
                            logit += beta_class3
                        logit -= class_mean
                    if use_tree:
                        logit += beta_tree * signed_tree_distance[
                            current_fixation, node_idx
                        ]
                    logits[node_idx] = logit

                max_logit = logits[0]
                for node_idx in range(1, NODE_COUNT):
                    if logits[node_idx] > max_logit:
                        max_logit = logits[node_idx]
                sum_exp = 0.0
                for node_idx in range(NODE_COUNT):
                    sum_exp += np.exp(logits[node_idx] - max_logit)
                negll += (
                    np.log(sum_exp)
                    + max_logit
                    - logits[target_index[trial_idx, step_idx]]
                )

            fixation_node = fix_padded[trial_idx, step_idx]
            for node_idx in range(NODE_COUNT):
                prior_sq = sigma[node_idx] * sigma[node_idx]
                obs_sq = noise_sq_explore[fixation_node, node_idx]
                if prior_sq < 1e-16:
                    prior_sq = 1e-16
                if obs_sq < 1e-16:
                    obs_sq = 1e-16
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += (
                        np.sqrt(obs_sq)
                        * obs_z_explore[trial_idx, step_idx, node_idx]
                    )
                    obs_sq /= float(observation_samples)
                    if obs_sq < 1e-16:
                        obs_sq = 1e-16
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[node_idx] = sigma_sq_new * (
                    mu[node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))
            if use_forgetting and retention < 1.0:
                tau_prior = 1.0 / (sigma_prior * sigma_prior)
                h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
                fixated_idx = fixation_node - 1
                for node_idx in range(NODE_COUNT):
                    if node_idx == fixated_idx:
                        continue
                    if retention <= 0.0:
                        mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
                        sigma[node_idx] = sigma_prior
                    else:
                        sigma_sq = sigma[node_idx] * sigma[node_idx]
                        tau = 1.0 / sigma_sq
                        h = mu[node_idx] * tau
                        tau_new = tau_prior + retention * (tau - tau_prior)
                        h_new = h_prior + retention * (h - h_prior)
                        mu[node_idx] = h_new / tau_new
                        sigma[node_idx] = np.sqrt(1.0 / tau_new)
            current_fixation = fixation_node

    return negll


@njit(cache=True)
def _negll_sigma_confidence_qmc_numba_kernel(
    full: np.ndarray,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    active_mask: np.ndarray,
    target_index: np.ndarray,
    obs_z_init: np.ndarray,
    obs_z_explore: np.ndarray,
    dist_to_nodes: np.ndarray,
    dmax: float,
    sigma_max_cap: float,
    side_left_mask: np.ndarray,
    class_index: np.ndarray,
    signed_tree_distance: np.ndarray,
    path_indices: np.ndarray,
    standard_normal: np.ndarray,
    normalization_code: int,
    observation_mode_code: int,
    observation_samples: int,
    use_center_observation: bool,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
    use_tree: bool,
    use_distance: bool,
    use_forgetting: bool,
) -> float:
    """Trial-local sigma-confidence lookahead NLL without Python batch dispatch."""
    sigma_prior = full[0]
    log_sigma_min_obs_init = full[1]
    sigma_max_frac_obs_init = full[2]
    log_sigma_min_obs_explore = full[3]
    sigma_max_frac_obs_explore = full[4]
    gamma_obs = full[5]
    beta_q = full[8]
    beta_d = full[9]
    beta_side = full[10]
    beta_switch = full[11]
    beta_class1 = full[12]
    beta_class2 = full[13]
    beta_class3 = full[14]
    retention = full[15]
    beta_tree = full[16]
    beta_v_path = full[17]
    beta_u_path = full[18]

    noise_sq_init = np.empty(NODE_COUNT, dtype=np.float64)
    noise_sq_explore = np.empty(
        (dist_to_nodes.shape[0], NODE_COUNT),
        dtype=np.float64,
    )
    for node_idx in range(NODE_COUNT):
        noise_sq_init[node_idx] = _obs_noise_sq_additive_power_numba(
            dist_to_nodes,
            0,
            node_idx,
            log_sigma_min_obs_init,
            sigma_max_frac_obs_init,
            gamma_obs,
            dmax,
            sigma_max_cap,
        )
    for fixation_idx in range(dist_to_nodes.shape[0]):
        for node_idx in range(NODE_COUNT):
            noise_sq_explore[fixation_idx, node_idx] = (
                _obs_noise_sq_additive_power_numba(
                    dist_to_nodes,
                    fixation_idx,
                    node_idx,
                    log_sigma_min_obs_explore,
                    sigma_max_frac_obs_explore,
                    gamma_obs,
                    dmax,
                    sigma_max_cap,
                )
            )

    mu = np.empty(NODE_COUNT, dtype=np.float64)
    sigma = np.empty(NODE_COUNT, dtype=np.float64)
    logits = np.empty(NODE_COUNT, dtype=np.float64)
    advantages = np.empty(NODE_COUNT, dtype=np.float64)
    original_sigma_sq = np.empty(NODE_COUNT, dtype=np.float64)
    temporary_mu = np.empty(NODE_COUNT, dtype=np.float64)
    temporary_sigma_sq = np.empty(NODE_COUNT, dtype=np.float64)

    n_trials, t_max = fix_padded.shape
    negll = 0.0
    class_mean = 0.0
    if use_class:
        class_mean = (
            2.0 * beta_class1
            + 4.0 * beta_class2
            + 4.0 * beta_class3
        ) / float(NODE_COUNT)

    for trial_idx in range(n_trials):
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
            sigma[node_idx] = sigma_prior

        if use_center_observation:
            for node_idx in range(NODE_COUNT):
                prior_sq = sigma[node_idx] * sigma[node_idx]
                obs_sq = noise_sq_init[node_idx]
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += np.sqrt(obs_sq) * obs_z_init[trial_idx, node_idx]
                    obs_sq /= float(observation_samples)
                    if obs_sq < 1e-16:
                        obs_sq = 1e-16
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[node_idx] = sigma_sq_new * (
                    mu[node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))

        current_fixation = 0
        for step_idx in range(t_max):
            if active_mask[trial_idx, step_idx]:
                _fill_sigma_confidence_margin_advantages_numba(
                    mu,
                    sigma,
                    noise_sq_explore,
                    path_indices,
                    sigma_prior,
                    retention,
                    use_forgetting,
                    observation_mode_code,
                    observation_samples,
                    original_sigma_sq,
                    temporary_mu,
                    temporary_sigma_sq,
                    advantages,
                    beta_v_path,
                    beta_u_path,
                )

                adv_mean = 0.0
                adv_std = 0.0
                dist_mean = 0.0
                dist_std = 0.0
                if normalization_code == _NORM_STEPWISE_ZSCORE:
                    adv_mean, adv_std = _compute_mean_std_1d_numba(advantages)
                    dist_mean, dist_std = _compute_mean_std_1d_numba(
                        dist_to_nodes[current_fixation]
                    )
                elif use_distance:
                    for node_idx in range(NODE_COUNT):
                        dist_mean += dist_to_nodes[current_fixation, node_idx]
                    dist_mean /= float(NODE_COUNT)

                for node_idx in range(NODE_COUNT):
                    if normalization_code == _NORM_STEPWISE_ZSCORE:
                        if adv_std <= ZSCORE_EPS:
                            advantage_value = 0.0
                        else:
                            advantage_value = (advantages[node_idx] - adv_mean) / adv_std
                        if (not use_distance) or dist_std <= ZSCORE_EPS:
                            dist_value = 0.0
                        else:
                            dist_value = (
                                dist_to_nodes[current_fixation, node_idx] - dist_mean
                            ) / dist_std
                    else:
                        advantage_value = advantages[node_idx]
                        if use_distance:
                            dist_value = (
                                dist_to_nodes[current_fixation, node_idx] - dist_mean
                            )
                        else:
                            dist_value = 0.0

                    logit = beta_q * advantage_value - beta_d * dist_value
                    if use_side:
                        logit += beta_side * (side_left_mask[node_idx] - 0.5)
                    if use_switch and current_fixation != 0:
                        current_left = side_left_mask[current_fixation - 1]
                        switch_value = -0.5
                        if side_left_mask[node_idx] != current_left:
                            switch_value = 0.5
                        logit += beta_switch * switch_value
                    if use_class:
                        if class_index[node_idx] == 0:
                            logit += beta_class1
                        elif class_index[node_idx] == 1:
                            logit += beta_class2
                        elif class_index[node_idx] == 2:
                            logit += beta_class3
                        logit -= class_mean
                    if use_tree:
                        logit += beta_tree * signed_tree_distance[
                            current_fixation, node_idx
                        ]
                    logits[node_idx] = logit

                max_logit = logits[0]
                for node_idx in range(1, NODE_COUNT):
                    if logits[node_idx] > max_logit:
                        max_logit = logits[node_idx]
                sum_exp = 0.0
                for node_idx in range(NODE_COUNT):
                    sum_exp += np.exp(logits[node_idx] - max_logit)
                negll += (
                    np.log(sum_exp)
                    + max_logit
                    - logits[target_index[trial_idx, step_idx]]
                )

            fixation_node = fix_padded[trial_idx, step_idx]
            if fixation_node == 0:
                continue
            for node_idx in range(NODE_COUNT):
                prior_sq = sigma[node_idx] * sigma[node_idx]
                obs_sq = noise_sq_explore[fixation_node, node_idx]
                if prior_sq < 1e-16:
                    prior_sq = 1e-16
                if obs_sq < 1e-16:
                    obs_sq = 1e-16
                obs_value = node_rewards[trial_idx, node_idx]
                if observation_mode_code == _OBS_SAMPLED_MEAN:
                    obs_value += (
                        np.sqrt(obs_sq)
                        * obs_z_explore[trial_idx, step_idx, node_idx]
                    )
                    obs_sq /= float(observation_samples)
                    if obs_sq < 1e-16:
                        obs_sq = 1e-16
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[node_idx] = sigma_sq_new * (
                    mu[node_idx] / prior_sq + obs_value / obs_sq
                )
                sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))
            if use_forgetting and retention < 1.0:
                tau_prior = 1.0 / (sigma_prior * sigma_prior)
                h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
                fixated_idx = fixation_node - 1
                for node_idx in range(NODE_COUNT):
                    if node_idx == fixated_idx:
                        continue
                    if retention <= 0.0:
                        mu[node_idx] = EXPLORE_FIXED_MU_PRIOR
                        sigma[node_idx] = sigma_prior
                    else:
                        sigma_sq = sigma[node_idx] * sigma[node_idx]
                        tau = 1.0 / sigma_sq
                        h = mu[node_idx] * tau
                        tau_new = tau_prior + retention * (tau - tau_prior)
                        h_new = h_prior + retention * (h - h_prior)
                        mu[node_idx] = h_new / tau_new
                        sigma[node_idx] = np.sqrt(1.0 / tau_new)
            current_fixation = fixation_node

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
        归一化模式编码（0=raw, 1=stepwise_zscore）。
    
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

    for trial_idx in range(n_trials):
        # ── 特征归一化 ────────────────────────────────────────────────────
        if normalization_code == _NORM_RAW:
            for path_idx in range(n_paths):
                mu_vec[path_idx] = final_mu_path[trial_idx, path_idx]
                sigma_vec[path_idx] = final_sigma_path[trial_idx, path_idx]
        else:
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
    
    将外部传入的 single-update 模型参数映射到
    _EXPLORATION_PARAM_ORDER 定义的完整参数向量。低层 Numba kernel 仍保留
    init/explore 两组槽位，因此这里把同一组观测参数填入两个阶段。
    
    Parameters
    ----------
    param_array : np.ndarray
        外部参数数组，长度取决于 model_spec 的 update_mode 和 enabled_biases。
    prepared : dict
        包含 "model_spec" 和 "param_keys" 的数据字典。
    
    Returns
    -------
    np.ndarray
        按 _EXPLORATION_PARAM_ORDER 排列的完整参数向量。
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
    params[1] = float(param_dict["log_sigma_min_obs"])
    params[2] = float(param_dict["sigma_max_frac_obs"])
    params[3] = params[1]
    params[4] = params[2]
    params[5] = float(
        param_dict["gamma_obs"]
        if spec.get("fixed_gamma_obs") is None
        else spec["fixed_gamma_obs"]
    )

    # 连续权重参数。两种 policy 使用互斥的 value 参数。
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        if spec.get("lookahead_objective") == "sigma_confidence":
            params[17] = float(param_dict["beta_v_path"])
            params[18] = float(param_dict["beta_u_path"])
        params[8] = float(param_dict["beta_q"])
    else:
        params[6] = float(param_dict["beta_v"])
        params[7] = float(
            param_dict["beta_u"]
            if spec.get("fixed_beta_u") is None
            else spec["fixed_beta_u"]
        )
    params[9] = float(param_dict.get("beta_d", 0.0))
    # 离散偏置参数（如果 model_spec 未启用则置零）
    params[10] = float(param_dict.get("beta_side", 0.0))
    params[11] = float(param_dict.get("beta_switch", 0.0))
    params[12] = float(param_dict.get("beta_class1", 0.0))
    params[13] = float(param_dict.get("beta_class2", 0.0))
    params[14] = float(param_dict.get("beta_class3", 0.0))
    params[15] = float(param_dict.get("retention", 1.0))
    params[16] = float(param_dict.get("beta_tree", 0.0))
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
    signed_tree_distance = np.asarray(geom["signed_tree_distance"], dtype=np.float64)
    if signed_tree_distance.shape != (NODE_COUNT + 1, NODE_COUNT):
        raise ValueError(
            "signed_tree_distance must have shape "
            f"({NODE_COUNT + 1}, {NODE_COUNT}), got {signed_tree_distance.shape}."
        )
    signed_tree_distance_centered = signed_tree_distance - np.mean(
        signed_tree_distance,
        axis=1,
        keepdims=True,
    )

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

    confidence_standard_normal = np.zeros((1, PATH_COUNT - 1), dtype=np.float64)
    confidence_kernel = (
        "margin"
        if (
            spec.get("exploration_policy", "direct") == "lookahead_focal"
            and spec.get("lookahead_objective", "sigma_confidence") == "sigma_confidence"
        )
        else "incremental"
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
        "signed_tree_distance": np.asarray(
            signed_tree_distance_centered,
            dtype=np.float64,
        ),
        "path_indices": path_indices,
        "confidence_standard_normal": np.asarray(
            confidence_standard_normal, dtype=np.float64
        ).copy(),
        "confidence_kernel": confidence_kernel,
        "confidence_state_batch_size": CONFIDENCE_STATE_BATCH_SIZE,
        "trial_ids": trial_ids,
        "n_exploration_predictions": int(
            sum(fixation_lengths)
        ),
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
    trial_ids = np.asarray(
        [int(traj["trial_id"]) for traj in belief_trajs],
        dtype=np.int64,
    )
    if np.unique(trial_ids).size != n_trials:
        raise ValueError("belief_trajs must contain unique trial_id values.")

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
        trial_id = int(trial["trial_id"])
        belief_trial_id = int(traj.get("trial_id", -1))
        if belief_trial_id != trial_id:
            raise ValueError(
                "trial and belief trajectory IDs do not match at index "
                f"{trial_idx}: {trial_id} != {traj.get('trial_id')!r}."
            )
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
        trial_ids[trial_idx] = trial_id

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

def _forgotten_belief_arrays(
    mu: np.ndarray,
    sigma: np.ndarray,
    sigma_prior: float,
    retention: float,
    use_forgetting: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the belief after forgetting every node; candidate nodes are replaced later."""
    if not use_forgetting or retention >= 1.0:
        return mu.copy(), sigma.copy()
    if retention <= 0.0:
        return (
            np.full_like(mu, EXPLORE_FIXED_MU_PRIOR, dtype=np.float64),
            np.full_like(sigma, sigma_prior, dtype=np.float64),
        )
    tau_prior = 1.0 / (float(sigma_prior) * float(sigma_prior))
    h_prior = EXPLORE_FIXED_MU_PRIOR * tau_prior
    tau = 1.0 / np.maximum(sigma * sigma, 1e-16)
    h = mu * tau
    tau_new = tau_prior + float(retention) * (tau - tau_prior)
    h_new = h_prior + float(retention) * (h - h_prior)
    return h_new / tau_new, np.sqrt(1.0 / tau_new)


def _cholesky_psd_batch(matrices: np.ndarray) -> np.ndarray:
    """Return a lower square-root for a batch of small PSD matrices."""
    mats = np.asarray(matrices, dtype=np.float64)
    if mats.ndim != 3 or mats.shape[1:] != (PATH_COUNT - 1, PATH_COUNT - 1):
        raise ValueError(
            f"matrices must have shape (B, {PATH_COUNT - 1}, {PATH_COUNT - 1})."
        )
    roots = np.empty_like(mats)
    eye = np.eye(PATH_COUNT - 1, dtype=np.float64)
    for row in range(mats.shape[0]):
        matrix = 0.5 * (mats[row] + mats[row].T)
        scale = max(1.0, float(np.max(np.diag(matrix))))
        try:
            roots[row] = np.linalg.cholesky(matrix + eye * (1e-12 * scale))
        except np.linalg.LinAlgError:
            eigvals, eigvecs = np.linalg.eigh(matrix)
            roots[row] = eigvecs @ np.diag(np.sqrt(np.maximum(eigvals, 0.0)))
    return roots


def _qmc_diff_confidence_batch_numpy(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    standard_normal: np.ndarray,
) -> np.ndarray:
    """Return max path winner frequency using 7-D difference QMC for a batch."""
    if sigma.shape != mu.shape or mu.ndim != 2 or mu.shape[1] != NODE_COUNT:
        raise ValueError("mu and sigma must have shape (B, 14).")
    paths = np.asarray(path_indices, dtype=np.int64)
    if paths.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {paths.shape}.")
    samples = np.asarray(standard_normal, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] < PATH_COUNT - 1:
        raise ValueError(
            "standard_normal must have shape (K, d) with d >= PATH_COUNT - 1."
        )
    incidence = np.zeros((PATH_COUNT, NODE_COUNT), dtype=np.float64)
    for path_idx, path in enumerate(paths):
        incidence[path_idx, path] = 1.0
    path_mean = np.asarray(mu, dtype=np.float64) @ incidence.T
    sigma_sq = np.square(np.asarray(sigma, dtype=np.float64), dtype=np.float64)
    path_cov = np.einsum("pk,bk,qk->bpq", incidence, sigma_sq, incidence, optimize=True)
    diff_mean = path_mean[:, : PATH_COUNT - 1] - path_mean[:, [PATH_COUNT - 1]]
    diff_cov = (
        path_cov[:, : PATH_COUNT - 1, : PATH_COUNT - 1]
        - path_cov[:, : PATH_COUNT - 1, PATH_COUNT - 1][:, :, None]
        - path_cov[:, PATH_COUNT - 1, : PATH_COUNT - 1][:, None, :]
        + path_cov[:, PATH_COUNT - 1, PATH_COUNT - 1][:, None, None]
    )
    roots = _cholesky_psd_batch(diff_cov)
    z = samples[:, : PATH_COUNT - 1]
    diff_samples = diff_mean[:, None, :] + np.einsum(
        "kd,bhd->bkh",
        z,
        roots,
        optimize=True,
    )
    values = np.concatenate(
        [
            diff_samples,
            np.zeros((diff_samples.shape[0], diff_samples.shape[1], 1), dtype=np.float64),
        ],
        axis=2,
    )
    winners = np.argmax(values, axis=2)
    confidence = np.zeros(winners.shape[0], dtype=np.float64)
    for path_idx in range(PATH_COUNT):
        confidence = np.maximum(
            confidence,
            np.mean(winners == path_idx, axis=1),
        )
    if not np.all(np.isfinite(confidence)):
        raise FloatingPointError("QMC difference confidence batch produced non-finite values.")
    return confidence


def _qmc_diff_node_contrast_matrix(path_indices: np.ndarray) -> np.ndarray:
    """Return B where path differences are D = B @ node_values."""
    paths = np.asarray(path_indices, dtype=np.int64)
    if paths.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {paths.shape}.")
    incidence = np.zeros((PATH_COUNT, NODE_COUNT), dtype=np.float64)
    for path_idx, path in enumerate(paths):
        incidence[path_idx, path] = 1.0
    return np.asarray(incidence[: PATH_COUNT - 1] - incidence[PATH_COUNT - 1], dtype=np.float64)


def _sigma_confidence_advantages_qmc_diff_numba_batch(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise_sq_explore: np.ndarray,
    path_indices: np.ndarray,
    sigma_prior: float,
    retention: float,
    use_forgetting: bool,
    observation_mode_code: int,
    observation_samples: int,
    standard_normal: np.ndarray,
) -> np.ndarray:
    """Return sigma-confidence QMC-diff advantages using the dedicated kernel."""
    mu_array = np.asarray(mu, dtype=np.float64)
    sigma_array = np.asarray(sigma, dtype=np.float64)
    if sigma_array.shape != mu_array.shape or mu_array.ndim != 2 or mu_array.shape[1] != NODE_COUNT:
        raise ValueError("mu and sigma must have shape (B, 14).")
    diff_node_weights = _qmc_diff_node_contrast_matrix(path_indices)
    samples = np.asarray(standard_normal, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] < PATH_COUNT - 1:
        raise ValueError(
            "standard_normal must have shape (K, d) with d >= PATH_COUNT - 1."
        )
    noise_array = np.asarray(noise_sq_explore, dtype=np.float64)
    advantages = np.empty((mu_array.shape[0], NODE_COUNT), dtype=np.float64)
    diff_dim = PATH_COUNT - 1
    original_sigma_sq = np.empty(NODE_COUNT, dtype=np.float64)
    forgotten_mu = np.empty(NODE_COUNT, dtype=np.float64)
    forgotten_sigma_sq = np.empty(NODE_COUNT, dtype=np.float64)
    forgotten_diff_mean = np.empty(diff_dim, dtype=np.float64)
    forgotten_diff_cov = np.empty((diff_dim, diff_dim), dtype=np.float64)
    candidate_diff_mean = np.empty(diff_dim, dtype=np.float64)
    candidate_diff_cov = np.empty((diff_dim, diff_dim), dtype=np.float64)
    chol = np.empty((diff_dim, diff_dim), dtype=np.float64)
    path_counts = np.empty(PATH_COUNT, dtype=np.int64)
    for row_idx in range(mu_array.shape[0]):
        _fill_sigma_confidence_qmc_diff_advantages_numba(
            mu_array[row_idx],
            sigma_array[row_idx],
            noise_array,
            diff_node_weights,
            float(sigma_prior),
            float(retention),
            bool(use_forgetting),
            int(observation_mode_code),
            int(observation_samples),
            samples,
            original_sigma_sq,
            forgotten_mu,
            forgotten_sigma_sq,
            forgotten_diff_mean,
            forgotten_diff_cov,
            candidate_diff_mean,
            candidate_diff_cov,
            chol,
            path_counts,
            advantages[row_idx],
        )
    return advantages


def _sigma_confidence_advantages_qmc_diff_numpy(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise_sq_explore: np.ndarray,
    path_indices: np.ndarray,
    sigma_prior: float,
    retention: float,
    use_forgetting: bool,
    observation_mode_code: int,
    observation_samples: int,
    standard_normal: np.ndarray,
) -> np.ndarray:
    """Return sigma-confidence advantages using 7-D difference QMC samples."""
    return _sigma_confidence_advantages_qmc_diff_numba_batch(
        mu,
        sigma,
        noise_sq_explore,
        path_indices,
        sigma_prior,
        retention,
        use_forgetting,
        observation_mode_code,
        observation_samples,
        standard_normal,
    )


def _negll_sigma_confidence_qmc_batched(
    full: np.ndarray,
    prepared: dict[str, Any],
    spec: dict,
    batch_size: int,
) -> float:
    """Replay beliefs once, then evaluate sigma-confidence qmc policy in batches."""
    prediction_count = int(np.sum(prepared["active_mask"]))
    mu_states = np.empty((prediction_count, NODE_COUNT), dtype=np.float64)
    sigma_states = np.empty_like(mu_states)
    current_fixations = np.empty(prediction_count, dtype=np.int64)
    targets = np.empty(prediction_count, dtype=np.int64)
    noise_sq_explore = np.empty((NODE_COUNT + 1, NODE_COUNT), dtype=np.float64)
    state_count = _prepare_confidence_prediction_states_numba(
        np.asarray(full, dtype=np.float64),
        np.asarray(prepared["node_rewards"], dtype=np.float64),
        np.asarray(prepared["fix_padded"], dtype=np.int64),
        np.asarray(prepared["active_mask"], dtype=np.bool_),
        np.asarray(prepared["target_index"], dtype=np.int64),
        np.asarray(prepared["obs_z_init"], dtype=np.float64),
        np.asarray(prepared["obs_z_explore"], dtype=np.float64),
        np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
        float(prepared["dmax"]),
        float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
        int(
            prepared.get(
                "observation_mode_code",
                _observation_mode_code(spec.get("observation_mode", "expected")),
            )
        ),
        int(spec.get("observation_samples", 1)),
        bool(spec["initialization_mode"] == "center_observation"),
        bool(spec.get("forgetting", False)),
        mu_states,
        sigma_states,
        current_fixations,
        targets,
        noise_sq_explore,
    )
    if state_count != prediction_count:
        raise RuntimeError(
            f"Expected {prediction_count} prediction states, got {state_count}."
        )

    use_side, use_switch, use_class, use_tree = bias_flags_from_spec(spec)
    side_left = np.asarray(prepared["side_left_mask"], dtype=np.float64)
    class_index = np.asarray(prepared["position_class_index"], dtype=np.int64)
    tree = np.asarray(prepared["signed_tree_distance"], dtype=np.float64)
    dist_to_nodes = np.asarray(prepared["dist_to_nodes"], dtype=np.float64)
    negll = 0.0
    chunk_size = max(1, int(batch_size))
    for start in range(0, prediction_count, chunk_size):
        end = min(start + chunk_size, prediction_count)
        advantages = _sigma_confidence_advantages_qmc_diff_numpy(
            mu_states[start:end],
            sigma_states[start:end],
            noise_sq_explore,
            np.asarray(prepared["path_indices"], dtype=np.int64),
            float(full[0]),
            float(full[15]),
            bool(spec.get("forgetting", False)),
            int(
                prepared.get(
                    "observation_mode_code",
                    _observation_mode_code(spec.get("observation_mode", "expected")),
                )
            ),
            int(spec.get("observation_samples", 1)),
            np.asarray(prepared["confidence_standard_normal"], dtype=np.float64),
        )
        if spec["normalization"] == "stepwise_zscore":
            mean = np.mean(advantages, axis=1, keepdims=True)
            std = np.std(advantages, axis=1, keepdims=True)
            centered = advantages - mean
            advantages = np.zeros_like(centered)
            np.divide(centered, std, out=advantages, where=std > ZSCORE_EPS)
        distances = dist_to_nodes[current_fixations[start:end]].copy()
        if spec["normalization"] == "stepwise_zscore":
            mean = np.mean(distances, axis=1, keepdims=True)
            std = np.std(distances, axis=1, keepdims=True)
            centered = distances - mean
            distances = np.zeros_like(centered)
            np.divide(centered, std, out=distances, where=std > ZSCORE_EPS)
        elif spec.get("use_distance", True):
            distances -= np.mean(distances, axis=1, keepdims=True)
        else:
            distances.fill(0.0)
        logits = full[8] * advantages - full[9] * distances
        if use_side:
            logits += full[10] * (side_left[None, :] - 0.5)
        if use_switch:
            for row, current in enumerate(current_fixations[start:end]):
                if current != 0:
                    logits[row] += full[11] * np.where(
                        side_left != side_left[current - 1], 0.5, -0.5
                    )
        if use_class:
            class_mean = (
                2.0 * full[12] + 4.0 * full[13] + 4.0 * full[14]
            ) / float(NODE_COUNT)
            class_values = np.zeros(NODE_COUNT, dtype=np.float64)
            class_values[class_index == 0] = full[12]
            class_values[class_index == 1] = full[13]
            class_values[class_index == 2] = full[14]
            logits += class_values[None, :] - class_mean
        if use_tree:
            logits += full[16] * tree[current_fixations[start:end]]
        max_logits = np.max(logits, axis=1)
        target_logits = logits[np.arange(end - start), targets[start:end]]
        negll += float(
            np.sum(
                np.log(np.sum(np.exp(logits - max_logits[:, None]), axis=1))
                + max_logits
                - target_logits
            )
        )
    return negll


def negll_exploration_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 exploration 批量负对数似然。
    
    将外部参数数组展开为完整参数向量后调用 Numba 内核。
    """
    _validate_backend("numba")
    full = _expand_explore_params_from_array(param_array, prepared)
    spec = normalize_model_spec(prepared["model_spec"])
    use_side, use_switch, use_class, use_tree = bias_flags_from_spec(spec)
    confidence_kernel = str(prepared.get("confidence_kernel", "incremental"))
    if (
        spec.get("exploration_policy", "direct") == "lookahead_focal"
        and confidence_kernel == "margin"
    ):
        return float(
            _negll_sigma_confidence_qmc_numba_kernel(
                np.asarray(full, dtype=np.float64),
                np.asarray(prepared["node_rewards"], dtype=np.float64),
                np.asarray(prepared["fix_padded"], dtype=np.int64),
                np.asarray(prepared["active_mask"], dtype=np.bool_),
                np.asarray(prepared["target_index"], dtype=np.int64),
                np.asarray(prepared["obs_z_init"], dtype=np.float64),
                np.asarray(prepared["obs_z_explore"], dtype=np.float64),
                np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
                float(prepared["dmax"]),
                float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
                np.asarray(prepared["side_left_mask"], dtype=np.float64),
                np.asarray(prepared["position_class_index"], dtype=np.int64),
                np.asarray(prepared["signed_tree_distance"], dtype=np.float64),
                np.asarray(prepared["path_indices"], dtype=np.int64),
                np.asarray(prepared["confidence_standard_normal"], dtype=np.float64),
                _normalization_code(spec["normalization"]),
                int(
                    prepared.get(
                        "observation_mode_code",
                        _observation_mode_code(spec.get("observation_mode", "expected")),
                    )
                ),
                int(spec.get("observation_samples", 1)),
                bool(spec["initialization_mode"] == "center_observation"),
                bool(use_side),
                bool(use_switch),
                bool(use_class),
                bool(use_tree),
                bool(spec.get("use_distance", True)),
                bool(spec.get("forgetting", False)),
            )
        )
    if (
        spec.get("exploration_policy", "direct") == "lookahead_focal"
        and confidence_kernel == "python_batch_reference"
    ):
        return _negll_sigma_confidence_qmc_batched(
            np.asarray(full, dtype=np.float64),
            prepared,
            spec,
            int(prepared.get("confidence_state_batch_size", 64)),
        )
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
            float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
            np.asarray(prepared["path_indices"], dtype=np.int64),
            np.asarray(prepared["side_left_mask"], dtype=np.float64),
            np.asarray(prepared["position_class_index"], dtype=np.int64),
            np.asarray(prepared["signed_tree_distance"], dtype=np.float64),
            _normalization_code(spec["normalization"]),
            int(
                prepared.get(
                    "observation_mode_code",
                    _observation_mode_code(spec.get("observation_mode", "expected")),
                )
            ),
            int(spec.get("observation_samples", 1)),
            _exploration_policy_code(spec.get("exploration_policy", "direct")),
            _lookahead_objective_code(
                spec.get("lookahead_objective", "expected_reward")
            ),
            bool(spec["initialization_mode"] == "center_observation"),
            bool(use_side),
            bool(use_switch),
            bool(use_class),
            bool(use_tree),
            bool(spec.get("use_distance", True)),
            bool(spec.get("forgetting", False)),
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


# ── 块级包装函数：stopping/choice 仍供 joblib Parallel 调用 ───────────────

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
# 批量 NLL 入口（面向优化器的主要 API）
# ═══════════════════════════════════════════════════════════════════════════════
# exploration 使用单线程 Numba trial-local replay；stopping/choice 保留 joblib 切块。
# 单块情况下直接调用内部函数以避免不必要的进程开销。

def negll_exploration_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
) -> float:
    """Exploration NLL using one single-threaded Numba trial-local replay path.
    
    Parameters
    ----------
    param_array : np.ndarray
        当前参数值，长度由 model_spec 决定。
    prepared : dict
        prepare_exploration_data 返回的数据字典。
    backend : str
        后端名称，目前仅支持 "numba"。
    
    Returns
    -------
    float
        累计负对数似然值。
    """
    _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    return _negll_exploration_chunk(params, prepared)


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
# exploration 参数键根据 enabled_biases、policy、forgetting/fixed 参数动态决定。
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
    sigma_max_cap = float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP))
    log_sigma_min_explore, sigma_max_frac_explore = sigma_min_max_to_log_fraction(
        0.2,
        2.5,
        sigma_max_cap,
    )
    # 基础参数：先验、策略权重、距离和遗忘参数的初始猜测。
    params: dict[str, float] = {
        "sigma_prior": float(spec["sigma_prior_value"]),
        "gamma_obs": float(spec.get("fixed_gamma_obs", 1.5)),
        "retention": 0.9 if spec.get("forgetting", False) else 1.0,
    }
    if spec.get("use_distance", True):
        params["beta_d"] = 0.5
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        params["beta_v_path"] = 1.0
        params["beta_u_path"] = 1.0
        params["beta_q"] = 10.0
    else:
        params["beta_v"] = 1.0
        params["beta_u"] = (
            0.5
            if spec.get("fixed_beta_u") is None
            else float(spec["fixed_beta_u"])
        )
    params.update(
        {
            "log_sigma_min_obs": log_sigma_min_explore,
            "sigma_max_frac_obs": sigma_max_frac_explore,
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
    if "tree" in enabled:
        params["beta_tree"] = 0.3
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
    prepared_data: dict | None = None,
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
    optimizer_diagnostics: list[dict[str, object]] | None = None,
    optimizer_bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict, float]:
    """使用带显式边界的优化器拟合 exploration 参数。

    返回 (完整参数字典, 对数似然值)。
    对数似然由负对数似然取反得到（因此越大越好）。
    """
    spec = normalize_model_spec(model_spec)

    keys = get_explore_keys(spec)
    bounds_dict = (
        exploration_optimizer_bounds(spec)
        if optimizer_bounds is None
        else {key: tuple(value) for key, value in optimizer_bounds.items()}
    )
    missing_bounds = [key for key in keys if key not in bounds_dict]
    if missing_bounds:
        raise ValueError(f"Missing exploration optimizer bounds: {missing_bounds}.")
    bounds = _bounds_list(bounds_dict, keys)
    for key, (lower, upper) in zip(keys, bounds, strict=True):
        if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
            raise ValueError(f"Invalid exploration optimizer bound for {key}: {(lower, upper)}.")
    x0_base = _pack(init_explore_params, keys)
    for key, value, (lower, upper) in zip(keys, x0_base, bounds, strict=True):
        if value < lower or value > upper:
            raise ValueError(
                f"Initial exploration parameter {key}={value} is outside "
                f"optimizer bounds [{lower}, {upper}]."
            )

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
        n_global_restarts=n_global_restarts,
        global_restart_workers=global_restart_workers,
        diagnostics_out=optimizer_diagnostics,
    )
    # 返回完整参数字典（包含固定参数 + 默认值 + 优化结果）
    best_params = {
        **EXPLORE_FIXED_PARAMS,
        **get_default_explore_params(spec),
        **_unpack(best_x, keys),
    }
    best_params = add_observation_noise_derived_params(best_params, spec)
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
) -> list[dict]:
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
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
    optimizer_diagnostics: list[dict[str, object]] | None = None,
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
        n_global_restarts=n_global_restarts,
        global_restart_workers=global_restart_workers,
        diagnostics_out=optimizer_diagnostics,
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
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
    optimizer_diagnostics: list[dict[str, object]] | None = None,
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
        n_global_restarts=n_global_restarts,
        global_restart_workers=global_restart_workers,
        diagnostics_out=optimizer_diagnostics,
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
      "explore": {"params": ..., "ll": ...},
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
    )

    # ---- 第二阶段准备：计算信念轨迹 ----
    belief_trajs = compute_belief_trajectories(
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
