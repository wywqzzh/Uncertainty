from __future__ import annotations

from typing import Any

import numpy as np
from joblib import Parallel, delayed

from .forward import compute_D_seq
from .geometry import LEGAL_PATHS
from .utils import (
    LOG_EPS,
    as_fixation_list,
    as_float64_vector,
    bias_flags_from_spec,
    normalize_model_spec,
    normalize_path,
)

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - 允许无 numba 环境回退到 numpy。
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


PARALLEL_BACKEND = "loky"
_NODE_COUNT = 14
_PATH_COUNT = 8
_ZSCORE_EPS = 1e-12
EXPLORE_FIXED_MU_PRIOR = 3.5
EXPLORE_FIXED_PARAMS = {
    "mu_prior": EXPLORE_FIXED_MU_PRIOR,
}

_EXPLORATION_PARAM_ORDER = (
    "sigma_prior",
    "sigma_min_init",
    "alpha_obs_init",
    "sigma_min_explore",
    "alpha_obs_explore",
    "beta_v",
    "beta_u",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
)

_NORM_RAW = 0
_NORM_STEPWISE_ZSCORE = 1
_NORM_GLOBAL_SCALING = 2


def _normalization_code(normalization: str) -> int:
    mode = str(normalization).lower()
    if mode == "raw":
        return _NORM_RAW
    if mode == "stepwise_zscore":
        return _NORM_STEPWISE_ZSCORE
    if mode == "global_scaling":
        return _NORM_GLOBAL_SCALING
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def _rowwise_zscore_numpy(values: np.ndarray) -> np.ndarray:
    """Z-score each decision set independently along axis 1."""
    array = np.asarray(values, dtype=np.float64)
    mean = np.mean(array, axis=1, keepdims=True)
    std = np.std(array, axis=1, keepdims=True)
    safe_std = np.where(std <= _ZSCORE_EPS, 1.0, std)
    z = (array - mean) / safe_std
    return np.where(std <= _ZSCORE_EPS, 0.0, z)


@njit(cache=True)
def _compute_mean_std_1d_numba(values: np.ndarray) -> tuple[float, float]:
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
def _compute_mean_std_all_numba(values: np.ndarray) -> tuple[float, float]:
    n_rows, n_cols = values.shape
    total = 0.0
    count = n_rows * n_cols
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            total += values[row_idx, col_idx]
    mean = total / count
    var = 0.0
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            diff = values[row_idx, col_idx] - mean
            var += diff * diff
    var /= count
    return mean, np.sqrt(var)


@njit(cache=True)
def _sigmoid_numba(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + np.exp(-x))
    exp_x = np.exp(x)
    return exp_x / (1.0 + exp_x)


@njit(cache=True)
def _negll_exploration_batch_numba_kernel(
    full: np.ndarray,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    active_mask: np.ndarray,
    target_index: np.ndarray,
    dist_to_nodes: np.ndarray,
    dist_sq_to_nodes: np.ndarray,
    side_left_mask: np.ndarray,
    class_index: np.ndarray,
    normalization_code: int,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
) -> float:
    sigma_prior = full[0]
    sigma_min_init = full[1]
    alpha_obs_init = full[2]
    sigma_min_explore = full[3]
    alpha_obs_explore = full[4]
    beta_v = full[5]
    beta_u = full[6]
    beta_d = full[7]
    beta_side = full[8]
    beta_switch = full[9]
    beta_class1 = full[10]
    beta_class2 = full[11]
    beta_class3 = full[12]

    n_trials, t_max = fix_padded.shape
    mu = np.empty((n_trials, _NODE_COUNT), dtype=np.float64)
    sigma = np.empty((n_trials, _NODE_COUNT), dtype=np.float64)
    mu_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    sigma_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    dist_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    current_fix_before = np.zeros((n_trials, t_max), dtype=np.int64)
    current_fix = np.zeros(n_trials, dtype=np.int64)
    noise_sq_init = np.empty(_NODE_COUNT, dtype=np.float64)

    sigma_min_init_sq = sigma_min_init * sigma_min_init
    sigma_min_explore_sq = sigma_min_explore * sigma_min_explore
    for node_idx in range(_NODE_COUNT):
        noise_sq_init[node_idx] = sigma_min_init_sq * np.exp(alpha_obs_init * dist_sq_to_nodes[0, node_idx])

    for trial_idx in range(n_trials):
        for node_idx in range(_NODE_COUNT):
            mu[trial_idx, node_idx] = EXPLORE_FIXED_MU_PRIOR
            sigma[trial_idx, node_idx] = sigma_prior

        for node_idx in range(_NODE_COUNT):
            prior_sq = sigma[trial_idx, node_idx] * sigma[trial_idx, node_idx]
            obs_sq = noise_sq_init[node_idx]
            sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
            mu[trial_idx, node_idx] = sigma_sq_new * (
                mu[trial_idx, node_idx] / prior_sq + node_rewards[trial_idx, node_idx] / obs_sq
            )
            sigma[trial_idx, node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))

    for step_idx in range(t_max):
        for trial_idx in range(n_trials):
            if not active_mask[trial_idx, step_idx]:
                continue
            current_fix_before[trial_idx, step_idx] = current_fix[trial_idx]
            for node_idx in range(_NODE_COUNT):
                mu_feat[trial_idx, step_idx, node_idx] = mu[trial_idx, node_idx]
                sigma_feat[trial_idx, step_idx, node_idx] = sigma[trial_idx, node_idx]
                dist_feat[trial_idx, step_idx, node_idx] = dist_to_nodes[current_fix[trial_idx], node_idx]

            fixation_node = fix_padded[trial_idx, step_idx]
            for node_idx in range(_NODE_COUNT):
                prior_sq = sigma[trial_idx, node_idx] * sigma[trial_idx, node_idx]
                obs_sq = sigma_min_explore_sq * np.exp(
                    alpha_obs_explore * dist_sq_to_nodes[fixation_node, node_idx]
                )
                if prior_sq < 1e-16:
                    prior_sq = 1e-16
                if obs_sq < 1e-16:
                    obs_sq = 1e-16
                sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
                mu[trial_idx, node_idx] = sigma_sq_new * (
                    mu[trial_idx, node_idx] / prior_sq + node_rewards[trial_idx, node_idx] / obs_sq
                )
                sigma[trial_idx, node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))
            current_fix[trial_idx] = fixation_node

    global_mean = np.zeros(3, dtype=np.float64)
    global_std = np.ones(3, dtype=np.float64)
    if normalization_code == _NORM_GLOBAL_SCALING:
        count = 0
        sum0 = 0.0
        sum1 = 0.0
        sum2 = 0.0
        for trial_idx in range(n_trials):
            for step_idx in range(t_max):
                if not active_mask[trial_idx, step_idx]:
                    continue
                for node_idx in range(_NODE_COUNT):
                    sum0 += mu_feat[trial_idx, step_idx, node_idx]
                    sum1 += sigma_feat[trial_idx, step_idx, node_idx]
                    sum2 += dist_feat[trial_idx, step_idx, node_idx]
                    count += 1
        if count > 0:
            global_mean[0] = sum0 / count
            global_mean[1] = sum1 / count
            global_mean[2] = sum2 / count
            var0 = 0.0
            var1 = 0.0
            var2 = 0.0
            for trial_idx in range(n_trials):
                for step_idx in range(t_max):
                    if not active_mask[trial_idx, step_idx]:
                        continue
                    for node_idx in range(_NODE_COUNT):
                        d0 = mu_feat[trial_idx, step_idx, node_idx] - global_mean[0]
                        d1 = sigma_feat[trial_idx, step_idx, node_idx] - global_mean[1]
                        d2 = dist_feat[trial_idx, step_idx, node_idx] - global_mean[2]
                        var0 += d0 * d0
                        var1 += d1 * d1
                        var2 += d2 * d2
            global_std[0] = np.sqrt(var0 / count)
            global_std[1] = np.sqrt(var1 / count)
            global_std[2] = np.sqrt(var2 / count)

    negll = 0.0
    mu_vec = np.empty(_NODE_COUNT, dtype=np.float64)
    sigma_vec = np.empty(_NODE_COUNT, dtype=np.float64)
    dist_vec = np.empty(_NODE_COUNT, dtype=np.float64)
    logits = np.empty(_NODE_COUNT, dtype=np.float64)
    switch_mask = np.empty(_NODE_COUNT, dtype=np.float64)

    for trial_idx in range(n_trials):
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue

            if normalization_code == _NORM_RAW:
                for node_idx in range(_NODE_COUNT):
                    mu_vec[node_idx] = mu_feat[trial_idx, step_idx, node_idx]
                    sigma_vec[node_idx] = sigma_feat[trial_idx, step_idx, node_idx]
                    dist_vec[node_idx] = dist_feat[trial_idx, step_idx, node_idx]
            elif normalization_code == _NORM_STEPWISE_ZSCORE:
                mu_mean, mu_std = _compute_mean_std_1d_numba(mu_feat[trial_idx, step_idx])
                sigma_mean, sigma_std = _compute_mean_std_1d_numba(sigma_feat[trial_idx, step_idx])
                dist_mean, dist_std = _compute_mean_std_1d_numba(dist_feat[trial_idx, step_idx])
                for node_idx in range(_NODE_COUNT):
                    if mu_std <= _ZSCORE_EPS:
                        mu_vec[node_idx] = 0.0
                    else:
                        mu_vec[node_idx] = (mu_feat[trial_idx, step_idx, node_idx] - mu_mean) / mu_std
                    if sigma_std <= _ZSCORE_EPS:
                        sigma_vec[node_idx] = 0.0
                    else:
                        sigma_vec[node_idx] = (sigma_feat[trial_idx, step_idx, node_idx] - sigma_mean) / sigma_std
                    if dist_std <= _ZSCORE_EPS:
                        dist_vec[node_idx] = 0.0
                    else:
                        dist_vec[node_idx] = (dist_feat[trial_idx, step_idx, node_idx] - dist_mean) / dist_std
            else:
                for node_idx in range(_NODE_COUNT):
                    if global_std[0] <= _ZSCORE_EPS:
                        mu_vec[node_idx] = 0.0
                    else:
                        mu_vec[node_idx] = (mu_feat[trial_idx, step_idx, node_idx] - global_mean[0]) / global_std[0]
                    if global_std[1] <= _ZSCORE_EPS:
                        sigma_vec[node_idx] = 0.0
                    else:
                        sigma_vec[node_idx] = (sigma_feat[trial_idx, step_idx, node_idx] - global_mean[1]) / global_std[1]
                    if global_std[2] <= _ZSCORE_EPS:
                        dist_vec[node_idx] = 0.0
                    else:
                        dist_vec[node_idx] = (dist_feat[trial_idx, step_idx, node_idx] - global_mean[2]) / global_std[2]

            for node_idx in range(_NODE_COUNT):
                logits[node_idx] = beta_v * mu_vec[node_idx] + beta_u * sigma_vec[node_idx] - beta_d * dist_vec[node_idx]
                if use_side:
                    logits[node_idx] += beta_side * side_left_mask[node_idx]

            if use_switch:
                current_fixation = current_fix_before[trial_idx, step_idx]
                if current_fixation != 0:
                    current_left = side_left_mask[current_fixation - 1]
                    for node_idx in range(_NODE_COUNT):
                        if side_left_mask[node_idx] != current_left:
                            switch_mask[node_idx] = 1.0
                        else:
                            switch_mask[node_idx] = 0.0
                        logits[node_idx] += beta_switch * switch_mask[node_idx]

            if use_class:
                for node_idx in range(_NODE_COUNT):
                    if class_index[node_idx] == 0:
                        logits[node_idx] += beta_class1
                    elif class_index[node_idx] == 1:
                        logits[node_idx] += beta_class2
                    elif class_index[node_idx] == 2:
                        logits[node_idx] += beta_class3

            max_logit = logits[0]
            for node_idx in range(1, _NODE_COUNT):
                if logits[node_idx] > max_logit:
                    max_logit = logits[node_idx]
            sum_exp = 0.0
            for node_idx in range(_NODE_COUNT):
                sum_exp += np.exp(logits[node_idx] - max_logit)
            negll += np.log(sum_exp) + max_logit - logits[target_index[trial_idx, step_idx]]

    return negll


@njit(cache=True)
def _negll_stopping_batch_numba_kernel(
    theta_stop: float,
    beta_s: float,
    d_padded: np.ndarray,
    active_mask: np.ndarray,
    labels: np.ndarray,
) -> float:
    n_trials, l_max = d_padded.shape
    negll = 0.0
    for trial_idx in range(n_trials):
        for step_idx in range(l_max):
            if not active_mask[trial_idx, step_idx]:
                continue
            prob = _sigmoid_numba(beta_s * (d_padded[trial_idx, step_idx] - theta_stop))
            if prob < 1e-12:
                prob = 1e-12
            elif prob > 1.0 - 1e-12:
                prob = 1.0 - 1e-12
            label = labels[trial_idx, step_idx]
            negll -= label * np.log(prob) + (1.0 - label) * np.log1p(-prob)
    return negll


@njit(cache=True)
def _negll_choice_batch_numba_kernel(
    beta_choice_v: float,
    beta_choice_u: float,
    final_mu_path: np.ndarray,
    final_sigma_path: np.ndarray,
    chosen_indices: np.ndarray,
    normalization_code: int,
) -> float:
    n_trials, n_paths = final_mu_path.shape
    negll = 0.0
    mu_vec = np.empty(n_paths, dtype=np.float64)
    sigma_vec = np.empty(n_paths, dtype=np.float64)
    logits = np.empty(n_paths, dtype=np.float64)

    global_mu_mean = 0.0
    global_mu_std = 1.0
    global_sigma_mean = 0.0
    global_sigma_std = 1.0
    if normalization_code == _NORM_GLOBAL_SCALING:
        global_mu_mean, global_mu_std = _compute_mean_std_all_numba(final_mu_path)
        global_sigma_mean, global_sigma_std = _compute_mean_std_all_numba(final_sigma_path)

    for trial_idx in range(n_trials):
        if normalization_code == _NORM_RAW:
            for path_idx in range(n_paths):
                mu_vec[path_idx] = final_mu_path[trial_idx, path_idx]
                sigma_vec[path_idx] = final_sigma_path[trial_idx, path_idx]
        elif normalization_code == _NORM_STEPWISE_ZSCORE:
            mu_mean, mu_std = _compute_mean_std_1d_numba(final_mu_path[trial_idx])
            sigma_mean, sigma_std = _compute_mean_std_1d_numba(final_sigma_path[trial_idx])
            for path_idx in range(n_paths):
                if mu_std <= _ZSCORE_EPS:
                    mu_vec[path_idx] = 0.0
                else:
                    mu_vec[path_idx] = (final_mu_path[trial_idx, path_idx] - mu_mean) / mu_std
                if sigma_std <= _ZSCORE_EPS:
                    sigma_vec[path_idx] = 0.0
                else:
                    sigma_vec[path_idx] = (final_sigma_path[trial_idx, path_idx] - sigma_mean) / sigma_std
        else:
            for path_idx in range(n_paths):
                if global_mu_std <= _ZSCORE_EPS:
                    mu_vec[path_idx] = 0.0
                else:
                    mu_vec[path_idx] = (final_mu_path[trial_idx, path_idx] - global_mu_mean) / global_mu_std
                if global_sigma_std <= _ZSCORE_EPS:
                    sigma_vec[path_idx] = 0.0
                else:
                    sigma_vec[path_idx] = (final_sigma_path[trial_idx, path_idx] - global_sigma_mean) / global_sigma_std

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


def _expand_explore_params_from_array(
    param_array: np.ndarray,
    prepared: dict[str, Any],
) -> np.ndarray:
    """把动态 exploration 参数展开成统一内部顺序。"""
    spec = normalize_model_spec(prepared["model_spec"])
    params = np.zeros(len(_EXPLORATION_PARAM_ORDER), dtype=np.float64)
    param_dict = dict(
        zip(
            prepared["param_keys"],
            np.asarray(param_array, dtype=np.float64).tolist(),
            strict=True,
        )
    )

    params[0] = float(param_dict["sigma_prior"])
    if spec["update_mode"] == "single":
        params[1] = float(param_dict["sigma_min"])
        params[2] = float(param_dict["alpha_obs"])
        params[3] = float(param_dict["sigma_min"])
        params[4] = float(param_dict["alpha_obs"])
    elif spec["update_mode"] == "init_sigma":
        params[1] = float(param_dict["sigma_min_init"])
        params[2] = float(param_dict["alpha_obs"])
        params[3] = float(param_dict["sigma_min_explore"])
        params[4] = float(param_dict["alpha_obs"])
    else:
        params[1] = float(param_dict["sigma_min_init"])
        params[2] = float(param_dict["alpha_obs_init"])
        params[3] = float(param_dict["sigma_min_explore"])
        params[4] = float(param_dict["alpha_obs_explore"])

    params[5] = float(param_dict["beta_v"])
    params[6] = float(param_dict["beta_u"])
    params[7] = float(param_dict["beta_d"])
    params[8] = float(param_dict.get("beta_side", 0.0))
    params[9] = float(param_dict.get("beta_switch", 0.0))
    params[10] = float(param_dict.get("beta_class1", 0.0))
    params[11] = float(param_dict.get("beta_class2", 0.0))
    params[12] = float(param_dict.get("beta_class3", 0.0))
    return params


def prepare_exploration_data(
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
    param_keys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """把 exploration 阶段的 trial 列表预处理成可重复复用的批量数组。"""
    spec = normalize_model_spec(model_spec)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    if dist_matrix.shape != (15, 15):
        raise ValueError(f"dist_matrix must have shape (15, 15), got {dist_matrix.shape}.")

    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if path_indices.shape != (_PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape (8, 3), got {path_indices.shape}.")

    n_trials = len(trials)
    fixation_lengths = [len(as_fixation_list(trial["fixation_seq"])) for trial in trials]
    t_max = max(fixation_lengths, default=0)

    node_rewards = np.empty((n_trials, _NODE_COUNT), dtype=np.float64)
    fix_padded = np.zeros((n_trials, t_max), dtype=np.int64)
    target_index = np.zeros((n_trials, t_max), dtype=np.int64)
    active_mask = np.zeros((n_trials, t_max), dtype=bool)
    trial_ids = np.empty(n_trials, dtype=np.int64)

    for trial_idx, trial in enumerate(trials):
        rewards = as_float64_vector(trial["node_rewards"], _NODE_COUNT, "node_rewards")
        fixation_seq = as_fixation_list(trial["fixation_seq"])
        node_rewards[trial_idx] = rewards
        trial_ids[trial_idx] = int(trial["trial_id"])
        for step_idx, fixation_node in enumerate(fixation_seq):
            fix_padded[trial_idx, step_idx] = int(fixation_node)
            target_index[trial_idx, step_idx] = int(fixation_node) - 1
            active_mask[trial_idx, step_idx] = True

    return {
        "node_rewards": node_rewards,
        "fix_padded": fix_padded,
        "active_mask": active_mask,
        "target_index": target_index,
        "dist_to_nodes": np.asarray(dist_matrix[:, 1:15], dtype=np.float64),
        "dist_sq_to_nodes": np.square(dist_matrix[:, 1:15], dtype=np.float64),
        "side_left_mask": np.asarray(geom["side_left_mask"], dtype=np.float64),
        "position_class_index": np.asarray(geom["position_class_index"], dtype=np.int64),
        "path_indices": path_indices,
        "trial_ids": trial_ids,
        "model_spec": spec,
        "param_keys": tuple(param_keys or ()),
    }


def prepare_stopping_data(belief_trajs: list[dict]) -> dict[str, Any]:
    """把 stopping 阶段需要的 D_t 序列整理成 padding + mask 形式。"""
    d_seq_list = [
        compute_D_seq(traj["mu_path_traj"], traj["sigma_path_traj"]) for traj in belief_trajs
    ]
    n_trials = len(d_seq_list)
    lengths = [int(d_seq.shape[0]) for d_seq in d_seq_list]
    l_max = max(lengths, default=0)

    d_padded = np.zeros((n_trials, l_max), dtype=np.float64)
    active_mask = np.zeros((n_trials, l_max), dtype=bool)
    labels = np.zeros((n_trials, l_max), dtype=np.int64)
    trial_ids = np.arange(n_trials, dtype=np.int64)

    for trial_idx, d_seq in enumerate(d_seq_list):
        d_values = np.asarray(d_seq, dtype=np.float64)
        if d_values.ndim != 1 or d_values.size == 0:
            raise ValueError(f"D_seq must be a non-empty 1D array, got {d_values.shape}.")
        length = d_values.shape[0]
        d_padded[trial_idx, :length] = d_values
        active_mask[trial_idx, :length] = True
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
    """把 choice 阶段整理成最终路径 belief 的矩阵形式。"""
    spec = normalize_model_spec(model_spec)
    if len(trials) != len(belief_trajs):
        raise ValueError(
            "trials and belief_trajs must have the same length, "
            f"got {len(trials)} and {len(belief_trajs)}."
        )

    legal_paths = list(geom.get("legal_paths", LEGAL_PATHS))
    path_to_index = {path: idx for idx, path in enumerate(legal_paths)}

    n_trials = len(trials)
    final_mu_path = np.empty((n_trials, _PATH_COUNT), dtype=np.float64)
    final_sigma_path = np.empty((n_trials, _PATH_COUNT), dtype=np.float64)
    chosen_indices = np.empty(n_trials, dtype=np.int64)
    trial_ids = np.empty(n_trials, dtype=np.int64)

    for trial_idx, (trial, traj) in enumerate(zip(trials, belief_trajs, strict=True)):
        mu_path_traj = np.asarray(traj["mu_path_traj"], dtype=np.float64)
        sigma_path_traj = np.asarray(traj["sigma_path_traj"], dtype=np.float64)
        if mu_path_traj.ndim != 2 or mu_path_traj.shape[1] != _PATH_COUNT:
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
            _PATH_COUNT,
            "mu_path_traj[-1]",
        )
        final_sigma_path[trial_idx] = as_float64_vector(
            sigma_path_traj[-1],
            _PATH_COUNT,
            "sigma_path_traj[-1]",
        )
        chosen_indices[trial_idx] = path_to_index[normalized_path]
        trial_ids[trial_idx] = int(trial["trial_id"])

    return {
        "final_mu_path": final_mu_path,
        "final_sigma_path": final_sigma_path,
        "chosen_indices": chosen_indices,
        "trial_ids": trial_ids,
        "model_spec": spec,
    }


def _validate_backend(backend: str) -> str:
    backend_name = str(backend).lower()
    if backend_name not in {"numpy", "numba"}:
        raise ValueError(f"backend must be 'numpy' or 'numba', got {backend!r}.")
    if backend_name == "numba" and not NUMBA_AVAILABLE:
        raise ImportError("backend='numba' requires numba to be installed.")
    return backend_name


def _chunk_bounds(n_trials: int, n_jobs: int) -> list[tuple[int, int]]:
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
    chunk: dict[str, Any] = {}
    for key, value in prepared.items():
        if key in row_keys:
            chunk[key] = np.asarray(value[start:end])
        else:
            chunk[key] = value
    return chunk


def negll_exploration_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """NumPy 版 exploration 批量负对数似然。"""
    full = _expand_explore_params_from_array(param_array, prepared)
    (
        sigma_prior,
        sigma_min_init,
        alpha_obs_init,
        sigma_min_explore,
        alpha_obs_explore,
        beta_v,
        beta_u,
        beta_d,
        beta_side,
        beta_switch,
        beta_class1,
        beta_class2,
        beta_class3,
    ) = full.tolist()
    spec = normalize_model_spec(prepared["model_spec"])
    use_side, use_switch, use_class = bias_flags_from_spec(spec)

    node_rewards = np.asarray(prepared["node_rewards"], dtype=np.float64)
    fix_padded = np.asarray(prepared["fix_padded"], dtype=np.int64)
    active_mask = np.asarray(prepared["active_mask"], dtype=bool)
    target_index = np.asarray(prepared["target_index"], dtype=np.int64)
    dist_to_nodes = np.asarray(prepared["dist_to_nodes"], dtype=np.float64)
    dist_sq_to_nodes = np.asarray(prepared["dist_sq_to_nodes"], dtype=np.float64)
    side_left_mask = np.asarray(prepared["side_left_mask"], dtype=np.float64)
    class_index = np.asarray(prepared["position_class_index"], dtype=np.int64)
    n_trials, t_max = fix_padded.shape

    mu = np.full((n_trials, _NODE_COUNT), EXPLORE_FIXED_MU_PRIOR, dtype=np.float64)
    sigma = np.full((n_trials, _NODE_COUNT), sigma_prior, dtype=np.float64)

    noise_sq_init = (sigma_min_init**2) * np.exp(alpha_obs_init * dist_sq_to_nodes[0])
    prior_sq = np.square(sigma)
    sigma_sq_new = 1.0 / (
        1.0 / np.clip(prior_sq, 1e-16, None)
        + 1.0 / np.clip(noise_sq_init[None, :], 1e-16, None)
    )
    mu = sigma_sq_new * (
        mu / np.clip(prior_sq, 1e-16, None)
        + node_rewards / np.clip(noise_sq_init[None, :], 1e-16, None)
    )
    sigma = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))

    current_fix = np.zeros(n_trials, dtype=np.int64)
    mu_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    sigma_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    dist_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    current_fix_before = np.zeros((n_trials, t_max), dtype=np.int64)

    for step_idx in range(t_max):
        active_trials = np.where(active_mask[:, step_idx])[0]
        if active_trials.size == 0:
            continue
        current_fix_before[active_trials, step_idx] = current_fix[active_trials]
        mu_feat[active_trials, step_idx] = mu[active_trials]
        sigma_feat[active_trials, step_idx] = sigma[active_trials]
        dist_feat[active_trials, step_idx] = dist_to_nodes[current_fix[active_trials]]

        fixation_nodes = fix_padded[active_trials, step_idx]
        noise_sq = (sigma_min_explore**2) * np.exp(
            alpha_obs_explore * dist_sq_to_nodes[fixation_nodes]
        )
        prior_sq = np.clip(np.square(sigma[active_trials]), 1e-16, None)
        sigma_sq_new = 1.0 / (
            1.0 / prior_sq + 1.0 / np.clip(noise_sq, 1e-16, None)
        )
        mu[active_trials] = sigma_sq_new * (
            mu[active_trials] / prior_sq
            + node_rewards[active_trials] / np.clip(noise_sq, 1e-16, None)
        )
        sigma[active_trials] = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))
        current_fix[active_trials] = fixation_nodes

    global_mean = np.zeros(3, dtype=np.float64)
    global_std = np.ones(3, dtype=np.float64)
    if spec["normalization"] == "global_scaling" and np.any(active_mask):
        feat_matrix = np.concatenate(
            [
                mu_feat[active_mask].reshape(-1, 1),
                sigma_feat[active_mask].reshape(-1, 1),
                dist_feat[active_mask].reshape(-1, 1),
            ],
            axis=1,
        )
        global_mean = feat_matrix.mean(axis=0)
        global_std = feat_matrix.std(axis=0)

    negll = 0.0
    for trial_idx in range(n_trials):
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue

            if spec["normalization"] == "raw":
                mu_vec = mu_feat[trial_idx, step_idx]
                sigma_vec = sigma_feat[trial_idx, step_idx]
                dist_vec = dist_feat[trial_idx, step_idx]
            elif spec["normalization"] == "stepwise_zscore":
                mu_vec = _rowwise_zscore_numpy(mu_feat[trial_idx, step_idx][None, :])[0]
                sigma_vec = _rowwise_zscore_numpy(sigma_feat[trial_idx, step_idx][None, :])[0]
                dist_vec = _rowwise_zscore_numpy(dist_feat[trial_idx, step_idx][None, :])[0]
            else:
                mu_vec = (
                    mu_feat[trial_idx, step_idx] - global_mean[0]
                ) / (global_std[0] if global_std[0] > _ZSCORE_EPS else 1.0)
                sigma_vec = (
                    sigma_feat[trial_idx, step_idx] - global_mean[1]
                ) / (global_std[1] if global_std[1] > _ZSCORE_EPS else 1.0)
                dist_vec = (
                    dist_feat[trial_idx, step_idx] - global_mean[2]
                ) / (global_std[2] if global_std[2] > _ZSCORE_EPS else 1.0)
                if global_std[0] <= _ZSCORE_EPS:
                    mu_vec = np.zeros_like(mu_vec)
                if global_std[1] <= _ZSCORE_EPS:
                    sigma_vec = np.zeros_like(sigma_vec)
                if global_std[2] <= _ZSCORE_EPS:
                    dist_vec = np.zeros_like(dist_vec)

            logits = beta_v * mu_vec + beta_u * sigma_vec - beta_d * dist_vec
            if use_side:
                logits = logits + beta_side * side_left_mask
            if use_switch:
                current_fixation = int(current_fix_before[trial_idx, step_idx])
                if current_fixation != 0:
                    current_left = side_left_mask[current_fixation - 1]
                    logits = logits + beta_switch * (
                        side_left_mask != current_left
                    ).astype(np.float64)
            if use_class:
                logits = logits + beta_class1 * (class_index == 0).astype(np.float64)
                logits = logits + beta_class2 * (class_index == 1).astype(np.float64)
                logits = logits + beta_class3 * (class_index == 2).astype(np.float64)

            max_logit = np.max(logits)
            exp_logits = np.exp(logits - max_logit)
            negll += (
                np.log(np.sum(exp_logits))
                + max_logit
                - logits[target_index[trial_idx, step_idx]]
            )

    return float(negll)


def negll_stopping_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """NumPy 版 stopping 批量负对数似然。"""
    params = np.asarray(param_array, dtype=np.float64)
    theta_stop = float(params[0])
    beta_s = float(params[1])

    d_padded = np.asarray(prepared["D_padded"], dtype=np.float64)
    active_mask = np.asarray(prepared["active_mask"], dtype=bool)
    labels = np.asarray(prepared["labels"], dtype=np.float64)

    logits = beta_s * (d_padded - theta_stop)
    probs = np.empty_like(logits)
    positive = logits >= 0.0
    probs[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    probs[~positive] = exp_logits / (1.0 + exp_logits)
    probs = np.clip(probs, 1e-12, 1.0 - 1e-12)

    ll = labels * np.log(probs) + (1.0 - labels) * np.log1p(-probs)
    return float(-np.sum(ll[active_mask]))


def negll_choice_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """NumPy 版 choice 批量负对数似然。"""
    params = np.asarray(param_array, dtype=np.float64)
    beta_choice_v = float(params[0])
    beta_choice_u = float(params[1])

    final_mu_path = np.asarray(prepared["final_mu_path"], dtype=np.float64)
    final_sigma_path = np.asarray(prepared["final_sigma_path"], dtype=np.float64)
    chosen_indices = np.asarray(prepared["chosen_indices"], dtype=np.int64)
    spec = normalize_model_spec(prepared["model_spec"])

    if spec["normalization"] == "raw":
        mu_path_use = final_mu_path
        sigma_path_use = final_sigma_path
    elif spec["normalization"] == "stepwise_zscore":
        mu_path_use = _rowwise_zscore_numpy(final_mu_path)
        sigma_path_use = _rowwise_zscore_numpy(final_sigma_path)
    else:
        mean = np.array([final_mu_path.mean(), final_sigma_path.mean()], dtype=np.float64)
        std = np.array([final_mu_path.std(), final_sigma_path.std()], dtype=np.float64)
        safe_std = np.where(std <= _ZSCORE_EPS, 1.0, std)
        mu_path_use = (final_mu_path - mean[0]) / safe_std[0]
        sigma_path_use = (final_sigma_path - mean[1]) / safe_std[1]
        if std[0] <= _ZSCORE_EPS:
            mu_path_use[:] = 0.0
        if std[1] <= _ZSCORE_EPS:
            sigma_path_use[:] = 0.0

    logits = beta_choice_v * mu_path_use + beta_choice_u * sigma_path_use
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    log_norm = np.log(exp_logits.sum(axis=1)) + max_logits[:, 0]
    return float(np.sum(log_norm - logits[np.arange(chosen_indices.shape[0]), chosen_indices]))


def negll_exploration_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 exploration 批量负对数似然。"""
    _validate_backend("numba")
    full = _expand_explore_params_from_array(param_array, prepared)
    spec = normalize_model_spec(prepared["model_spec"])
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    return float(
        _negll_exploration_batch_numba_kernel(
            np.asarray(full, dtype=np.float64),
            np.asarray(prepared["node_rewards"], dtype=np.float64),
            np.asarray(prepared["fix_padded"], dtype=np.int64),
            np.asarray(prepared["active_mask"], dtype=np.bool_),
            np.asarray(prepared["target_index"], dtype=np.int64),
            np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
            np.asarray(prepared["dist_sq_to_nodes"], dtype=np.float64),
            np.asarray(prepared["side_left_mask"], dtype=np.float64),
            np.asarray(prepared["position_class_index"], dtype=np.int64),
            _normalization_code(spec["normalization"]),
            bool(use_side),
            bool(use_switch),
            bool(use_class),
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


def _negll_exploration_chunk(
    param_array: np.ndarray,
    chunk_prepared: dict[str, Any],
    backend: str,
) -> float:
    if backend == "numba":
        return negll_exploration_batch_numba(param_array, chunk_prepared)
    return negll_exploration_batch_numpy(param_array, chunk_prepared)


def _negll_stopping_chunk(
    param_array: np.ndarray,
    chunk_prepared: dict[str, Any],
    backend: str,
) -> float:
    if backend == "numba":
        return negll_stopping_batch_numba(param_array, chunk_prepared)
    return negll_stopping_batch_numpy(param_array, chunk_prepared)


def _negll_choice_chunk(
    param_array: np.ndarray,
    chunk_prepared: dict[str, Any],
    backend: str,
) -> float:
    if backend == "numba":
        return negll_choice_batch_numba(param_array, chunk_prepared)
    return negll_choice_batch_numpy(param_array, chunk_prepared)


def negll_exploration_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
    n_jobs: int = 1,
) -> float:
    """exploration 阶段统一入口：支持 numpy / numba 和块级并行。"""
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["node_rewards"].shape[0] <= 1:
        return _negll_exploration_chunk(params, prepared, backend_name)

    row_keys = {"node_rewards", "fix_padded", "active_mask", "target_index", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["node_rewards"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=PARALLEL_BACKEND)(
        delayed(_negll_exploration_chunk)(
            params,
            _slice_prepared(prepared, start, end, row_keys),
            backend_name,
        )
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


def negll_stopping_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
    n_jobs: int = 1,
) -> float:
    """stopping 阶段统一入口：支持 numpy / numba 和块级并行。"""
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["D_padded"].shape[0] <= 1:
        return _negll_stopping_chunk(params, prepared, backend_name)

    row_keys = {"D_padded", "active_mask", "labels", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["D_padded"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=PARALLEL_BACKEND)(
        delayed(_negll_stopping_chunk)(
            params,
            _slice_prepared(prepared, start, end, row_keys),
            backend_name,
        )
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


def negll_choice_batch(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    backend: str = "numba",
    n_jobs: int = 1,
) -> float:
    """choice 阶段统一入口：支持 numpy / numba 和块级并行。"""
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["final_mu_path"].shape[0] <= 1:
        return _negll_choice_chunk(params, prepared, backend_name)

    row_keys = {"final_mu_path", "final_sigma_path", "chosen_indices", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["final_mu_path"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=PARALLEL_BACKEND)(
        delayed(_negll_choice_chunk)(
            params,
            _slice_prepared(prepared, start, end, row_keys),
            backend_name,
        )
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


# ── Per-trial NLL convenience wrappers (replaces removed loss.py) ──────


def negll_exploration_trial_wrapper(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> float:
    """Convenience: compute exploration NLL using the batch numba backend.

    Maintains the same API as the removed model/loss.py negll_exploration()
    for backward compatibility with tests and ad-hoc evaluation.
    """
    spec = normalize_model_spec(model_spec)
    # Build explore_keys dynamically based on update_mode — matches get_explore_keys() logic
    update_mode = spec["update_mode"]
    if update_mode == "single":
        explore_keys = ["sigma_prior", "sigma_min", "alpha_obs"]
    elif update_mode == "init_sigma":
        explore_keys = ["sigma_prior", "sigma_min_init", "sigma_min_explore", "alpha_obs"]
    else:  # "separate" (default)
        explore_keys = ["sigma_prior", "sigma_min_init", "alpha_obs_init",
                        "sigma_min_explore", "alpha_obs_explore"]
    explore_keys += ["beta_v", "beta_u", "beta_d"]
    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        explore_keys.append("beta_side")
    if "switch" in enabled:
        explore_keys.append("beta_switch")
    if "class" in enabled:
        explore_keys.extend(["beta_class1", "beta_class2", "beta_class3"])

    prepared = prepare_exploration_data(trials, geom, model_spec=spec, param_keys=explore_keys)
    param_array = np.array([float(explore_params[k]) for k in explore_keys], dtype=np.float64)
    return negll_exploration_batch(param_array, prepared)


def negll_stopping_trial_wrapper(
    stop_params: dict,
    D_seq_list: list[np.ndarray],
) -> float:
    """Convenience: compute stopping NLL using the batch numba backend.

    Maintains the same API as the removed model/loss.py negll_stopping().
    """
    from .constants import STOP_BOUNDS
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
    """Internal: convert D_seq list to padded arrays matching prepare_stopping_data format."""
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

    Maintains the same API as the removed model/loss.py negll_choice().
    """
    from .constants import CHOICE_BOUNDS
    CHOICE_KEYS_LOCAL = list(CHOICE_BOUNDS.keys())  # ["beta_choice_v", "beta_choice_u"]
    spec = normalize_model_spec(model_spec)

    n_trials = len(final_states)
    final_mu_path = np.empty((n_trials, _PATH_COUNT), dtype=np.float64)
    final_sigma_path = np.empty((n_trials, _PATH_COUNT), dtype=np.float64)
    for trial_idx, (mu_path, sigma_path) in enumerate(final_states):
        final_mu_path[trial_idx] = as_float64_vector(mu_path, _PATH_COUNT, "mu_path")
        final_sigma_path[trial_idx] = as_float64_vector(sigma_path, _PATH_COUNT, "sigma_path")

    prepared = {
        "final_mu_path": final_mu_path,
        "final_sigma_path": final_sigma_path,
        "chosen_indices": np.array(chosen_indices, dtype=np.int64),
        "trial_ids": np.arange(n_trials, dtype=np.int64),
        "model_spec": spec,
    }
    param_array = np.array([float(choice_params[k]) for k in CHOICE_KEYS_LOCAL], dtype=np.float64)
    return negll_choice_batch(param_array, prepared)
