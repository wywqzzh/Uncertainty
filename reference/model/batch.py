from __future__ import annotations

from typing import Any

import numpy as np
from joblib import Parallel, delayed

from .forward import compute_D_seq
from .geometry import LEGAL_PATHS
from .utils import (
    EXP_CLIP,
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
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


PARALLEL_BACKEND = "loky"
_NODE_COUNT = 14
_PATH_COUNT = 8
_MIN_VAR = 1e-16
_PROB_EPS = 1e-12
_ZSCORE_EPS = 1e-12
EXPLORE_FIXED_MU_PRIOR = 3.5
EXPLORE_FIXED_PARAMS = {"mu_prior": EXPLORE_FIXED_MU_PRIOR}

NORM_RAW = 0
NORM_GLOBAL = 1
NORM_STEPWISE = 2

UPDATE_SINGLE = 0
UPDATE_INIT_SIGMA = 1
UPDATE_SEPARATE = 2


_EXPLORATION_PARAM_ORDER = (
    "sigma_prior",
    "sigma_obs_init",
    "alpha_obs_init",
    "sigma_obs_explore",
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


def _norm_mode_id(normalization: str) -> int:
    mode = str(normalization).lower()
    if mode == "raw":
        return NORM_RAW
    if mode == "global_scaling":
        return NORM_GLOBAL
    if mode == "stepwise_zscore":
        return NORM_STEPWISE
    raise ValueError(f"Unknown normalization mode {normalization!r}.")


def _update_mode_id(update_mode: str) -> int:
    mode = str(update_mode).lower()
    if mode == "single":
        return UPDATE_SINGLE
    if mode == "init_sigma":
        return UPDATE_INIT_SIGMA
    if mode == "separate":
        return UPDATE_SEPARATE
    raise ValueError(f"Unknown update_mode {update_mode!r}.")


def _rowwise_zscore_numpy(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    mean = np.mean(array, axis=1, keepdims=True)
    std = np.std(array, axis=1, keepdims=True)
    safe_std = np.where(std <= _ZSCORE_EPS, 1.0, std)
    z = (array - mean) / safe_std
    return np.where(std <= _ZSCORE_EPS, 0.0, z)


def _expand_explore_params_from_array(param_array: np.ndarray, prepared: dict[str, Any]) -> np.ndarray:
    spec = normalize_model_spec(prepared["model_spec"])
    params = np.zeros(len(_EXPLORATION_PARAM_ORDER), dtype=np.float64)
    param_dict = dict(zip(prepared["param_keys"], np.asarray(param_array, dtype=np.float64).tolist(), strict=True))
    params[0] = float(param_dict["sigma_prior"])
    if spec["update_mode"] == "single":
        params[1] = float(param_dict["sigma_obs"])
        params[2] = float(param_dict["alpha_obs"])
        params[3] = float(param_dict["sigma_obs"])
        params[4] = float(param_dict["alpha_obs"])
    elif spec["update_mode"] == "init_sigma":
        params[1] = float(param_dict["sigma_obs_init"])
        params[2] = float(param_dict["alpha_obs"])
        params[3] = float(param_dict["sigma_obs_explore"])
        params[4] = float(param_dict["alpha_obs"])
    else:
        params[1] = float(param_dict["sigma_obs_init"])
        params[2] = float(param_dict["alpha_obs_init"])
        params[3] = float(param_dict["sigma_obs_explore"])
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
    d_seq_list = [compute_D_seq(traj["mu_path_traj"], traj["sigma_path_traj"]) for traj in belief_trajs]
    n_trials = len(d_seq_list)
    lengths = [int(d_seq.shape[0]) for d_seq in d_seq_list]
    l_max = max(lengths, default=0)
    d_padded = np.zeros((n_trials, l_max), dtype=np.float64)
    active_mask = np.zeros((n_trials, l_max), dtype=bool)
    labels = np.zeros((n_trials, l_max), dtype=np.int64)
    trial_ids = np.arange(n_trials, dtype=np.int64)
    for trial_idx, d_seq in enumerate(d_seq_list):
        d_values = np.asarray(d_seq, dtype=np.float64)
        length = d_values.shape[0]
        d_padded[trial_idx, :length] = d_values
        active_mask[trial_idx, :length] = True
        labels[trial_idx, length - 1] = 1
    return {"D_padded": d_padded, "active_mask": active_mask, "labels": labels, "trial_ids": trial_ids}


def prepare_choice_data(
    trials: list[dict],
    belief_trajs: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    spec = normalize_model_spec(model_spec)
    if len(trials) != len(belief_trajs):
        raise ValueError("trials and belief_trajs must have the same length.")
    legal_paths = list(geom.get("legal_paths", LEGAL_PATHS))
    path_to_index = {path: idx for idx, path in enumerate(legal_paths)}
    n_trials = len(trials)
    final_mu_path = np.empty((n_trials, _PATH_COUNT), dtype=np.float64)
    final_sigma_path = np.empty((n_trials, _PATH_COUNT), dtype=np.float64)
    chosen_indices = np.empty(n_trials, dtype=np.int64)
    trial_ids = np.empty(n_trials, dtype=np.int64)
    for trial_idx, (trial, traj) in enumerate(zip(trials, belief_trajs, strict=True)):
        final_mu_path[trial_idx] = as_float64_vector(traj["mu_path_traj"][-1], _PATH_COUNT, "mu_path")
        final_sigma_path[trial_idx] = as_float64_vector(traj["sigma_path_traj"][-1], _PATH_COUNT, "sigma_path")
        chosen_indices[trial_idx] = path_to_index[normalize_path(trial["chosen_path"])]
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


def _slice_prepared(prepared: dict[str, Any], start: int, end: int, row_keys: set[str]) -> dict[str, Any]:
    chunk: dict[str, Any] = {}
    for key, value in prepared.items():
        if key in row_keys:
            chunk[key] = np.asarray(value[start:end])
        else:
            chunk[key] = value
    return chunk


def negll_exploration_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    full = _expand_explore_params_from_array(param_array, prepared)
    sigma_prior, sigma_obs_init, alpha_obs_init, sigma_obs_explore, alpha_obs_explore, beta_v, beta_u, beta_d, beta_side, beta_switch, beta_class1, beta_class2, beta_class3 = full.tolist()
    spec = normalize_model_spec(prepared["model_spec"])
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    norm_id = _norm_mode_id(spec["normalization"])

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
    noise_sq_init = (sigma_obs_init ** 2) * np.exp(np.clip(alpha_obs_init * dist_sq_to_nodes[0], a_min=None, a_max=EXP_CLIP))
    prior_sq = np.square(sigma)
    sigma_sq_new = 1.0 / (1.0 / np.clip(prior_sq, _MIN_VAR, None) + 1.0 / np.clip(noise_sq_init[None, :], _MIN_VAR, None))
    mu = sigma_sq_new * (mu / np.clip(prior_sq, _MIN_VAR, None) + node_rewards / np.clip(noise_sq_init[None, :], _MIN_VAR, None))
    sigma = np.sqrt(np.clip(sigma_sq_new, _MIN_VAR, None))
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
        noise_sq = (sigma_obs_explore ** 2) * np.exp(
            np.clip(alpha_obs_explore * dist_sq_to_nodes[fixation_nodes], a_min=None, a_max=EXP_CLIP)
        )
        prior_sq = np.clip(np.square(sigma[active_trials]), _MIN_VAR, None)
        sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / np.clip(noise_sq, _MIN_VAR, None))
        mu[active_trials] = sigma_sq_new * (mu[active_trials] / prior_sq + node_rewards[active_trials] / np.clip(noise_sq, _MIN_VAR, None))
        sigma[active_trials] = np.sqrt(np.clip(sigma_sq_new, _MIN_VAR, None))
        current_fix[active_trials] = fixation_nodes

    global_mean = np.zeros(3, dtype=np.float64)
    global_std = np.ones(3, dtype=np.float64)
    if norm_id == NORM_GLOBAL:
        stacked = np.stack([mu_feat[active_mask], sigma_feat[active_mask], dist_feat[active_mask]], axis=1)
        # active_mask selects trial-step pairs -> shape (k,14); need reshape to (14k,3)
        feat_matrix = np.concatenate(
            [mu_feat[active_mask].reshape(-1, 1), sigma_feat[active_mask].reshape(-1, 1), dist_feat[active_mask].reshape(-1, 1)],
            axis=1,
        )
        global_mean = feat_matrix.mean(axis=0)
        global_std = feat_matrix.std(axis=0)

    negll = 0.0
    for trial_idx in range(n_trials):
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue
            if norm_id == NORM_RAW:
                mu_vec = mu_feat[trial_idx, step_idx]
                sigma_vec = sigma_feat[trial_idx, step_idx]
                dist_vec = dist_feat[trial_idx, step_idx]
            elif norm_id == NORM_STEPWISE:
                mu_vec = _rowwise_zscore_numpy(mu_feat[trial_idx, step_idx][None, :])[0]
                sigma_vec = _rowwise_zscore_numpy(sigma_feat[trial_idx, step_idx][None, :])[0]
                dist_vec = _rowwise_zscore_numpy(dist_feat[trial_idx, step_idx][None, :])[0]
            else:
                mu_vec = (mu_feat[trial_idx, step_idx] - global_mean[0]) / (global_std[0] if global_std[0] > _ZSCORE_EPS else 1.0)
                sigma_vec = (sigma_feat[trial_idx, step_idx] - global_mean[1]) / (global_std[1] if global_std[1] > _ZSCORE_EPS else 1.0)
                dist_vec = (dist_feat[trial_idx, step_idx] - global_mean[2]) / (global_std[2] if global_std[2] > _ZSCORE_EPS else 1.0)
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
                    logits = logits + beta_switch * (side_left_mask != current_left).astype(np.float64)
            if use_class:
                logits = logits + beta_class1 * (class_index == 0).astype(np.float64)
                logits = logits + beta_class2 * (class_index == 1).astype(np.float64)
                logits = logits + beta_class3 * (class_index == 2).astype(np.float64)
            max_logit = np.max(logits)
            exp_logits = np.exp(np.clip(logits - max_logit, a_min=None, a_max=EXP_CLIP))
            negll += np.log(np.sum(exp_logits)) + max_logit - logits[target_index[trial_idx, step_idx]]
    return float(negll)


@njit(cache=True)
def _compute_stepwise_zscore_numba(values: np.ndarray, out: np.ndarray) -> None:
    n = values.shape[0]
    mean = 0.0
    for i in range(n):
        mean += values[i]
    mean /= n
    var = 0.0
    for i in range(n):
        diff = values[i] - mean
        var += diff * diff
    var /= n
    std = np.sqrt(var)
    if std <= _ZSCORE_EPS:
        for i in range(n):
            out[i] = 0.0
    else:
        for i in range(n):
            out[i] = (values[i] - mean) / std


@njit(cache=True)
def _negll_exploration_kernel(
    sigma_prior: float,
    sigma_obs_init: float,
    alpha_obs_init: float,
    sigma_obs_explore: float,
    alpha_obs_explore: float,
    beta_v: float,
    beta_u: float,
    beta_d: float,
    beta_side: float,
    beta_switch: float,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
    norm_id: int,
    use_side: int,
    use_switch: int,
    use_class: int,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    active_mask: np.ndarray,
    target_index: np.ndarray,
    dist_to_nodes: np.ndarray,
    dist_sq_to_nodes: np.ndarray,
    side_left_mask: np.ndarray,
    position_class_index: np.ndarray,
) -> float:
    n_trials, t_max = fix_padded.shape
    mu = np.empty((n_trials, _NODE_COUNT), dtype=np.float64)
    sigma = np.empty((n_trials, _NODE_COUNT), dtype=np.float64)
    current_fix = np.zeros(n_trials, dtype=np.int64)
    mu_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    sigma_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    dist_feat = np.zeros((n_trials, t_max, _NODE_COUNT), dtype=np.float64)
    current_fix_before = np.zeros((n_trials, t_max), dtype=np.int64)

    for trial_idx in range(n_trials):
        for node_idx in range(_NODE_COUNT):
            mu[trial_idx, node_idx] = EXPLORE_FIXED_MU_PRIOR
            sigma[trial_idx, node_idx] = sigma_prior

    # init update from O
    for trial_idx in range(n_trials):
        for node_idx in range(_NODE_COUNT):
            noise_sq = (sigma_obs_init * sigma_obs_init) * np.exp(min(alpha_obs_init * dist_sq_to_nodes[0, node_idx], EXP_CLIP))
            prior_sq = sigma[trial_idx, node_idx] * sigma[trial_idx, node_idx]
            sigma_sq_new = 1.0 / (1.0 / max(prior_sq, _MIN_VAR) + 1.0 / max(noise_sq, _MIN_VAR))
            mu[trial_idx, node_idx] = sigma_sq_new * (
                mu[trial_idx, node_idx] / max(prior_sq, _MIN_VAR) + node_rewards[trial_idx, node_idx] / max(noise_sq, _MIN_VAR)
            )
            sigma[trial_idx, node_idx] = np.sqrt(max(sigma_sq_new, _MIN_VAR))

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
                noise_sq = (sigma_obs_explore * sigma_obs_explore) * np.exp(min(alpha_obs_explore * dist_sq_to_nodes[fixation_node, node_idx], EXP_CLIP))
                prior_sq = sigma[trial_idx, node_idx] * sigma[trial_idx, node_idx]
                sigma_sq_new = 1.0 / (1.0 / max(prior_sq, _MIN_VAR) + 1.0 / max(noise_sq, _MIN_VAR))
                mu[trial_idx, node_idx] = sigma_sq_new * (
                    mu[trial_idx, node_idx] / max(prior_sq, _MIN_VAR) + node_rewards[trial_idx, node_idx] / max(noise_sq, _MIN_VAR)
                )
                sigma[trial_idx, node_idx] = np.sqrt(max(sigma_sq_new, _MIN_VAR))
            current_fix[trial_idx] = fixation_node

    global_mean = np.zeros(3, dtype=np.float64)
    global_std = np.ones(3, dtype=np.float64)
    if norm_id == NORM_GLOBAL:
        count = 0.0
        sum_mu = 0.0
        sum_sigma = 0.0
        sum_dist = 0.0
        sumsq_mu = 0.0
        sumsq_sigma = 0.0
        sumsq_dist = 0.0
        for trial_idx in range(n_trials):
            for step_idx in range(t_max):
                if not active_mask[trial_idx, step_idx]:
                    continue
                for node_idx in range(_NODE_COUNT):
                    mu_val = mu_feat[trial_idx, step_idx, node_idx]
                    sigma_val = sigma_feat[trial_idx, step_idx, node_idx]
                    dist_val = dist_feat[trial_idx, step_idx, node_idx]
                    sum_mu += mu_val
                    sum_sigma += sigma_val
                    sum_dist += dist_val
                    sumsq_mu += mu_val * mu_val
                    sumsq_sigma += sigma_val * sigma_val
                    sumsq_dist += dist_val * dist_val
                    count += 1.0
        if count > 0.0:
            global_mean[0] = sum_mu / count
            global_mean[1] = sum_sigma / count
            global_mean[2] = sum_dist / count
            global_std[0] = np.sqrt(max(sumsq_mu / count - global_mean[0] * global_mean[0], 0.0))
            global_std[1] = np.sqrt(max(sumsq_sigma / count - global_mean[1] * global_mean[1], 0.0))
            global_std[2] = np.sqrt(max(sumsq_dist / count - global_mean[2] * global_mean[2], 0.0))

    negll = 0.0
    mu_work = np.empty(_NODE_COUNT, dtype=np.float64)
    sigma_work = np.empty(_NODE_COUNT, dtype=np.float64)
    dist_work = np.empty(_NODE_COUNT, dtype=np.float64)
    logits = np.empty(_NODE_COUNT, dtype=np.float64)
    switch_work = np.empty(_NODE_COUNT, dtype=np.float64)
    for trial_idx in range(n_trials):
        for step_idx in range(t_max):
            if not active_mask[trial_idx, step_idx]:
                continue
            if norm_id == NORM_RAW:
                for node_idx in range(_NODE_COUNT):
                    mu_work[node_idx] = mu_feat[trial_idx, step_idx, node_idx]
                    sigma_work[node_idx] = sigma_feat[trial_idx, step_idx, node_idx]
                    dist_work[node_idx] = dist_feat[trial_idx, step_idx, node_idx]
            elif norm_id == NORM_STEPWISE:
                _compute_stepwise_zscore_numba(mu_feat[trial_idx, step_idx], mu_work)
                _compute_stepwise_zscore_numba(sigma_feat[trial_idx, step_idx], sigma_work)
                _compute_stepwise_zscore_numba(dist_feat[trial_idx, step_idx], dist_work)
            else:
                for node_idx in range(_NODE_COUNT):
                    mu_work[node_idx] = 0.0 if global_std[0] <= _ZSCORE_EPS else (mu_feat[trial_idx, step_idx, node_idx] - global_mean[0]) / global_std[0]
                    sigma_work[node_idx] = 0.0 if global_std[1] <= _ZSCORE_EPS else (sigma_feat[trial_idx, step_idx, node_idx] - global_mean[1]) / global_std[1]
                    dist_work[node_idx] = 0.0 if global_std[2] <= _ZSCORE_EPS else (dist_feat[trial_idx, step_idx, node_idx] - global_mean[2]) / global_std[2]
            current_fixation = current_fix_before[trial_idx, step_idx]
            current_left = 0.0
            if current_fixation != 0:
                current_left = side_left_mask[current_fixation - 1]
            max_logit = -1e300
            for node_idx in range(_NODE_COUNT):
                logits[node_idx] = beta_v * mu_work[node_idx] + beta_u * sigma_work[node_idx] - beta_d * dist_work[node_idx]
                if use_side == 1:
                    logits[node_idx] += beta_side * side_left_mask[node_idx]
                if use_switch == 1 and current_fixation != 0:
                    if side_left_mask[node_idx] != current_left:
                        logits[node_idx] += beta_switch
                if use_class == 1:
                    if position_class_index[node_idx] == 0:
                        logits[node_idx] += beta_class1
                    elif position_class_index[node_idx] == 1:
                        logits[node_idx] += beta_class2
                    elif position_class_index[node_idx] == 2:
                        logits[node_idx] += beta_class3
                if logits[node_idx] > max_logit:
                    max_logit = logits[node_idx]
            sum_exp = 0.0
            for node_idx in range(_NODE_COUNT):
                sum_exp += np.exp(min(logits[node_idx] - max_logit, EXP_CLIP))
            negll += np.log(sum_exp) + max_logit - logits[target_index[trial_idx, step_idx]]
    return negll


def negll_exploration_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    _validate_backend("numba")
    full = _expand_explore_params_from_array(param_array, prepared)
    spec = normalize_model_spec(prepared["model_spec"])
    use_side, use_switch, use_class = bias_flags_from_spec(spec)
    return float(
        _negll_exploration_kernel(
            float(full[0]), float(full[1]), float(full[2]), float(full[3]), float(full[4]),
            float(full[5]), float(full[6]), float(full[7]), float(full[8]), float(full[9]),
            float(full[10]), float(full[11]), float(full[12]),
            _norm_mode_id(spec["normalization"]),
            1 if use_side else 0,
            1 if use_switch else 0,
            1 if use_class else 0,
            np.asarray(prepared["node_rewards"], dtype=np.float64),
            np.asarray(prepared["fix_padded"], dtype=np.int64),
            np.asarray(prepared["active_mask"], dtype=np.bool_),
            np.asarray(prepared["target_index"], dtype=np.int64),
            np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
            np.asarray(prepared["dist_sq_to_nodes"], dtype=np.float64),
            np.asarray(prepared["side_left_mask"], dtype=np.float64),
            np.asarray(prepared["position_class_index"], dtype=np.int64),
        )
    )


def negll_stopping_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    theta_stop, beta_s = np.asarray(param_array, dtype=np.float64).tolist()
    d_padded = np.asarray(prepared["D_padded"], dtype=np.float64)
    active_mask = np.asarray(prepared["active_mask"], dtype=bool)
    labels = np.asarray(prepared["labels"], dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-beta_s * (d_padded - theta_stop)))
    probs = np.clip(probs, LOG_EPS, 1.0 - LOG_EPS)
    ll = labels * np.log(probs) + (1.0 - labels) * np.log1p(-probs)
    return float(-np.sum(ll[active_mask]))


@njit(cache=True)
def _negll_stopping_kernel(theta_stop: float, beta_s: float, d_padded: np.ndarray, active_mask: np.ndarray, labels: np.ndarray) -> float:
    negll = 0.0
    n_trials, l_max = d_padded.shape
    for trial_idx in range(n_trials):
        for step_idx in range(l_max):
            if not active_mask[trial_idx, step_idx]:
                continue
            z = beta_s * (d_padded[trial_idx, step_idx] - theta_stop)
            if z >= 0.0:
                exp_term = np.exp(-z)
                prob = 1.0 / (1.0 + exp_term)
            else:
                exp_term = np.exp(z)
                prob = exp_term / (1.0 + exp_term)
            if prob < LOG_EPS:
                prob = LOG_EPS
            elif prob > 1.0 - LOG_EPS:
                prob = 1.0 - LOG_EPS
            if labels[trial_idx, step_idx] == 1:
                negll -= np.log(prob)
            else:
                negll -= np.log(1.0 - prob)
    return negll


def negll_stopping_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    return float(_negll_stopping_kernel(float(params[0]), float(params[1]), np.asarray(prepared["D_padded"], dtype=np.float64), np.asarray(prepared["active_mask"], dtype=np.bool_), np.asarray(prepared["labels"], dtype=np.int64)))


def negll_choice_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    beta_choice_v, beta_choice_u = np.asarray(param_array, dtype=np.float64).tolist()
    final_mu_path = np.asarray(prepared["final_mu_path"], dtype=np.float64)
    final_sigma_path = np.asarray(prepared["final_sigma_path"], dtype=np.float64)
    chosen_indices = np.asarray(prepared["chosen_indices"], dtype=np.int64)
    spec = normalize_model_spec(prepared["model_spec"])
    norm_id = _norm_mode_id(spec["normalization"])
    global_mean = np.zeros(2, dtype=np.float64)
    global_std = np.ones(2, dtype=np.float64)
    if norm_id == NORM_GLOBAL:
        feat_matrix = np.concatenate([final_mu_path.reshape(-1, 1), final_sigma_path.reshape(-1, 1)], axis=1)
        global_mean = feat_matrix.mean(axis=0)
        global_std = feat_matrix.std(axis=0)
    negll = 0.0
    for trial_idx in range(final_mu_path.shape[0]):
        if norm_id == NORM_RAW:
            mu_vec = final_mu_path[trial_idx]
            sigma_vec = final_sigma_path[trial_idx]
        elif norm_id == NORM_STEPWISE:
            mu_vec = _rowwise_zscore_numpy(final_mu_path[trial_idx][None, :])[0]
            sigma_vec = _rowwise_zscore_numpy(final_sigma_path[trial_idx][None, :])[0]
        else:
            mu_vec = (final_mu_path[trial_idx] - global_mean[0]) / (global_std[0] if global_std[0] > _ZSCORE_EPS else 1.0)
            sigma_vec = (final_sigma_path[trial_idx] - global_mean[1]) / (global_std[1] if global_std[1] > _ZSCORE_EPS else 1.0)
            if global_std[0] <= _ZSCORE_EPS:
                mu_vec = np.zeros_like(mu_vec)
            if global_std[1] <= _ZSCORE_EPS:
                sigma_vec = np.zeros_like(sigma_vec)
        logits = beta_choice_v * mu_vec + beta_choice_u * sigma_vec
        max_logit = np.max(logits)
        exp_logits = np.exp(np.clip(logits - max_logit, a_min=None, a_max=EXP_CLIP))
        negll += np.log(np.sum(exp_logits)) + max_logit - logits[chosen_indices[trial_idx]]
    return float(negll)


@njit(cache=True)
def _negll_choice_kernel(beta_choice_v: float, beta_choice_u: float, norm_id: int, final_mu_path: np.ndarray, final_sigma_path: np.ndarray, chosen_indices: np.ndarray) -> float:
    n_trials = final_mu_path.shape[0]
    global_mean_mu = 0.0
    global_mean_sigma = 0.0
    global_std_mu = 1.0
    global_std_sigma = 1.0
    if norm_id == NORM_GLOBAL:
        count = n_trials * _PATH_COUNT
        sum_mu = 0.0
        sum_sigma = 0.0
        sumsq_mu = 0.0
        sumsq_sigma = 0.0
        for trial_idx in range(n_trials):
            for path_idx in range(_PATH_COUNT):
                mu_val = final_mu_path[trial_idx, path_idx]
                sigma_val = final_sigma_path[trial_idx, path_idx]
                sum_mu += mu_val
                sum_sigma += sigma_val
                sumsq_mu += mu_val * mu_val
                sumsq_sigma += sigma_val * sigma_val
        global_mean_mu = sum_mu / count
        global_mean_sigma = sum_sigma / count
        global_std_mu = np.sqrt(max(sumsq_mu / count - global_mean_mu * global_mean_mu, 0.0))
        global_std_sigma = np.sqrt(max(sumsq_sigma / count - global_mean_sigma * global_mean_sigma, 0.0))
    logits = np.empty(_PATH_COUNT, dtype=np.float64)
    mu_work = np.empty(_PATH_COUNT, dtype=np.float64)
    sigma_work = np.empty(_PATH_COUNT, dtype=np.float64)
    negll = 0.0
    for trial_idx in range(n_trials):
        if norm_id == NORM_RAW:
            for path_idx in range(_PATH_COUNT):
                mu_work[path_idx] = final_mu_path[trial_idx, path_idx]
                sigma_work[path_idx] = final_sigma_path[trial_idx, path_idx]
        elif norm_id == NORM_STEPWISE:
            _compute_stepwise_zscore_numba(final_mu_path[trial_idx], mu_work)
            _compute_stepwise_zscore_numba(final_sigma_path[trial_idx], sigma_work)
        else:
            for path_idx in range(_PATH_COUNT):
                mu_work[path_idx] = 0.0 if global_std_mu <= _ZSCORE_EPS else (final_mu_path[trial_idx, path_idx] - global_mean_mu) / global_std_mu
                sigma_work[path_idx] = 0.0 if global_std_sigma <= _ZSCORE_EPS else (final_sigma_path[trial_idx, path_idx] - global_mean_sigma) / global_std_sigma
        max_logit = -1e300
        for path_idx in range(_PATH_COUNT):
            logits[path_idx] = beta_choice_v * mu_work[path_idx] + beta_choice_u * sigma_work[path_idx]
            if logits[path_idx] > max_logit:
                max_logit = logits[path_idx]
        sum_exp = 0.0
        for path_idx in range(_PATH_COUNT):
            sum_exp += np.exp(min(logits[path_idx] - max_logit, EXP_CLIP))
        negll += np.log(sum_exp) + max_logit - logits[chosen_indices[trial_idx]]
    return negll


def negll_choice_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    spec = normalize_model_spec(prepared["model_spec"])
    return float(_negll_choice_kernel(float(params[0]), float(params[1]), _norm_mode_id(spec["normalization"]), np.asarray(prepared["final_mu_path"], dtype=np.float64), np.asarray(prepared["final_sigma_path"], dtype=np.float64), np.asarray(prepared["chosen_indices"], dtype=np.int64)))


def _negll_exploration_chunk(param_array: np.ndarray, chunk_prepared: dict[str, Any], backend: str) -> float:
    if backend == "numba":
        return negll_exploration_batch_numba(param_array, chunk_prepared)
    return negll_exploration_batch_numpy(param_array, chunk_prepared)


def _negll_stopping_chunk(param_array: np.ndarray, chunk_prepared: dict[str, Any], backend: str) -> float:
    if backend == "numba":
        return negll_stopping_batch_numba(param_array, chunk_prepared)
    return negll_stopping_batch_numpy(param_array, chunk_prepared)


def _negll_choice_chunk(param_array: np.ndarray, chunk_prepared: dict[str, Any], backend: str) -> float:
    if backend == "numba":
        return negll_choice_batch_numba(param_array, chunk_prepared)
    return negll_choice_batch_numpy(param_array, chunk_prepared)


def negll_exploration_batch(param_array: np.ndarray, prepared: dict[str, Any], backend: str = "numba", n_jobs: int = 1) -> float:
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    spec = normalize_model_spec(prepared["model_spec"])
    if spec["normalization"] == "global_scaling" or int(n_jobs) <= 1 or prepared["node_rewards"].shape[0] <= 1:
        return _negll_exploration_chunk(params, prepared, backend_name)
    row_keys = {"node_rewards", "fix_padded", "active_mask", "target_index", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["node_rewards"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=PARALLEL_BACKEND)(
        delayed(_negll_exploration_chunk)(params, _slice_prepared(prepared, start, end, row_keys), backend_name)
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


def negll_stopping_batch(param_array: np.ndarray, prepared: dict[str, Any], backend: str = "numba", n_jobs: int = 1) -> float:
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    if int(n_jobs) <= 1 or prepared["D_padded"].shape[0] <= 1:
        return _negll_stopping_chunk(params, prepared, backend_name)
    row_keys = {"D_padded", "active_mask", "labels", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["D_padded"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=PARALLEL_BACKEND)(
        delayed(_negll_stopping_chunk)(params, _slice_prepared(prepared, start, end, row_keys), backend_name)
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


def negll_choice_batch(param_array: np.ndarray, prepared: dict[str, Any], backend: str = "numba", n_jobs: int = 1) -> float:
    backend_name = _validate_backend(backend)
    params = np.asarray(param_array, dtype=np.float64)
    spec = normalize_model_spec(prepared["model_spec"])
    if spec["normalization"] == "global_scaling" or int(n_jobs) <= 1 or prepared["final_mu_path"].shape[0] <= 1:
        return _negll_choice_chunk(params, prepared, backend_name)
    row_keys = {"final_mu_path", "final_sigma_path", "chosen_indices", "trial_ids"}
    bounds = _chunk_bounds(int(prepared["final_mu_path"].shape[0]), int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=PARALLEL_BACKEND)(
        delayed(_negll_choice_chunk)(params, _slice_prepared(prepared, start, end, row_keys), backend_name)
        for start, end in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))
