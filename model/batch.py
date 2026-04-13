from __future__ import annotations

from typing import Any

import numpy as np
from joblib import Parallel, delayed

from .forward import compute_D_seq
from .geometry import LEGAL_PATHS
from .utils import EXP_CLIP, LOG_EPS, as_fixation_list, as_float64_vector, normalize_path

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - 当前环境默认会安装 numba，这里只保留回退。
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
EXPLORE_FIXED_PARAMS = {
    "mu_prior": EXPLORE_FIXED_MU_PRIOR,
}


def _rowwise_zscore_numpy(values: np.ndarray) -> np.ndarray:
    """Z-score each decision set independently along axis 1."""
    array = np.asarray(values, dtype=np.float64)
    mean = np.mean(array, axis=1, keepdims=True)
    std = np.std(array, axis=1, keepdims=True)
    safe_std = np.where(std <= _ZSCORE_EPS, 1.0, std)
    z = (array - mean) / safe_std
    return np.where(std <= _ZSCORE_EPS, 0.0, z)


def prepare_exploration_data(trials: list[dict], geom: dict) -> dict[str, Any]:
    """把 exploration 阶段的 trial 列表预处理成可重复复用的批量数组。

    这里的目标是把优化器每次 objective 评估所需的信息，尽量都变成固定 shape 的
    ndarray，从而避免在 `scipy.optimize` 的每次回调里反复做：
    - list/dict 解包
    - shape 检查
    - fixation 序列 padding
    - 距离矩阵切片
    """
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

    # exploration 打分用的是线性距离，观测噪声用的是距离平方。两者都预存起来，
    # 这样 objective 评估时只需要按当前 fixation 做一次 gather。
    dist_to_nodes = np.asarray(dist_matrix[:, 1:15], dtype=np.float64)
    dist_sq_to_nodes = np.square(dist_to_nodes, dtype=np.float64)
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)
    class1_mask = (position_class_index == 0).astype(np.float64)
    class2_mask = (position_class_index == 1).astype(np.float64)
    class3_mask = (position_class_index == 2).astype(np.float64)

    return {
        "node_rewards": node_rewards,
        "fix_padded": fix_padded,
        "active_mask": active_mask,
        "target_index": target_index,
        "dist_to_nodes": dist_to_nodes,
        "dist_sq_to_nodes": dist_sq_to_nodes,
        "side_left_mask": side_left_mask,
        "class1_mask": class1_mask,
        "class2_mask": class2_mask,
        "class3_mask": class3_mask,
        "path_indices": path_indices,
        "trial_ids": trial_ids,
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


def prepare_choice_data(trials: list[dict], belief_trajs: list[dict], geom: dict) -> dict[str, Any]:
    """把 choice 阶段整理成最终路径 belief 的矩阵形式。"""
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


def _row_logsumexp_numpy(logits: np.ndarray) -> np.ndarray:
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    exp_logits = np.exp(np.clip(shifted, a_min=None, a_max=EXP_CLIP))
    denom = exp_logits.sum(axis=1)
    if np.any(denom <= 0.0) or not np.all(np.isfinite(denom)):
        raise FloatingPointError("row-wise softmax normalization produced invalid values.")
    return np.log(denom) + max_logits[:, 0]


def negll_exploration_batch_numpy(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """NumPy 版 exploration 批量负对数似然。"""
    params = np.asarray(param_array, dtype=np.float64)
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
    ) = params.tolist()
    mu_prior = EXPLORE_FIXED_MU_PRIOR

    node_rewards = np.asarray(prepared["node_rewards"], dtype=np.float64)
    fix_padded = np.asarray(prepared["fix_padded"], dtype=np.int64)
    active_mask = np.asarray(prepared["active_mask"], dtype=bool)
    target_index = np.asarray(prepared["target_index"], dtype=np.int64)
    dist_to_nodes = np.asarray(prepared["dist_to_nodes"], dtype=np.float64)
    dist_sq_to_nodes = np.asarray(prepared["dist_sq_to_nodes"], dtype=np.float64)
    side_left_mask = np.asarray(prepared["side_left_mask"], dtype=np.float64)
    class1_mask = np.asarray(prepared["class1_mask"], dtype=np.float64)
    class2_mask = np.asarray(prepared["class2_mask"], dtype=np.float64)
    class3_mask = np.asarray(prepared["class3_mask"], dtype=np.float64)

    n_trials = node_rewards.shape[0]
    if n_trials == 0:
        return 0.0

    sigma_min_init_sq = float(sigma_min_init) ** 2
    sigma_min_explore_sq = float(sigma_min_explore) ** 2
    prior_sq = max(float(sigma_prior) ** 2, _MIN_VAR)
    center_noise_sq = sigma_min_init_sq * np.exp(
        np.clip(float(alpha_obs_init) * dist_sq_to_nodes[0], a_min=None, a_max=EXP_CLIP)
    )
    center_noise_sq = np.clip(center_noise_sq, _MIN_VAR, None)
    sigma_sq = 1.0 / (1.0 / prior_sq + 1.0 / center_noise_sq)
    mu = sigma_sq[None, :] * (float(mu_prior) / prior_sq + node_rewards / center_noise_sq[None, :])
    sigma = np.broadcast_to(np.sqrt(np.clip(sigma_sq, _MIN_VAR, None)), (n_trials, _NODE_COUNT)).copy()
    current_fix = np.zeros(n_trials, dtype=np.int64)

    negll = 0.0
    t_max = fix_padded.shape[1]
    for step_idx in range(t_max):
        active = active_mask[:, step_idx]
        if not np.any(active):
            continue

        active_idx = np.flatnonzero(active)
        mu_active = mu[active_idx]
        sigma_active = sigma[active_idx]
        dist_active = dist_to_nodes[current_fix[active_idx]]
        mu_z = _rowwise_zscore_numpy(mu_active)
        sigma_z = _rowwise_zscore_numpy(sigma_active)
        dist_z = _rowwise_zscore_numpy(dist_active)
        logits = (
            float(beta_v) * mu_z
            + float(beta_u) * sigma_z
            - float(beta_d) * dist_z
            + float(beta_side) * side_left_mask[None, :]
            + float(beta_switch)
            * np.not_equal(
                side_left_mask[None, :],
                np.where(current_fix[active_idx, None] == 0, side_left_mask[None, :], side_left_mask[current_fix[active_idx] - 1, None]),
            ).astype(np.float64)
            + float(beta_class1) * class1_mask[None, :]
            + float(beta_class2) * class2_mask[None, :]
            + float(beta_class3) * class3_mask[None, :]
        )
        target = target_index[active_idx, step_idx]
        log_norm = _row_logsumexp_numpy(logits)
        negll += float(np.sum(log_norm - logits[np.arange(target.shape[0]), target]))

        fixation_batch = fix_padded[active_idx, step_idx]
        noise_sq = sigma_min_explore_sq * np.exp(
            np.clip(
                float(alpha_obs_explore) * dist_sq_to_nodes[fixation_batch],
                a_min=None,
                a_max=EXP_CLIP,
            )
        )
        noise_sq = np.clip(noise_sq, _MIN_VAR, None)
        prior_sq_active = np.clip(np.square(sigma_active, dtype=np.float64), _MIN_VAR, None)
        sigma_sq_new = 1.0 / (1.0 / prior_sq_active + 1.0 / noise_sq)
        mu_new = sigma_sq_new * (mu_active / prior_sq_active + node_rewards[active_idx] / noise_sq)
        sigma_new = np.sqrt(np.clip(sigma_sq_new, _MIN_VAR, None))

        mu[active_idx] = mu_new
        sigma[active_idx] = sigma_new
        current_fix[active_idx] = fixation_batch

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
    probs = np.clip(probs, _PROB_EPS, 1.0 - _PROB_EPS)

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

    mu_path_z = _rowwise_zscore_numpy(final_mu_path)
    sigma_path_z = _rowwise_zscore_numpy(final_sigma_path)
    logits = float(beta_choice_v) * mu_path_z + float(beta_choice_u) * sigma_path_z
    log_norm = _row_logsumexp_numpy(logits)
    return float(np.sum(log_norm - logits[np.arange(chosen_indices.shape[0]), chosen_indices]))


# @njit(cache=True)
def _negll_exploration_kernel(
    sigma_prior: float,
    sigma_min_init: float,
    alpha_obs_init: float,
    sigma_min_explore: float,
    alpha_obs_explore: float,
    beta_v: float,
    beta_u: float,
    beta_d: float,
    beta_side: float,
    beta_switch: float,
    beta_class1: float,
    beta_class2: float,
    beta_class3: float,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    active_mask: np.ndarray,
    target_index: np.ndarray,
    dist_to_nodes: np.ndarray,
    dist_sq_to_nodes: np.ndarray,
    side_left_mask: np.ndarray,
    class1_mask: np.ndarray,
    class2_mask: np.ndarray,
    class3_mask: np.ndarray,
) -> float:
    n_trials = node_rewards.shape[0]
    t_max = fix_padded.shape[1]
    current_fix = np.zeros(n_trials, dtype=np.int64)
    mu_prior = EXPLORE_FIXED_MU_PRIOR

    prior_sq = sigma_prior * sigma_prior
    if prior_sq < _MIN_VAR:
        prior_sq = _MIN_VAR
    sigma_min_init_sq = sigma_min_init * sigma_min_init
    sigma_min_explore_sq = sigma_min_explore * sigma_min_explore

    # 当前 objective 评估中，参数是固定的，而 fixation 位置只有 15 个（O + 14 节点）。
    # 因此先把各位置对应的 exploration 观测噪声表预计算出来，避免在时间循环里重复做 exp。
    explore_noise_sq_table = sigma_min_explore_sq * np.exp(
        np.clip(alpha_obs_explore * dist_sq_to_nodes, a_min=None, a_max=EXP_CLIP)
    )
    explore_noise_sq_table = np.clip(explore_noise_sq_table, _MIN_VAR, None)

    center_noise_sq = sigma_min_init_sq * np.exp(
        np.clip(alpha_obs_init * dist_sq_to_nodes[0], a_min=None, a_max=EXP_CLIP)
    )
    center_noise_sq = np.clip(center_noise_sq, _MIN_VAR, None)
    sigma_sq0 = 1.0 / (1.0 / prior_sq + 1.0 / center_noise_sq)
    sigma0 = np.sqrt(np.clip(sigma_sq0, _MIN_VAR, None))
    mu = sigma_sq0[None, :] * (mu_prior / prior_sq + node_rewards / center_noise_sq[None, :])
    sigma = np.empty((n_trials, _NODE_COUNT), dtype=np.float64)
    sigma[:] = sigma0[None, :]

    bias_vec = (
        beta_side * side_left_mask
        + beta_class1 * class1_mask
        + beta_class2 * class2_mask
        + beta_class3 * class3_mask
    )

    negll = 0.0
    for step_idx in range(t_max):
        active_idx = np.nonzero(active_mask[:, step_idx])[0]
        if active_idx.shape[0] == 0:
            continue

        mu_active = mu[active_idx]
        sigma_active = sigma[active_idx]
        dist_active = dist_to_nodes[current_fix[active_idx]]
        mu_z = _rowwise_zscore_numba(mu_active)
        sigma_z = _rowwise_zscore_numba(sigma_active)
        dist_z = _rowwise_zscore_numba(dist_active)
        logits = (
            beta_v * mu_z
            + beta_u * sigma_z
            - beta_d * dist_z
            + bias_vec[None, :]
        )
        switch_bias = np.zeros((active_idx.shape[0], _NODE_COUNT), dtype=np.float64)
        for row_idx in range(active_idx.shape[0]):
            fixation_idx = current_fix[active_idx[row_idx]]
            if fixation_idx == 0:
                continue
            current_left = side_left_mask[fixation_idx - 1]
            for node_idx in range(_NODE_COUNT):
                if side_left_mask[node_idx] != current_left:
                    switch_bias[row_idx, node_idx] = 1.0
        logits += beta_switch * switch_bias
        target = target_index[active_idx, step_idx]
        negll += _rowwise_logsumexp_nll(logits, target)

        fixation_batch = fix_padded[active_idx, step_idx]
        noise_sq = explore_noise_sq_table[fixation_batch]
        prior_sq_active = np.clip(np.square(sigma_active), _MIN_VAR, None)
        sigma_sq_new = 1.0 / (1.0 / prior_sq_active + 1.0 / noise_sq)
        mu_new = sigma_sq_new * (mu_active / prior_sq_active + node_rewards[active_idx] / noise_sq)
        sigma_new = np.sqrt(np.clip(sigma_sq_new, _MIN_VAR, None))

        mu[active_idx] = mu_new
        sigma[active_idx] = sigma_new
        current_fix[active_idx] = fixation_batch

    return negll


@njit(cache=True)
def _rowwise_zscore_numba(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values)
    n_rows = values.shape[0]
    n_cols = values.shape[1]
    for row_idx in range(n_rows):
        mean = 0.0
        for col_idx in range(n_cols):
            mean += values[row_idx, col_idx]
        mean /= n_cols

        var = 0.0
        for col_idx in range(n_cols):
            diff = values[row_idx, col_idx] - mean
            var += diff * diff
        var /= n_cols
        std = np.sqrt(var)

        if std <= _ZSCORE_EPS:
            for col_idx in range(n_cols):
                out[row_idx, col_idx] = 0.0
        else:
            for col_idx in range(n_cols):
                out[row_idx, col_idx] = (values[row_idx, col_idx] - mean) / std

    return out


@njit(cache=True)
def _zscore_vector_numba(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values)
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
    std = np.sqrt(var)

    if std <= _ZSCORE_EPS:
        for idx in range(n):
            out[idx] = 0.0
    else:
        for idx in range(n):
            out[idx] = (values[idx] - mean) / std
    return out


@njit(cache=True)
def _rowwise_logsumexp_nll(logits: np.ndarray, target: np.ndarray) -> float:
    """对二维 logits 逐行做 logsumexp，并累加目标节点的负对数似然。"""
    n_rows = logits.shape[0]
    n_cols = logits.shape[1]
    negll = 0.0
    for row_idx in range(n_rows):
        max_logit = -1e300
        for col_idx in range(n_cols):
            value = logits[row_idx, col_idx]
            if value > max_logit:
                max_logit = value

        sum_exp = 0.0
        for col_idx in range(n_cols):
            sum_exp += np.exp(logits[row_idx, col_idx] - max_logit)

        negll += np.log(sum_exp) + max_logit - logits[row_idx, target[row_idx]]

    return negll


@njit(cache=True)
def _negll_stopping_kernel(
    theta_stop: float,
    beta_s: float,
    d_padded: np.ndarray,
    active_mask: np.ndarray,
    labels: np.ndarray,
) -> float:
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


@njit(cache=True)
def _negll_choice_kernel(
    beta_choice_v: float,
    beta_choice_u: float,
    final_mu_path: np.ndarray,
    final_sigma_path: np.ndarray,
    chosen_indices: np.ndarray,
) -> float:
    negll = 0.0
    n_trials = final_mu_path.shape[0]
    logits = np.empty(_PATH_COUNT, dtype=np.float64)

    for trial_idx in range(n_trials):
        mu_path_z = _zscore_vector_numba(final_mu_path[trial_idx])
        sigma_path_z = _zscore_vector_numba(final_sigma_path[trial_idx])
        max_logit = -1e300
        for path_idx in range(_PATH_COUNT):
            logit = (
                beta_choice_v * mu_path_z[path_idx]
                + beta_choice_u * sigma_path_z[path_idx]
            )
            logits[path_idx] = logit
            if logit > max_logit:
                max_logit = logit

        sum_exp = 0.0
        for path_idx in range(_PATH_COUNT):
            sum_exp += np.exp(logits[path_idx] - max_logit)

        chosen_idx = chosen_indices[trial_idx]
        negll += np.log(sum_exp) + max_logit - logits[chosen_idx]

    return negll


def negll_exploration_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 exploration 批量负对数似然。"""
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    return float(
        _negll_exploration_kernel(
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
            float(params[4]),
            float(params[5]),
            float(params[6]),
            float(params[7]),
            float(params[8]),
            float(params[9]),
            float(params[10]),
            float(params[11]),
            float(params[12]),
            np.asarray(prepared["node_rewards"], dtype=np.float64),
            np.asarray(prepared["fix_padded"], dtype=np.int64),
            np.asarray(prepared["active_mask"], dtype=np.bool_),
            np.asarray(prepared["target_index"], dtype=np.int64),
            np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
            np.asarray(prepared["dist_sq_to_nodes"], dtype=np.float64),
            np.asarray(prepared["side_left_mask"], dtype=np.float64),
            np.asarray(prepared["class1_mask"], dtype=np.float64),
            np.asarray(prepared["class2_mask"], dtype=np.float64),
            np.asarray(prepared["class3_mask"], dtype=np.float64),
        )
    )


def negll_stopping_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 stopping 批量负对数似然。"""
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    return float(
        _negll_stopping_kernel(
            float(params[0]),
            float(params[1]),
            np.asarray(prepared["D_padded"], dtype=np.float64),
            np.asarray(prepared["active_mask"], dtype=np.bool_),
            np.asarray(prepared["labels"], dtype=np.int64),
        )
    )


def negll_choice_batch_numba(param_array: np.ndarray, prepared: dict[str, Any]) -> float:
    """Numba 版 choice 批量负对数似然。"""
    _validate_backend("numba")
    params = np.asarray(param_array, dtype=np.float64)
    return float(
        _negll_choice_kernel(
            float(params[0]),
            float(params[1]),
            np.asarray(prepared["final_mu_path"], dtype=np.float64),
            np.asarray(prepared["final_sigma_path"], dtype=np.float64),
            np.asarray(prepared["chosen_indices"], dtype=np.int64),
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
