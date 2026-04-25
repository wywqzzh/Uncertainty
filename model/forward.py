from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .core import (
    bayesian_update,
    build_exploration_bias_vector,
    build_exploration_continuous_regressors,
    compute_path_stats,
    decision_certainty,
    fixation_prob_from_features,
    normalize_exploration_continuous,
)
from .utils import (
    as_fixation_list,
    as_float64_vector,
    normalize_model_spec,
    zscore_matrix_columns,
)


def _get_update_params(
    explore_params: dict,
    stage: str,
    model_spec: dict | None = None,
) -> tuple[float, float]:
    """Return the observation-noise parameters used for a given update stage."""
    spec = normalize_model_spec(model_spec)
    update_mode = spec["update_mode"]
    if update_mode == "single":
        return float(explore_params["sigma_min"]), float(explore_params["alpha_obs"])
    if update_mode == "init_sigma":
        alpha_obs = float(explore_params["alpha_obs"])
        if stage == "init":
            return float(explore_params["sigma_min_init"]), alpha_obs
        if stage == "explore":
            return float(explore_params["sigma_min_explore"]), alpha_obs
        raise ValueError(f"Unknown update stage {stage!r}.")
    if update_mode == "separate":
        if stage == "init":
            return float(explore_params["sigma_min_init"]), float(explore_params["alpha_obs_init"])
        if stage == "explore":
            return float(explore_params["sigma_min_explore"]), float(explore_params["alpha_obs_explore"])
        raise ValueError(f"Unknown update stage {stage!r}.")
    raise ValueError(f"Unknown update_mode {update_mode!r}.")


def init_belief(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    explore_params: dict,
    model_spec: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构造强制中央注视之后的节点层初始 belief。"""
    rewards = as_float64_vector(node_rewards, 14, "node_rewards")
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")

    mu0 = np.full(14, mu_prior, dtype=np.float64)
    sigma0 = np.full(14, sigma_prior, dtype=np.float64)
    sigma_min_init, alpha_obs_init = _get_update_params(explore_params, "init", model_spec)
    return bayesian_update(
        mu0,
        sigma0,
        fixation_node=0,
        node_rewards=rewards,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
    )


def _compute_global_scaler_from_trials(raw_feature_trajs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """在所有 trial-step-node 上拟合统一 scaler。"""
    if not raw_feature_trajs:
        raise ValueError("raw_feature_trajs must not be empty.")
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
) -> dict:
    """先重放 belief 更新，并缓存 raw 连续 regressor。"""
    spec = normalize_model_spec(model_spec)
    rewards = as_float64_vector(node_rewards, 14, "node_rewards")
    fixation_nodes = as_fixation_list(fixation_seq)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)

    total_steps = len(fixation_nodes)
    mu, sigma = init_belief(rewards, dist_matrix, explore_params, spec)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    sigma_min_explore, alpha_obs_explore = _get_update_params(
        explore_params,
        "explore",
        spec,
    )

    mu_traj = np.empty((total_steps + 1, 14), dtype=np.float64)
    sigma_traj = np.empty((total_steps + 1, 14), dtype=np.float64)
    mu_path_traj = np.empty((total_steps + 1, 8), dtype=np.float64)
    sigma_path_traj = np.empty((total_steps + 1, 8), dtype=np.float64)
    raw_reg_traj = np.empty((total_steps, 14, 3), dtype=np.float64)
    current_fix_before = np.empty(total_steps, dtype=np.int64)

    mu_traj[0] = mu
    sigma_traj[0] = sigma
    mu_path_traj[0] = mu_path
    sigma_path_traj[0] = sigma_path

    current_fixation = 0
    for step_idx, fixation_node in enumerate(fixation_nodes):
        current_fix_before[step_idx] = current_fixation
        raw_reg_traj[step_idx] = build_exploration_continuous_regressors(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
        )
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node,
            rewards,
            dist_matrix,
            sigma_min_explore,
            alpha_obs_explore,
        )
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
    """在拿到 raw regressor 以及可选的 global scaler 后生成 fixation 概率序列。"""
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
        if spec["normalization"] == "global_scaling":
            if global_scaler is None:
                raise ValueError("global_scaling requires global_scaler.")
            cont_norm = normalize_exploration_continuous(
                cont_raw,
                "global_scaling",
                global_mean=global_scaler["mean"],
                global_std=global_scaler["std"],
            )
        else:
            cont_norm = normalize_exploration_continuous(
                cont_raw,
                spec["normalization"],
            )
        bias = build_exploration_bias_vector(
            int(raw_forward["current_fix_before"][step_idx]),
            side_left_mask,
            position_class_index,
            beta_side,
            beta_switch,
            beta_class1,
            beta_class2,
            beta_class3,
            spec,
        )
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
    """批量前向：必要时先拟合 global scaler，再生成最终 fixation 概率。"""
    spec = normalize_model_spec(model_spec)
    raw_outputs = [
        run_trial_forward_raw(
            explore_params=explore_params,
            node_rewards=trial["node_rewards"],
            fixation_seq=trial["fixation_seq"],
            geom=geom,
            model_spec=spec,
        )
        for trial in trials
    ]

    global_scaler = None
    if spec["normalization"] == "global_scaling":
        raw_feature_trajs = [
            out["raw_reg_traj"]
            for out in raw_outputs
            if out["raw_reg_traj"].size > 0
        ]
        if raw_feature_trajs:
            global_scaler = _compute_global_scaler_from_trials(raw_feature_trajs)

    belief_trajs: list[dict] = []
    for raw_out in raw_outputs:
        fix_prob_seq = finalize_trial_fix_prob_seq(
            raw_out,
            explore_params,
            geom,
            model_spec=spec,
            global_scaler=global_scaler,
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


def run_trial_forward(
    explore_params: dict,
    node_rewards: np.ndarray,
    fixation_seq: list[int],
    geom: dict,
    model_spec: dict | None = None,
    global_scaler: dict[str, np.ndarray] | None = None,
) -> dict:
    """兼容旧接口的单 trial 前向。"""
    raw_out = run_trial_forward_raw(
        explore_params,
        node_rewards,
        fixation_seq,
        geom,
        model_spec=model_spec,
    )
    fix_prob_seq = finalize_trial_fix_prob_seq(
        raw_out,
        explore_params,
        geom,
        model_spec=model_spec,
        global_scaler=global_scaler,
    )
    return {
        "mu_traj": raw_out["mu_traj"],
        "sigma_traj": raw_out["sigma_traj"],
        "mu_path_traj": raw_out["mu_path_traj"],
        "sigma_path_traj": raw_out["sigma_path_traj"],
        "fix_prob_seq": fix_prob_seq,
    }


def save_belief_trajs(belief_trajs: list[dict], path: str) -> None:
    """将 belief 轨迹保存为 `joblib` 文件。"""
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
    """加载由 `save_belief_trajs()` 保存过的轨迹。"""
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
    """为单个 trial 计算完整的 stopping 特征序列 D_0 ... D_T。"""
    mu_path_array = np.asarray(mu_path_traj, dtype=np.float64)
    sigma_path_array = np.asarray(sigma_path_traj, dtype=np.float64)
    if mu_path_array.ndim != 2 or mu_path_array.shape[1] != 8:
        raise ValueError(
            f"mu_path_traj must have shape (T+1, 8), got {mu_path_array.shape}."
        )
    if sigma_path_array.shape != mu_path_array.shape:
        raise ValueError(
            "sigma_path_traj must have the same shape as mu_path_traj, "
            f"got {sigma_path_array.shape} and {mu_path_array.shape}."
        )
    return np.array(
        [
            decision_certainty(mu_path_array[t], sigma_path_array[t])
            for t in range(mu_path_array.shape[0])
        ],
        dtype=np.float64,
    )
