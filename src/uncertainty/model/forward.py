# -*- coding: utf-8 -*-
# forward.py — 前向计算：trial 回放与信念轨迹管理
#
# 本模块实现基于给定探索参数对真实 trial 数据进行 teacher-forcing 前向回放，
# 生成完整的 belief 轨迹，并为拟合停止和选择阶段提供输入。
#
# 关键函数:
#   _get_update_params()          — 根据 model_spec 返回对应阶段的 (σ_min, α_obs)
#   init_belief()                 — 初始化信念：先验 + 中央注视贝叶斯更新
#   run_trial_forward_raw()       — 单 trial 前向，缓存 raw 连续 regressor
#   finalize_trial_fix_prob_seq() — 基于 raw regressor + scaler 生成注视概率
#   run_trials_forward()          — 批量前向：两趟实现 global_scaling 模式
#   compute_D_seq()              — 从 belief 轨迹提取 D_t 序列
#   save/load_belief_trajs()     — 信念轨迹的序列化

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .belief import bayesian_update, compute_path_stats, init_belief as _shared_init_belief
from .descriptive import (
    build_exploration_bias_vector,
    build_exploration_continuous_regressors,
    fixation_prob_from_features,
    normalize_exploration_continuous,
)
from .observation import get_update_params, observation_rng_for_trial, sampled_mean_observation
from .task import NODE_COUNT, PATH_COUNT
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
    """根据 model_spec 和阶段名称返回观测噪声参数 (sigma_min, alpha_obs)。

    阶段:
        "init"    — 初始化阶段（中央注视 O 的贝叶斯更新）
        "explore" — 探索阶段（自由注视的贝叶斯更新）

    参数化取决于 model_spec["update_mode"]:
        single      → 两阶段共用 sigma_min、alpha_obs
        init_sigma  → sigma_min 分开(sigma_min_init, sigma_min_explore)，alpha_obs 共用
        separate    → 两阶段完全独立（四参数）

    参数:
        explore_params: dict — 探索参数字典
        stage: str — "init" 或 "explore"
        model_spec: 模型族配置

    返回:
        (sigma_min: float, alpha_obs: float)
    """
    return get_update_params(explore_params, stage, model_spec)


def init_belief(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    explore_params: dict,
    model_spec: dict | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """兼容包装：委托 ``belief.init_belief`` 构造初始信念。

    流程:
        1. 设置统一先验: μ_i = μ_prior(=3.5), σ_i = σ_prior
        2. 以中央白点 O (fixation_node=0) 为注视位置，
           使用初始化阶段的参数 (σ_min_init, α_obs_init) 做一次贝叶斯更新
        3. 返回更新后的后验作为 t=0 初始信念

    这是在探索开始前唯一一次的初始化更新。中央 O 仅在此处使用。

    参数:
        node_rewards: ndarray(14,) — 14 个节点的真实奖励
        dist_matrix: ndarray(15,15) — 欧式距离矩阵
        explore_params: dict — 包含 μ_prior, σ_prior 和初始化噪声参数
        model_spec: 控制 update_mode

    返回:
        mu0: ndarray(14,) float64 — 初始化后的 value 估计
        sigma0: ndarray(14,) float64 — 初始化后的 uncertainty
    """
    spec = normalize_model_spec(model_spec)
    if spec.get("observation_mode", "expected") == "expected":
        return _shared_init_belief(node_rewards, dist_matrix, explore_params, spec)
    if rng is None:
        raise ValueError("sampled_mean observation_mode requires an rng.")

    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu_prior = float(explore_params["mu_prior"])
    sigma_prior = float(explore_params["sigma_prior"])
    if sigma_prior <= 0.0:
        raise ValueError(f"sigma_prior must be positive, got {sigma_prior}.")

    mu0 = np.full(NODE_COUNT, mu_prior, dtype=np.float64)
    sigma0 = np.full(NODE_COUNT, sigma_prior, dtype=np.float64)
    sigma_min_init, alpha_obs_init = _get_update_params(explore_params, "init", spec)
    observation = sampled_mean_observation(
        rewards,
        fixation_node=0,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
        n_samples=spec.get("observation_samples", 1),
        rng=rng,
    )
    return bayesian_update(
        mu0,
        sigma0,
        fixation_node=0,
        node_rewards=observation,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min_init,
        alpha_obs=alpha_obs_init,
    )


def _observation_for_update(
    rewards: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    model_spec: dict,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """返回本次贝叶斯更新使用的观测向量。

    ``expected`` 是历史默认路径，直接返回真实奖励 ``r``，表示对 noisy
    observation 取期望后的确定性 belief 回放。``sampled_mean`` 则在每次
    fixation 内抽取 M 次 noisy observation 的均值；M 由
    ``model_spec["observation_samples"]`` 控制。
    """
    if model_spec.get("observation_mode", "expected") == "expected":
        return rewards
    if rng is None:
        raise ValueError("sampled_mean observation_mode requires an rng.")
    return sampled_mean_observation(
        rewards,
        fixation_node=fixation_node,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min,
        alpha_obs=alpha_obs,
        n_samples=model_spec.get("observation_samples", 1),
        rng=rng,
    )


def _compute_global_scaler_from_trials(raw_feature_trajs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """在所有 trial-step-node 样本上拟合统一的列级 z-score scaler。

    用于 global_scaling 归一化模式的第一趟结束后的 scaler 拟合阶段。

    处理: 将全部 trial 的全部 (时间步, 节点) 样本拼接成一个 (总样本数, 3)
    的大矩阵，然后对每一列计算 mean 和 std。

    参数:
        raw_feature_trajs: list of ndarray(T, 14, 3) — 每个 trial 的 raw 连续特征

    返回:
        {"mean": ndarray(3,), "std": ndarray(3,)} — 三列特征的全局均值和标准差
    """
    if not raw_feature_trajs:
        raise ValueError("raw_feature_trajs must not be empty.")
    # 拼接所有 trial 的所有 (step, node) → (总样本数, 3)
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
    trial_id: int | None = None,
) -> dict:
    """对单个 trial 执行 teacher-forcing 前向回放，缓存 raw 连续 regressor。

    这是 "raw 趟" —— 不涉及归一化和概率计算，只做贝叶斯更新并记录
    每步更新前（预测时刻）的 raw 连续特征。

    流程:
        1. init_belief() → 初始信念 (t=0)
        2. 对 fixation_seq 中的每一步:
           a. 在当前信念下提取 raw 特征 (3列) 并缓存
           b. 以当前真实注视节点做贝叶斯更新
           c. 更新路径层信念
        3. 返回完整的 (mu, sigma, mu_path, sigma_path) 轨迹 + raw 特征缓存

    参数:
        explore_params: dict — 探索参数
        node_rewards: ndarray(14,) — 真实奖励
        fixation_seq: list[int] — 真实注视序列
        geom: dict — 几何常量
        model_spec: 控制 update_mode

    返回:
        dict:
            "mu_traj":          ndarray(T+1, 14) — 每步（初始化+每次更新后）的 μ
            "sigma_traj":       ndarray(T+1, 14) — 每步的 σ
            "mu_path_traj":     ndarray(T+1, 8)  — 每步的路径 μ
            "sigma_path_traj":  ndarray(T+1, 8)  — 每步的路径 σ
            "raw_reg_traj":     ndarray(T, 14, 3) — 每步预测时的 raw 特征
            "current_fix_before": ndarray(T,) int64 — 每步预测时的当前位置
            "fixation_seq":     list[int] — 注视序列
            "model_spec":       dict — 规范化后的 model_spec

    注意:
        - 轨迹长度 = len(fixation_seq) + 1（第 0 行是初始化后、第一次探索前）
        - raw_reg_traj 记录的是更新前的特征（用于预测下一个注视）
        - current_fix_before[i] 是第 i 步预测时的当前位置
          （第 0 步 predict 时 position=0=O，第 i 步 predict 时 position=第 i-1 次 fixated node）
    """
    spec = normalize_model_spec(model_spec)
    rewards = as_float64_vector(node_rewards, 14, "node_rewards")
    fixation_nodes = as_fixation_list(fixation_seq)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    observation_rng = None
    if spec.get("observation_mode", "expected") == "sampled_mean":
        rng_trial_id = 0 if trial_id is None else int(trial_id)
        observation_rng = observation_rng_for_trial(spec.get("observation_seed", 0), rng_trial_id)

    total_steps = len(fixation_nodes)   # T = 注视序列长度

    # ── t=0: 初始化 ──────────────────────────────────────────────
    mu, sigma = init_belief(
        rewards,
        dist_matrix,
        explore_params,
        spec,
        rng=observation_rng,
    )
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    sigma_min_explore, alpha_obs_explore = _get_update_params(
        explore_params, "explore", spec,
    )

    # ── 预分配轨迹数组 ────────────────────────────────────────────
    # 轨迹长度 = T + 1（行 0 是初始化后，行 1..T 是每次更新后）
    mu_traj = np.empty((total_steps + 1, NODE_COUNT), dtype=np.float64)
    sigma_traj = np.empty((total_steps + 1, NODE_COUNT), dtype=np.float64)
    mu_path_traj = np.empty((total_steps + 1, PATH_COUNT), dtype=np.float64)
    sigma_path_traj = np.empty((total_steps + 1, PATH_COUNT), dtype=np.float64)
    # raw regressor 轨迹: 每步预测前一个 (14,3) 矩阵
    raw_reg_traj = np.empty((total_steps, NODE_COUNT, 3), dtype=np.float64)
    current_fix_before = np.empty(total_steps, dtype=np.int64)

    # 记录 t=0（初始化后）
    mu_traj[0] = mu
    sigma_traj[0] = sigma
    mu_path_traj[0] = mu_path
    sigma_path_traj[0] = sigma_path

    # ── 逐步 teacher-forcing 重放 ──────────────────────────────────
    current_fixation = 0   # 初始化为中央 O
    for step_idx, fixation_node in enumerate(fixation_nodes):
        # (a) 记录当前信念下的 raw 特征（预测时刻）
        current_fix_before[step_idx] = current_fixation
        raw_reg_traj[step_idx] = build_exploration_continuous_regressors(
            mu, sigma, current_fixation, dist_matrix,
        )
        # (b) 以真实注视节点做贝叶斯更新
        observation = _observation_for_update(
            rewards,
            fixation_node,
            dist_matrix,
            sigma_min_explore,
            alpha_obs_explore,
            spec,
            observation_rng,
        )
        mu, sigma = bayesian_update(
            mu, sigma, fixation_node, observation, dist_matrix,
            sigma_min_explore, alpha_obs_explore,
        )
        # (c) 更新路径层信念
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
    """基于 raw 连续 regressor 和 global scaler（如需要）生成注视概率序列。

    这是 global_scaling 模式的 "第二趟" 或单独调用时的概率计算步骤。

    对每个时间步:
        1. 取 raw regressor (14,3)
        2. 按 model_spec["normalization"] 做归一化
           - "stepwise_zscore" → 在当前步的 14 节点内 z-score
           - "global_scaling"  → 用预拟合的 global_scaler
           - "raw"             → 不归一化
        3. 从 explore_params 取偏置 β
        4. 构建偏置向量
        5. 计算注视概率 (softmax)

    参数:
        raw_forward: dict — run_trial_forward_raw() 的输出
        explore_params: dict — 探索参数
        geom: dict — 几何常量
        model_spec: 控制归一化模式和偏置激活
        global_scaler: {"mean": (3,), "std": (3,)} — global_scaling 模式的 scaler

    返回:
        list[ndarray] — 长度 T，每个元素 shape=(14,) 的注视概率分布
    """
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
        # ── 归一化 ──
        if spec["normalization"] == "global_scaling":
            if global_scaler is None:
                raise ValueError("global_scaling requires global_scaler.")
            cont_norm = normalize_exploration_continuous(
                cont_raw, "global_scaling",
                global_mean=global_scaler["mean"],
                global_std=global_scaler["std"],
            )
        else:
            cont_norm = normalize_exploration_continuous(
                cont_raw, spec["normalization"],
            )
        # ── 偏置 ──
        bias = build_exploration_bias_vector(
            int(raw_forward["current_fix_before"][step_idx]),
            side_left_mask, position_class_index,
            beta_side, beta_switch,
            beta_class1, beta_class2, beta_class3,
            spec,
        )
        # ── softmax 概率 ──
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
    """批量前向回放：对所有 trial 生成信念轨迹。

    对于 global_scaling 归一化模式，采用两趟前向:
        第一趟: run_trial_forward_raw() 收集 raw 特征
                → _compute_global_scaler_from_trials() 拟合全局 scaler
        第二趟: finalize_trial_fix_prob_seq() 用 scaler 生成注视概率

    对于 stepwise_zscore / raw 模式，仅需一趟（每次单独归一化，无需全局 scaler）。

    参数:
        explore_params: dict — 探索参数
        trials: list[dict] — trial 列表
        geom: dict — 几何常量
        model_spec: 控制归一化模式和参数化

    返回:
        belief_trajs: list[dict] — 每个元素包含:
            "mu_traj", "sigma_traj"           — 节点层信念轨迹
            "mu_path_traj", "sigma_path_traj" — 路径层信念轨迹
            "fix_prob_seq"                    — 注视概率序列
        global_scaler: dict | None — global_scaling 模式下的 scaler，其他模式为 None
    """
    spec = normalize_model_spec(model_spec)

    # ── 第一趟: raw 前向 ──
    raw_outputs = [
        run_trial_forward_raw(
            explore_params=explore_params,
            node_rewards=trial["node_rewards"],
            fixation_seq=trial["fixation_seq"],
            geom=geom,
            model_spec=spec,
            trial_id=int(trial.get("trial_id", trial_idx)),
        )
        for trial_idx, trial in enumerate(trials)
    ]

    # ── 如果需要 global_scaling，拟合全局 scaler ──
    global_scaler = None
    if spec["normalization"] == "global_scaling":
        raw_feature_trajs = [
            out["raw_reg_traj"] for out in raw_outputs
            if out["raw_reg_traj"].size > 0
        ]
        if raw_feature_trajs:
            global_scaler = _compute_global_scaler_from_trials(raw_feature_trajs)

    # ── 第二趟: 生成注视概率 ──
    belief_trajs: list[dict] = []
    for raw_out in raw_outputs:
        fix_prob_seq = finalize_trial_fix_prob_seq(
            raw_out, explore_params, geom,
            model_spec=spec, global_scaler=global_scaler,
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


def save_belief_trajs(belief_trajs: list[dict], path: str) -> None:
    """将信念轨迹序列化保存为压缩 joblib 文件。

    只保存核心信念数组（mu_traj, sigma_traj, mu_path_traj, sigma_path_traj），
    不含 fix_prob_seq（fix_prob_seq 可在需要时由 finalize_trial_fix_prob_seq 重新生成）。

    参数:
        belief_trajs: list[dict] — run_trials_forward() 的输出
        path: str — 保存路径（自动创建所需父目录）
    """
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
    """加载由 save_belief_trajs() 保存的信念轨迹。

    参数:
        path: str — .joblib 文件路径

    返回:
        list[dict] — 每个元素包含 mu_traj、sigma_traj、mu_path_traj、sigma_path_traj
    """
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
    """为单个 trial 计算完整的 stopping 特征序列 D_0, D_1, ..., D_T。

    对信念轨迹的每个时间步，调用 decision_certainty() 计算 D_t。
    轨迹 shape=(T+1, 8)，每行是 8 条路径的 belief。

    参数:
        mu_path_traj: ndarray(T+1, 8) — 路径 value 轨迹
        sigma_path_traj: ndarray(T+1, 8) — 路径 uncertainty 轨迹

    返回:
        ndarray(T+1,) float64 — D 值序列
    """
    mu_path_array = np.asarray(mu_path_traj, dtype=np.float64)
    sigma_path_array = np.asarray(sigma_path_traj, dtype=np.float64)
    if mu_path_array.ndim != 2 or mu_path_array.shape[1] != PATH_COUNT:
        raise ValueError(
            f"mu_path_traj must have shape (T+1, {PATH_COUNT}), got {mu_path_array.shape}."
        )
    if sigma_path_array.shape != mu_path_array.shape:
        raise ValueError(
            "sigma_path_traj must have the same shape as mu_path_traj, "
            f"got {sigma_path_array.shape} and {mu_path_array.shape}."
        )
    T1 = mu_path_array.shape[0]
    # Vectorised: find best and runner-up path at every time step.
    # argsort descending along path axis → shape (T+1, 8)
    sorted_idx = np.argsort(mu_path_array, axis=1)[:, ::-1]
    lead_mu = mu_path_array[np.arange(T1), sorted_idx[:, 0]]
    runner_mu = mu_path_array[np.arange(T1), sorted_idx[:, 1]]
    lead_sigma = sigma_path_array[np.arange(T1), sorted_idx[:, 0]]
    runner_sigma = sigma_path_array[np.arange(T1), sorted_idx[:, 1]]
    delta = lead_mu - runner_mu
    denom = np.sqrt(lead_sigma ** 2 + runner_sigma ** 2 + 1e-8)
    return (delta / denom).astype(np.float64)
