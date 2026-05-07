# -*- coding: utf-8 -*-
# comparison.py — VOI agent 与猴子模型对比分析核心函数
#
# 本模块实现三类对比分析（COMP-01/02/03）的核心计算函数：
#   1. 数据准备函数（从 joblib 提取参数、构建仿真配置）
#   2. 隐含探索成本二分搜索（D-01/D-02/D-03）
#   3. 偏置分解仿真（D-07/D-08/D-09）
#   4. Uncertainty 轨迹对比指标（COMP-01）
#   5. 效率差距指标（COMP-02）
#   6. 路径正确率指标（COMP-03）
#
# 所有函数为纯函数，无隐式状态，无副作用。
# 依赖：model/optimal.py, model/simulate.py, model/core.py, model/geometry.py

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from .constants import NODE_COUNT, PATH_COUNT
from .geometry import LEGAL_PATHS
from .optimal import simulate_voi_batch
from .simulate import simulate_batch
from .utils import bias_flags_from_spec, normalize_model_spec


# ═══════════════════════════════════════════════════════════════════════
# 1. 数据加载与仿真配置构建
# ═══════════════════════════════════════════════════════════════════════

# 停止/选择阶段的默认参数（与 scripts/2.fit_subject_stages.py 一致）
DEFAULT_STOP_PARAMS = {
    "theta_stop": 1.5,
    "beta_s": 3.0,
}
DEFAULT_CHOICE_PARAMS = {
    "beta_choice_v": 1.0,
    "beta_choice_u": -0.5,
}


def extract_fit_params(fit_data: dict) -> tuple[dict, dict, dict, dict, dict]:
    """从拟合输出 joblib 的 params dict 提取三阶段参数 + model_spec + normalization_stats。

    搜索逻辑:
        - explore_params: 先找 data["params"]，再找 data["explore_params"]
        - stop_params: 先找 data["stop_params"]，否则使用 DEFAULT_STOP_PARAMS
        - choice_params: 先找 data["choice_params"]，否则使用 DEFAULT_CHOICE_PARAMS
        - model_spec: data["metadata"]["model_spec"] 或 None
        - normalization_stats: data.get("normalization_stats") 或 data.get("exploration_scaler")

    参数:
        fit_data: dict — 拟合输出的 joblib 字典

    返回:
        (explore_params, stop_params, choice_params, model_spec, normalization_stats)
        model_spec 可能为 None；normalization_stats 可能为 None
    """
    # 提取 explore_params
    if "params" in fit_data:
        explore_params = dict(fit_data["params"])
    elif "explore_params" in fit_data:
        explore_params = dict(fit_data["explore_params"])
    else:
        raise ValueError(
            f"fit_data 中未找到 params 或 explore_params 键。"
            f"可用键: {list(fit_data.keys())}"
        )

    # 提取 stop_params
    if "stop_params" in fit_data:
        stop_params = dict(fit_data["stop_params"])
    else:
        stop_params = dict(DEFAULT_STOP_PARAMS)

    # 提取 choice_params
    if "choice_params" in fit_data:
        choice_params = dict(fit_data["choice_params"])
    else:
        choice_params = dict(DEFAULT_CHOICE_PARAMS)

    # 提取 model_spec
    model_spec = None
    if "metadata" in fit_data and isinstance(fit_data["metadata"], dict):
        model_spec = fit_data["metadata"].get("model_spec")

    # 提取 normalization_stats
    normalization_stats = fit_data.get("normalization_stats")
    if normalization_stats is None:
        normalization_stats = fit_data.get("exploration_scaler")

    return explore_params, stop_params, choice_params, model_spec, normalization_stats


def build_trial_configs_from_trials(trials: list[dict]) -> list[dict]:
    """从 load_subject_trials 返回的 trials 列表构建 simulate_voi_batch 所需的 trial_configs。

    每个 trial_config 仅包含 "node_rewards" 键，shape=(14,)。
    trials 列表中每个 dict 需包含 "node_rewards" 键。

    参数:
        trials: list[dict] — 试次列表，每个 dict 包含 "node_rewards" ndarray(14,)

    返回:
        list[dict] — trial_configs 列表，每个 dict 包含 "node_rewards" 键
    """
    configs: list[dict] = []
    for trial in trials:
        rewards = np.asarray(trial["node_rewards"], dtype=np.float64)
        if rewards.shape != (NODE_COUNT,):
            raise ValueError(
                f"node_rewards must have shape ({NODE_COUNT},), got {rewards.shape}."
            )
        configs.append({"node_rewards": rewards})
    return configs


def find_best_path(node_rewards: np.ndarray) -> tuple[int, int, int]:
    """根据节点真实奖励选出总价值最大的合法路径。

    遍历 8 条合法路径，计算每条路径的总奖励值，
    返回总价值最大的路径。平局时返回编号最小的路径
   （即 LEGAL_PATHS 中最先出现的路径）。

    参数:
        node_rewards: ndarray(14,) — 14 个节点的真实奖励值（1-based 节点 1..14）

    返回:
        tuple[int, int, int] — 最佳路径的 1-based 节点编号
    """
    rewards = np.asarray(node_rewards, dtype=np.float64)
    if rewards.shape != (NODE_COUNT,):
        raise ValueError(
            f"node_rewards must have shape ({NODE_COUNT},), got {rewards.shape}."
        )

    best_path: tuple[int, int, int] = LEGAL_PATHS[0]
    best_value = -np.inf
    for path in LEGAL_PATHS:
        # 节点编号 n 对应 0-based 索引 n-1
        idx = [n - 1 for n in path]
        value = float(rewards[idx].sum())
        if value > best_value:
            best_value = value
            best_path = path
    return best_path


# ═══════════════════════════════════════════════════════════════════════
# 2. 隐含探索成本二分搜索
# ═══════════════════════════════════════════════════════════════════════

def find_implicit_cost(
    trial_configs: list[dict],
    explore_params: dict,
    geom: dict,
    avg_steps_target: float,
    model_spec: dict | None = None,
    cost_low: float = 0.0,
    cost_high: float = 5.0,
    tolerance: float = 0.5,
    max_iterations: int = 20,
    n_repeats: int = 200,
    seed: int = 0,
    depth: int = 1,
) -> dict:
    """二分搜索隐含探索成本（D-01/D-02/D-03）。

    在 [cost_low, cost_high] 区间搜索 cost_per_fixation 值，
    直到 VOI agent 平均步数与目标步数的差距 < tolerance 或迭代次数 > max_iterations。

    算法:
        1. 计算猴子平均步数作为 avg_steps_target（外部传入）
        2. 对 cost_mid = (cost_low + cost_high) / 2，运行 simulate_voi_batch
        3. 若 avg_steps_VOI(cost_mid) > avg_steps_target + tolerance → cost_low = cost_mid
        4. 若 avg_steps_VOI(cost_mid) < avg_steps_target - tolerance → cost_high = cost_mid
        5. 否则收敛，返回 cost_mid
        6. 最多迭代 max_iterations 次，取最近值

    单调性前提: avg_steps_VOI(cost) 随 cost 单调递减（由 VOI 停止逻辑保证）。
    精度要求: cost 步长精度 0.5 对应步数精度 < 0.5（D-01/D-02）。

    参数:
        trial_configs: list[dict] — trial 配置列表，每个 dict 包含 "node_rewards"
        explore_params: dict — 探索阶段参数字典
        geom: dict — 几何字典
        avg_steps_target: float — 目标平均步数（猴子模型的平均探索步数）
        model_spec: dict | None — 模型族配置
        cost_low: float — 搜索区间下界，默认 0.0
        cost_high: float — 搜索区间上界，默认 5.0
        tolerance: float — 步数收敛容差，默认 0.5
        max_iterations: int — 最大迭代次数，默认 20
        n_repeats: int — 每配置重复次数，默认 200
        seed: int — 随机种子，默认 0
        depth: int — VOI 深度，1 或 2，默认 1

    返回:
        dict — 包含:
            "implicit_cost": float — 最终收敛的 cost 值
            "avg_steps_voi": float — VOI agent 在该 cost 下的平均步数
            "avg_steps_target": float — 目标平均步数
            "n_iterations": int — 实际迭代次数
            "converged": bool — 是否满足 |avg_steps_VOI - avg_steps_target| < tolerance
            "cost_history": list[float] — 每次迭代尝试的 cost 值
            "steps_history": list[float] — 每次迭代对应的 avg_steps
    """
    if avg_steps_target < 0.0:
        raise ValueError(f"avg_steps_target must be non-negative, got {avg_steps_target}.")
    if cost_low < 0.0:
        raise ValueError(f"cost_low must be non-negative, got {cost_low}.")
    if cost_high <= cost_low:
        raise ValueError(f"cost_high must be > cost_low, got cost_high={cost_high}, cost_low={cost_low}.")
    if tolerance <= 0.0:
        raise ValueError(f"tolerance must be positive, got {tolerance}.")

    cost_history: list[float] = []
    steps_history: list[float] = []

    # 辅助函数: 在给定 cost 下运行 VOI agent 批量仿真，返回平均步数
    def _avg_steps_at_cost(cost: float) -> float:
        results = simulate_voi_batch(
            trial_configs=trial_configs,
            explore_params=explore_params,
            geom=geom,
            model_spec=model_spec,
            cost_per_fixation=cost,
            stop_mode="voi",
            max_steps=20,
            n_repeats=n_repeats,
            seed=seed,
            depth=depth,
        )
        if not results:
            return 0.0
        return float(np.mean([len(r["fixation_seq"]) for r in results]))

    converged = False
    final_cost = (cost_low + cost_high) / 2.0
    final_steps = 0.0

    for iteration in range(max_iterations):
        cost_mid = (cost_low + cost_high) / 2.0
        avg_steps_mid = _avg_steps_at_cost(cost_mid)

        cost_history.append(cost_mid)
        steps_history.append(avg_steps_mid)

        final_cost = cost_mid
        final_steps = avg_steps_mid

        # 检查收敛
        if abs(avg_steps_mid - avg_steps_target) < tolerance:
            converged = True
            break

        # 二分搜索方向: avg_steps_VOI(cost) 单调递减
        if avg_steps_mid > avg_steps_target + tolerance:
            # 步数太多 → 需要更高成本使 agent 更早停止
            cost_low = cost_mid
        elif avg_steps_mid < avg_steps_target - tolerance:
            # 步数太少 → 需要更低成本使 agent 探索更多
            cost_high = cost_mid

    return {
        "implicit_cost": final_cost,
        "avg_steps_voi": final_steps,
        "avg_steps_target": avg_steps_target,
        "n_iterations": len(cost_history),
        "converged": converged,
        "cost_history": cost_history,
        "steps_history": steps_history,
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. 偏置分解仿真
# ═══════════════════════════════════════════════════════════════════════

def make_no_bias_explore_params(
    explore_params: dict,
    model_spec: dict | None = None,
) -> dict:
    """将 explore_params 中的偏置参数设为 0（D-07/D-09）。

    根据 model_spec 的 enabled_biases 确定哪些偏置键需要清零:
        - "side" → beta_side = 0
        - "switch" → beta_switch = 0
        - "class" → beta_class1, beta_class2, beta_class3 = 0

    其他参数（sigma_min, alpha_obs, beta_v, beta_u, beta_d 等）保持不变。

    参数:
        explore_params: dict — 原始探索参数字典
        model_spec: dict | None — 模型族配置，控制哪些偏置激活

    返回:
        dict — 新 dict，偏置参数清零，不修改原始 explore_params
    """
    # 复制原始参数，避免修改原 dict
    no_bias_params = dict(explore_params)

    spec = normalize_model_spec(model_spec)
    use_side, use_switch, use_class = bias_flags_from_spec(spec)

    # 根据 enabled_biases 清零对应偏置参数
    if use_side:
        no_bias_params["beta_side"] = 0.0
    if use_switch:
        no_bias_params["beta_switch"] = 0.0
    if use_class:
        no_bias_params["beta_class1"] = 0.0
        no_bias_params["beta_class2"] = 0.0
        no_bias_params["beta_class3"] = 0.0

    return no_bias_params


def run_bias_decomposition(
    trial_configs: list[dict],
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    node_rewards_list: list[np.ndarray],
    best_paths: list[tuple[int, int, int]],
    geom: dict,
    model_spec: dict | None = None,
    n_repeats: int = 200,
    seed: int = 0,
    implicit_cost: float = 0.1,
    depth: int = 1,
) -> dict:
    """运行偏置分解的三个仿真条件（D-08）。

    三个条件:
        1. 原猴子模型: simulate_batch(explore_params, stop_params, choice_params)
        2. 无偏置猴子: simulate_batch(no_bias_explore_params, stop_params, choice_params)
        3. VOI agent: simulate_voi_batch(explore_params, cost=implicit_cost)

    对每个条件输出:
        - avg_steps: 平均探索步数
        - path_accuracy: 路径正确率
        - avg_D_t: 最终 D_t 均值

    分解指标（D-08）:
        - bias_cost = orig_monkey_avg_steps - no_bias_monkey_avg_steps
          （偏置导致的步数代价）
        - strategy_gap = no_bias_monkey_avg_steps - voi_agent_avg_steps
          （纯 softmax 策略 vs VOI 策略的差距）
        - total_gap = orig_monkey_avg_steps - voi_agent_avg_steps
          （偏置 + 策略的总差距）

    参数:
        trial_configs: list[dict] — trial 配置列表
        explore_params: dict — 原始探索参数
        stop_params: dict — 停止参数
        choice_params: dict — 选择参数
        node_rewards_list: list[ndarray(14,)] — 每个 trial_config 对应的 node_rewards
        best_paths: list[tuple[int,int,int]] — 每个 trial_config 对应的真实最佳路径
        geom: dict — 几何字典
        model_spec: dict | None — 模型族配置
        n_repeats: int — 重复次数，默认 200
        seed: int — 随机种子，默认 0
        implicit_cost: float — VOI agent 使用的隐含成本，默认 0.1
        depth: int — VOI 深度，默认 1

    返回:
        dict — 包含三个条件的结果 + 分解指标
    """
    # 1. 原猴子模型仿真
    monkey_results: list[dict] = []
    for tc, rewards in zip(trial_configs, node_rewards_list):
        batch_results = simulate_batch(
            explore_params=explore_params,
            stop_params=stop_params,
            choice_params=choice_params,
            node_rewards=rewards,
            geom=geom,
            model_spec=model_spec,
            n_repeats=n_repeats,
            max_steps=20,
            seed=seed,
        )
        monkey_results.extend(batch_results)

    # 2. 无偏置猴子模型仿真
    no_bias_params = make_no_bias_explore_params(explore_params, model_spec)
    no_bias_results: list[dict] = []
    for tc, rewards in zip(trial_configs, node_rewards_list):
        batch_results = simulate_batch(
            explore_params=no_bias_params,
            stop_params=stop_params,
            choice_params=choice_params,
            node_rewards=rewards,
            geom=geom,
            model_spec=model_spec,
            n_repeats=n_repeats,
            max_steps=20,
            seed=seed,
        )
        no_bias_results.extend(batch_results)

    # 3. VOI agent 仿真（使用隐含成本）
    voi_results = simulate_voi_batch(
        trial_configs=trial_configs,
        explore_params=explore_params,
        geom=geom,
        model_spec=model_spec,
        cost_per_fixation=implicit_cost,
        stop_mode="voi",
        max_steps=20,
        n_repeats=n_repeats,
        seed=seed,
        depth=depth,
    )

    # ── 计算各条件的指标 ──
    # 展开 best_paths: 每个 trial_config 的 best_path 复制 n_repeats 次
    expanded_best_paths: list[tuple[int, int, int]] = []
    for bp in best_paths:
        expanded_best_paths.extend([bp] * n_repeats)

    # 原猴子模型指标
    orig_steps = [len(r["fixation_seq"]) for r in monkey_results]
    orig_correct = [1 if r["chosen_path"] == bp else 0 for r, bp in zip(monkey_results, expanded_best_paths)]
    orig_avg_steps = float(np.mean(orig_steps))
    orig_accuracy = float(np.mean(orig_correct))

    # 无偏置猴子模型指标
    nb_steps = [len(r["fixation_seq"]) for r in no_bias_results]
    nb_correct = [1 if r["chosen_path"] == bp else 0 for r, bp in zip(no_bias_results, expanded_best_paths)]
    nb_avg_steps = float(np.mean(nb_steps))
    nb_accuracy = float(np.mean(nb_correct))

    # VOI agent 指标
    voi_steps = [len(r["fixation_seq"]) for r in voi_results]
    voi_correct = [1 if r["chosen_path"] == bp else 0 for r, bp in zip(voi_results, expanded_best_paths)]
    voi_avg_steps = float(np.mean(voi_steps))
    voi_accuracy = float(np.mean(voi_correct))

    # VOI agent 平均 D_t（使用 D_t_seq 的最后一个值）
    voi_avg_D_t = float(np.mean([float(r["D_t_seq"][-1]) for r in voi_results]))

    # ── 分解指标（D-08）──
    bias_cost = orig_avg_steps - nb_avg_steps
    strategy_gap = nb_avg_steps - voi_avg_steps
    total_gap = orig_avg_steps - voi_avg_steps

    return {
        # 三个条件的原始指标
        "original_monkey": {
            "avg_steps": orig_avg_steps,
            "path_accuracy": orig_accuracy,
        },
        "no_bias_monkey": {
            "avg_steps": nb_avg_steps,
            "path_accuracy": nb_accuracy,
        },
        "voi_agent": {
            "avg_steps": voi_avg_steps,
            "path_accuracy": voi_accuracy,
            "avg_D_t": voi_avg_D_t,
        },
        # 分解指标
        "bias_cost": bias_cost,
        "strategy_gap": strategy_gap,
        "total_gap": total_gap,
    }


# ═══════════════════════════════════════════════════════════════════════
# 4. Uncertainty 轨迹对比指标（COMP-01）
# ═══════════════════════════════════════════════════════════════════════

def compute_uncertainty_trajectories(
    voi_results: list[dict],
    monkey_results: list[dict],
) -> dict:
    """计算 Uncertainty 轨迹上下界（COMP-01）。

    从仿真结果提取每步 14 节点的平均 σ（均值 ± SEM）。

    计算逻辑:
        1. 对每个结果，sigma_traj[t, :] 为第 t 步 14 个节点的 σ
        2. 计算每步平均: avg_sigma[t] = mean(sigma_traj[t, :])  (对 14 节点求平均)
        3. 对所有试次求均值和 SEM:
           - mean_sigma[t] = mean(所有试次的 avg_sigma[t])
           - sem_sigma[t] = std(所有试次的 avg_sigma[t]) / sqrt(n_trials)
        4. 不同试次长度不同（有的早停），短于 max_t 的试次
           仅贡献到其 len(fixation_seq) 步

    VOI agent 的 sigma_traj 为 ndarray(T+1, 14)，
    猴子模型的仿真结果不含 sigma_traj，但含 D_seq。
    对于猴子模型，需要从 simulate_batch 返回的原始结果中提取 sigma 信息。
    如果 monkey_results 中不含 sigma_traj，则用空数组占位并提示。

    注意: 当前 simulate_batch 不返回 sigma_traj，仅返回 fixation_seq, chosen_path 等。
    若 monkey_results 不含 sigma_traj，则 monkey_mean/monkey_sem 全为 0。
    实际使用时需要用 run_trial_forward_raw 生成猴子模型的 belief 轨迹。

    参数:
        voi_results: list[dict] — simulate_voi_batch 返回的结果列表
        monkey_results: list[dict] — 猴子模型仿真结果列表
            （需含 sigma_traj 键，否则无法计算轨迹；如不含取空数组）

    返回:
        dict — 包含:
            "voi_mean": ndarray(max_T,) — VOI agent 每步平均 σ
            "voi_sem": ndarray(max_T,) — VOI agent SEM
            "monkey_mean": ndarray(max_T,) — 猴子模型每步平均 σ
            "monkey_sem": ndarray(max_T,) — 猴子模型 SEM
            "n_voi_per_step": ndarray(max_T, int) — VOI agent 每步有效试次数
            "n_monkey_per_step": ndarray(max_T, int) — 猴子模型每步有效试次数
    """
    # ── VOI agent 轨迹计算 ──
    voi_has_sigma = len(voi_results) > 0 and "sigma_traj" in voi_results[0]

    if voi_has_sigma:
        # 确定最大时间步数
        max_T_voi = max(len(r["sigma_traj"]) for r in voi_results)
        # 每步每试次的平均 sigma
        voi_avg_sigma_per_trial: list[np.ndarray] = []
        for r in voi_results:
            sigma_traj = np.asarray(r["sigma_traj"], dtype=np.float64)
            # 每步: 对 14 节点求平均
            avg_sigma = np.mean(sigma_traj, axis=1)  # shape (T+1,)
            voi_avg_sigma_per_trial.append(avg_sigma)

        voi_mean = np.zeros(max_T_voi, dtype=np.float64)
        voi_sem = np.zeros(max_T_voi, dtype=np.float64)
        n_voi_per_step = np.zeros(max_T_voi, dtype=np.int64)

        for t in range(max_T_voi):
            # 收集在时间步 t 有效的试次（sigma_traj 长度 > t）
            values_at_t: list[float] = []
            for avg_sigma in voi_avg_sigma_per_trial:
                if t < len(avg_sigma):
                    values_at_t.append(float(avg_sigma[t]))
            if values_at_t:
                n_voi_per_step[t] = len(values_at_t)
                voi_mean[t] = float(np.mean(values_at_t))
                if len(values_at_t) > 1:
                    voi_sem[t] = float(np.std(values_at_t, ddof=0)) / np.sqrt(len(values_at_t))
                else:
                    voi_sem[t] = 0.0
    else:
        # 无 sigma_traj 数据，输出零数组
        max_T_voi = 1
        voi_mean = np.zeros(max_T_voi, dtype=np.float64)
        voi_sem = np.zeros(max_T_voi, dtype=np.float64)
        n_voi_per_step = np.zeros(max_T_voi, dtype=np.int64)

    # ── 猴子模型轨迹计算 ──
    monkey_has_sigma = len(monkey_results) > 0 and "sigma_traj" in monkey_results[0]

    if monkey_has_sigma:
        max_T_monkey = max(len(r["sigma_traj"]) for r in monkey_results)
        monkey_avg_sigma_per_trial: list[np.ndarray] = []
        for r in monkey_results:
            sigma_traj = np.asarray(r["sigma_traj"], dtype=np.float64)
            avg_sigma = np.mean(sigma_traj, axis=1)
            monkey_avg_sigma_per_trial.append(avg_sigma)

        monkey_mean = np.zeros(max_T_monkey, dtype=np.float64)
        monkey_sem = np.zeros(max_T_monkey, dtype=np.float64)
        n_monkey_per_step = np.zeros(max_T_monkey, dtype=np.int64)

        for t in range(max_T_monkey):
            values_at_t: list[float] = []
            for avg_sigma in monkey_avg_sigma_per_trial:
                if t < len(avg_sigma):
                    values_at_t.append(float(avg_sigma[t]))
            if values_at_t:
                n_monkey_per_step[t] = len(values_at_t)
                monkey_mean[t] = float(np.mean(values_at_t))
                if len(values_at_t) > 1:
                    monkey_sem[t] = float(np.std(values_at_t, ddof=0)) / np.sqrt(len(values_at_t))
                else:
                    monkey_sem[t] = 0.0
    else:
        # 无 sigma_traj 数据，输出零数组
        max_T_monkey = 1
        monkey_mean = np.zeros(max_T_monkey, dtype=np.float64)
        monkey_sem = np.zeros(max_T_monkey, dtype=np.float64)
        n_monkey_per_step = np.zeros(max_T_monkey, dtype=np.int64)

    return {
        "voi_mean": voi_mean,
        "voi_sem": voi_sem,
        "monkey_mean": monkey_mean,
        "monkey_sem": monkey_sem,
        "n_voi_per_step": n_voi_per_step,
        "n_monkey_per_step": n_monkey_per_step,
    }


# ═══════════════════════════════════════════════════════════════════════
# 5. 效率差距指标（COMP-02）
# ═══════════════════════════════════════════════════════════════════════

def compute_efficiency_metrics(
    voi_results: list[dict],
    monkey_results: list[dict],
    best_paths: list[tuple[int, int, int]],
) -> dict:
    """计算效率差距指标（COMP-02）。

    指标:
        - avg_steps_voi: VOI agent 平均探索步数
        - avg_steps_monkey: 猴子模型平均探索步数
        - steps_diff: avg_steps_monkey - avg_steps_voi（步数差距）
        - steps_distribution: 两个步数分布列表（用于后续 KS 检验）
        - ks_stat: scipy.stats.ks_2samp 的统计量
        - ks_pvalue: p 值
        - wasserstein: scipy.stats.wasserstein_distance

    注意: monkey_results 是 simulate_batch 产出，不含 voi_seq，
    信息增益需另行计算或用末态 σ 差值近似。

    参数:
        voi_results: list[dict] — VOI agent 仿真结果列表
        monkey_results: list[dict] — 猴子模型仿真结果列表
        best_paths: list[tuple[int,int,int]] — 每个 result 对应的真实最佳路径

    返回:
        dict — 包含上述效率差距指标
    """
    if not voi_results and not monkey_results:
        return {
            "avg_steps_voi": 0.0,
            "avg_steps_monkey": 0.0,
            "steps_diff": 0.0,
            "steps_distribution_voi": [],
            "steps_distribution_monkey": [],
            "ks_stat": 0.0,
            "ks_pvalue": 1.0,
            "wasserstein": 0.0,
        }

    # 提取步数分布
    voi_steps = [len(r["fixation_seq"]) for r in voi_results]
    monkey_steps = [len(r["fixation_seq"]) for r in monkey_results]

    avg_steps_voi = float(np.mean(voi_steps)) if voi_steps else 0.0
    avg_steps_monkey = float(np.mean(monkey_steps)) if monkey_steps else 0.0

    # 步数差距（猴子 - VOI agent，正值表示 VOI agent 更高效）
    steps_diff = avg_steps_monkey - avg_steps_voi

    # KS 检验
    if len(voi_steps) > 0 and len(monkey_steps) > 0:
        ks_result = sp_stats.ks_2samp(voi_steps, monkey_steps)
        ks_stat = float(ks_result.statistic)
        ks_pvalue = float(ks_result.pvalue)
    else:
        ks_stat = 0.0
        ks_pvalue = 1.0

    # Wasserstein 距离
    if len(voi_steps) > 0 and len(monkey_steps) > 0:
        wasserstein = float(sp_stats.wasserstein_distance(voi_steps, monkey_steps))
    else:
        wasserstein = 0.0

    return {
        "avg_steps_voi": avg_steps_voi,
        "avg_steps_monkey": avg_steps_monkey,
        "steps_diff": steps_diff,
        "steps_distribution_voi": voi_steps,
        "steps_distribution_monkey": monkey_steps,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pvalue,
        "wasserstein": wasserstein,
    }


# ═══════════════════════════════════════════════════════════════════════
# 6. 路径正确率指标（COMP-03）
# ═══════════════════════════════════════════════════════════════════════

def _wilson_score_interval(
    n_success: int,
    n_total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """计算 Wilson score interval（二项分布比例的 95% 置信区间）。

    公式:
        p̃ = (n_s + z²/2) / (n + z²)
        interval = z * sqrt(p̃(1-p̃)/(n+z²) + z²/(4(n+z²)²)) / (1 + z²/n)

    参数:
        n_success: int — 成功次数
        n_total: int — 总次数
        z: float — 正态分位数，1.96 对应 95% CI

    返回:
        (ci_low, ci_high) — 置信区间的上下界
    """
    if n_total == 0:
        return 0.0, 1.0

    n = float(n_total)
    p_hat = float(n_success) / n
    z_sq = z * z

    center = (p_hat + z_sq / (2.0 * n)) / (1.0 + z_sq / n)
    margin = z * np.sqrt(p_hat * (1.0 - p_hat) / n + z_sq / (4.0 * n * n)) / (1.0 + z_sq / n)

    ci_low = max(0.0, center - margin)
    ci_high = min(1.0, center + margin)
    return ci_low, ci_high


def compute_path_accuracy(
    voi_results: list[dict],
    monkey_results: list[dict],
    best_paths: list[tuple[int, int, int]],
) -> dict:
    """计算路径正确率对比（COMP-03）。

    指标:
        - voi_accuracy: VOI agent 正确率 = mean(chosen_path == best_path)
        - monkey_accuracy: 猴子模型正确率
        - voi_path_distribution: dict[tuple, int] — VOI agent 路径选择频率
        - monkey_path_distribution: dict[tuple, int] — 猴子模型路径选择频率
        - accuracy_diff: monkey_accuracy - voi_accuracy
        - voi_ci_low, voi_ci_high: VOI agent 正确率的 95% CI
        - monkey_ci_low, monkey_ci_high: 猴子模型正确率的 95% CI

    best_paths 与 results 按 trial_config × n_repeats 对齐——
    每个 trial_config 的 best_path 复制 n_repeats 次。

    参数:
        voi_results: list[dict] — VOI agent 仿真结果列表
        monkey_results: list[dict] — 猴子模型仿真结果列表
        best_paths: list[tuple[int,int,int]] — 与 results 对齐的 best_path 列表

    返回:
        dict — 包含上述路径正确率指标
    """
    # ── VOI agent 正确率 ──
    voi_correct = [
        1 if r["chosen_path"] == bp else 0
        for r, bp in zip(voi_results, best_paths)
    ]
    n_voi = len(voi_correct)
    n_voi_correct = sum(voi_correct)
    voi_accuracy = float(np.mean(voi_correct)) if n_voi > 0 else 0.0

    # ── 猴子模型正确率 ──
    monkey_correct = [
        1 if r["chosen_path"] == bp else 0
        for r, bp in zip(monkey_results, best_paths)
    ]
    n_monkey = len(monkey_correct)
    n_monkey_correct = sum(monkey_correct)
    monkey_accuracy = float(np.mean(monkey_correct)) if n_monkey > 0 else 0.0

    # ── 路径选择频率分布 ──
    voi_path_dist: dict[tuple, int] = {}
    for r in voi_results:
        path = r["chosen_path"]
        voi_path_dist[path] = voi_path_dist.get(path, 0) + 1

    monkey_path_dist: dict[tuple, int] = {}
    for r in monkey_results:
        path = r["chosen_path"]
        monkey_path_dist[path] = monkey_path_dist.get(path, 0) + 1

    # ── 正确率差距 ──
    accuracy_diff = monkey_accuracy - voi_accuracy

    # ── 95% Wilson score CI ──
    voi_ci_low, voi_ci_high = _wilson_score_interval(n_voi_correct, n_voi)
    monkey_ci_low, monkey_ci_high = _wilson_score_interval(n_monkey_correct, n_monkey)

    return {
        "voi_accuracy": voi_accuracy,
        "monkey_accuracy": monkey_accuracy,
        "voi_path_distribution": voi_path_dist,
        "monkey_path_distribution": monkey_path_dist,
        "accuracy_diff": accuracy_diff,
        "voi_ci_low": voi_ci_low,
        "voi_ci_high": voi_ci_high,
        "monkey_ci_low": monkey_ci_low,
        "monkey_ci_high": monkey_ci_high,
    }
