# -*- coding: utf-8 -*-
# optimal.py — 最优 Agent 策略：停止检查与路径选择
#
# 本模块实现 VOI（Value of Information）agent 的停止策略和路径选择策略，
# 作为最优决策层面的核心组件。与猴子模型（simulate.py）形成"行为上下界"对比。
#
# 停止策略两种模式:
#   1. VOI 阈值停止 (voi_stop_check): max VOI < cost_per_fixation 时停止
#   2. D_t 阈值停止 (dt_stop_check): D_t > dt_threshold 时停止
#
# 路径选择:
#   1. 确定性选择 (voi_choose_path): argmax μ_p，不走 softmax 采样
#   2. 准最优概率 (voi_path_probs): softmax(β_choice_v × μ_p)，用于对比分析
#
# 依赖:
#   - model/voi.py — VOI 计算函数（all_node_voi, voi_argmax）
#   - model/core.py — 贝叶斯更新、路径统计、决策确定度
#   - model/forward.py — 参数提取与信念初始化
#   - model/constants.py — 维度常量
#   - model/utils.py — 工具函数
#
# SIM-03 一致性验证:
#   ✓ bayesian_update 来自 core.py（from .core import），无本地重实现
#   ✓ init_belief / get_update_params 来自 forward.py（from .forward import），无本地重实现
#   ✓ obs_noise_sq 由 voi.py 间接调用，不在此模块直接导入或重实现
#   ✓ VOI 计算通过 voi.py 的 all_node_voi / voi_argmax 调用，无本地重实现

from __future__ import annotations

import warnings

import numpy as np

from .constants import NODE_COUNT, PATH_COUNT
from .core import bayesian_update, compute_path_stats, decision_certainty
from .forward import get_update_params, init_belief
from .utils import normalize_model_spec, softmax
from .voi import all_node_voi, voi_argmax, voi_depth_argmax


# ═══════════════════════════════════════════════════════════════════════
# 1. 停止检查函数
# ═══════════════════════════════════════════════════════════════════════

def voi_stop_check(max_voi: float, cost_per_fixation: float) -> bool:
    """VOI 阈值停止检查：当最大 VOI 低于注视成本时停止探索。

    决策逻辑:
        停止 ← max_voi < cost_per_fixation
        继续 ← max_voi ≥ cost_per_fixation

    信息论解释: 当下一次注视的期望信息增益（max VOI）不足以抵消
    注视成本（cost_per_fixation）时，继续探索的期望收益为负，
    理性 agent 应停止探索。

    注意: cost_per_fixation 实际值应由 Phase 3 成本扫描确定，
    此处默认值仅为占位符。

    边界情况:
        - cost_per_fixation == 0.0 时，视为纯信息驱动；此时仅当 max_voi == 0.0
          （无任何信息可获取）时才停止
        - 原因: 信息增益为 0 表示已完全确定，无论成本多低都应停止

    参数:
        max_voi: float — 14 个候选节点中的最大 VOI 值，≥ 0
        cost_per_fixation: float — 每次注视的信息成本，≥ 0

    返回:
        bool — True 表示应停止探索，False 表示应继续

    异常:
        ValueError — cost_per_fixation < 0 或 max_voi < 0
    """
    if cost_per_fixation < 0.0:
        raise ValueError(f"cost_per_fixation must be non-negative, got {cost_per_fixation}.")
    if max_voi < 0.0:
        raise ValueError(f"max_voi must be non-negative, got {max_voi}.")
    # cost_per_fixation == 0.0 的边界: 仅当无信息可获时停止
    if cost_per_fixation == 0.0:
        return max_voi == 0.0
    return max_voi < cost_per_fixation


def dt_stop_check(D_t: float, dt_threshold: float) -> bool:
    """D_t 阈值停止检查：当决策确定度超过阈值时停止探索。

    决策逻辑:
        停止 ← D_t > dt_threshold
        继续 ← D_t ≤ dt_threshold

    D_t 由 core.decision_certainty 计算，刻画当前最佳路径比次优路径
    好多少个联合标准差。D_t 越大，模型越确信当前候选路径足够可靠。

    参数:
        D_t: float — 当前决策确定度，≥ 0
        dt_threshold: float — 停止阈值，> 0

    返回:
        bool — True 表示应停止探索，False 表示应继续

    异常:
        ValueError — dt_threshold ≤ 0 或 D_t < 0
    """
    if dt_threshold <= 0.0:
        raise ValueError(f"dt_threshold must be positive, got {dt_threshold}.")
    if D_t < 0.0:
        raise ValueError(f"D_t must be non-negative, got {D_t}.")
    return D_t > dt_threshold


# ═══════════════════════════════════════════════════════════════════════
# 2. 路径选择函数
# ═══════════════════════════════════════════════════════════════════════

def voi_choose_path(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
) -> tuple[int, int, int]:
    """确定性路径选择：选择路径总价值 μ_p 最大的合法路径。

    最优 agent 的路径选择策略：直接取 argmax(μ_p)，不走 softmax
    概率采样。这保证在当前信念下选择最优路径，与猴子模型的
    随机选择策略形成对比。

    平局打破: np.argmax 返回第一个最大值索引（编号最小的路径）。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的 value 估计
        sigma: ndarray(14,) — 当前 14 个节点的 uncertainty（标准差）
        geom: dict — 几何字典，需包含:
            "path_indices": ndarray(8,3) int64 — 0-based 内部路径索引
            "legal_paths": list[tuple[int,int,int]] — 1-based 节点编号路径列表

    返回:
        tuple[int, int, int] — 选择的合法路径，1-based 节点编号

    异常:
        ValueError — 输入校验失败
    """
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    legal_paths = list(geom["legal_paths"])
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(
            f"path_indices must have shape ({PATH_COUNT}, 3), "
            f"got {path_indices.shape}."
        )
    if len(legal_paths) != PATH_COUNT:
        raise ValueError(
            f"legal_paths must have {PATH_COUNT} entries, "
            f"got {len(legal_paths)}."
        )

    # 计算路径层统计量: mu_path(8,), sigma_path(8,)
    mu_path, _sigma_path = compute_path_stats(mu, sigma, path_indices)

    # 确定性选择: argmax μ_p
    best_idx = int(np.argmax(mu_path))

    # 返回 1-based 节点编号的合法路径
    return legal_paths[best_idx]


def voi_path_probs(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    beta_choice_v: float = 1.0,
) -> np.ndarray:
    """准最优路径选择概率：基于路径总价值的 softmax 概率分布。

    公式:
        S_p = beta_choice_v × μ_p
        P(p) = softmax(S_p)

    仅使用 value 权重（β_choice_v），不使用 uncertainty 权重（β_u），
    不使用 z-score 归一化。这是最优 agent 与猴子模型的本质区别:
    最优 agent 的选择只依赖期望价值，不受不确定性影响。

    D-10: 不使用 z-score 归一化，不引入 β_u。
    uncertainty 权重是猴子模型特征，不是最优 agent 的。

    注意: 此函数仅用于与猴子模型行为分布进行对比分析。
    确定性选择请用 voi_choose_path()。

    参数:
        mu: ndarray(14,) — 当前 14 个节点的 value 估计
        sigma: ndarray(14,) — 当前 14 个节点的 uncertainty（标准差）
        geom: dict — 几何字典，需包含:
            "path_indices": ndarray(8,3) int64 — 0-based 内部路径索引
        beta_choice_v: float — 路径 value 温度参数，默认 1.0。
            1.0 = 标准 softmax；更大 = 更确定（趋近 argmax）；更小 = 更随机

    返回:
        ndarray(8,) float64 — 8 条路径的选择概率，和为 1

    异常:
        ValueError — 输入校验失败
    """
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(
            f"path_indices must have shape ({PATH_COUNT}, 3), "
            f"got {path_indices.shape}."
        )

    # 计算路径层统计量: mu_path(8,)
    mu_path, _sigma_path = compute_path_stats(mu, sigma, path_indices)

    # logits: 仅 value 权重，无 uncertainty 权重，无 z-score 归一化
    logits = beta_choice_v * mu_path

    # softmax → 概率分布 (8,)
    return softmax(logits)


# ═══════════════════════════════════════════════════════════════════════
# 3. 单试次仿真
# ═══════════════════════════════════════════════════════════════════════

def simulate_voi_trial(
    explore_params: dict,
    node_rewards: np.ndarray,
    geom: dict,
    model_spec: dict | None = None,
    cost_per_fixation: float = 0.1,
    stop_mode: str = "voi",
    dt_threshold: float = 1.5,
    max_steps: int = 20,
    depth: int = 1,
) -> dict:
    """VOI agent 单试次仿真：从初始化到注视选择、停止判断、路径选择的全链路。

    仿真流程:
        1. 初始化信念（与猴子模型共用 init_belief）
        2. 计算初始 VOI、路径层信念、决策确定度
        3. 检查初始停止条件（极端 cost 场景下 step 0 即可停止）
        4. 探索循环（最多 max_steps 步）:
           a. VOI argmax 选择注视节点
           b. 贝叶斯更新（与猴子模型共用 bayesian_update）
           c. 更新路径层信念和决策确定度
           d. 计算当前步 VOI
           e. 停止检查:
              - stop_mode="voi" → voi_stop_check: max VOI < cost 时停止
              - stop_mode="dt"  → dt_stop_check: D_t > threshold 时停止
           f. 若未停止则继续循环
        5. 若循环正常结束（未 break），forced_stop=True
        6. 确定性路径选择 + 选择概率

    停止条件三层机制:
        1. VOI 停止: 信息论最优——期望增益低于成本时停止
        2. D_t 停止: 决策确定度超过阈值时停止
        3. max_steps 兜底: 防止无限循环

    注视选择深度:
        depth=1: myopic VOI（调用 voi_argmax），仅考虑当前步信息增益
        depth=2: 2-step 前瞻 VOI（调用 voi_depth_argmax），考虑当前步 +
                  下一步的最优信息增益之和

    与猴子模型的差异:
        - 注视选择: VOI argmax（确定性）vs softmax 采样（随机）
        - 停止规则: 确定性阈值 vs 概率性 sigmoid
        - 路径选择: argmax vs softmax 采样

    注意: cost_per_fixation 实际值应由 Phase 3 成本扫描确定，
    此处默认值仅为占位符。当前实现为纯确定性——同一输入
    必定产出同一输出。

    参数:
        explore_params: dict — 探索阶段参数字典，需包含:
            mu_prior, sigma_prior, sigma_min/alpha_obs（或 _init/_explore 变体）
        node_rewards: ndarray(14,) — 14 个节点的真实奖励值
        geom: dict — 几何字典，需包含:
            "dist_matrix": ndarray(15,15),
            "path_indices": ndarray(8,3),
            "legal_paths": list[tuple[int,int,int]]
        model_spec: dict | None — 模型族配置，控制 update_mode 和 normalization
        cost_per_fixation: float — 每次注视的信息成本，≥ 0，默认 0.1（占位符）
        stop_mode: str — 停止模式，"voi" 或 "dt"
        dt_threshold: float — D_t 停止模式的阈值，> 0，默认 1.5
        max_steps: int — 最大探索步数，> 0，默认 20
        depth: int — VOI 前瞻深度，1=myopic，2=2-step 前瞻，默认 1

    返回:
        dict — 仿真结果，包含以下键:
            mu_traj: ndarray(T+1, 14) — 节点层 value 轨迹
            sigma_traj: ndarray(T+1, 14) — 节点层 uncertainty 轨迹
            mu_path_traj: ndarray(T+1, 8) — 路径层 value 轨迹
            sigma_path_traj: ndarray(T+1, 8) — 路径层 uncertainty 轨迹
            D_t_seq: ndarray(T+1,) — 决策确定度序列
            voi_seq: list[ndarray(14,)] — 每步各节点 VOI 值（最优 agent 特有）
            fixation_seq: list[int] — 1-based 注视序列
            chosen_path: tuple[int,int,int] — 选择的路径
            forced_stop: bool — 是否因 max_steps 强制停止
            choice_probs: ndarray(8,) — 8 条路径的选择概率

    异常:
        ValueError — 输入校验失败
    """
    # ── model_spec 规范化 ──
    spec = normalize_model_spec(model_spec)

    # D-07: global_scaling 模式发出警告但不报错
    if spec["normalization"] == "global_scaling":
        warnings.warn(
            "VOI agent does not support global_scaling normalization. "
            "Agent behavior may not match monkey model under this mode. "
            "Consider using 'raw' or 'stepwise_zscore' instead.",
            UserWarning,
            stacklevel=2,
        )

    # ── 参数校验 ──
    if stop_mode not in ("voi", "dt"):
        raise ValueError(f"stop_mode must be 'voi' or 'dt', got {stop_mode!r}.")
    if cost_per_fixation < 0.0:
        raise ValueError(f"cost_per_fixation must be non-negative, got {cost_per_fixation}.")
    if dt_threshold <= 0.0:
        raise ValueError(f"dt_threshold must be positive, got {dt_threshold}.")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")
    if depth not in (1, 2):
        raise ValueError(f"depth must be 1 or 2, got {depth}.")

    # ── 准备几何数据 ──
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    legal_paths = list(geom["legal_paths"])

    # ── 步骤 1: 初始化信念 ──
    # 使用先验参数和节点 reward 计算节点层面的初始 mu 和 sigma
    mu, sigma = init_belief(node_rewards, dist_matrix, explore_params, spec)

    # 提取探索阶段的贝叶斯更新参数
    sigma_min_explore, alpha_obs_explore = get_update_params(
        explore_params, "explore", spec,
    )

    # 将节点层面信念投影到路径层面
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

    # 计算初始决策确定度
    D_t = decision_certainty(mu_path, sigma_path)

    # ── 循环前初始 VOI ──
    voi_values = all_node_voi(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore)
    max_voi = float(np.max(voi_values))

    # ── 记录初始轨迹到列表容器 ──
    mu_list: list[np.ndarray] = [mu.copy()]
    sigma_list: list[np.ndarray] = [sigma.copy()]
    mu_path_list: list[np.ndarray] = [mu_path.copy()]
    sigma_path_list: list[np.ndarray] = [sigma_path.copy()]
    D_t_list: list[float] = [D_t]
    voi_list: list[np.ndarray] = [voi_values.copy()]

    fixation_seq: list[int] = []
    forced_stop = False

    # ── 检查初始停止条件 ──
    # 极端 cost 场景下 step 0 即可停止（如 cost_per_fixation 极大，
    # 初始 VOI 已低于成本）
    should_stop = False
    if stop_mode == "voi":
        should_stop = voi_stop_check(max_voi, cost_per_fixation)
    else:  # stop_mode == "dt"
        should_stop = dt_stop_check(D_t, dt_threshold)

    # ── 步骤 2-4: 探索循环（注视选择 → 更新 → 停止检查）──
    if not should_stop:
        for _step in range(max_steps):
            # 步骤 2: VOI 选择注视节点（1-based）
            # depth=1 → myopic (voi_argmax)，depth=2 → 2-step 前瞻 (voi_depth_argmax)
            next_fixation = voi_depth_argmax(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore, depth=depth)
            fixation_seq.append(next_fixation)

            # 步骤 3: 贝叶斯更新——将 next_fixation 观测到的 reward 纳入 mu/sigma
            mu, sigma = bayesian_update(
                mu, sigma, next_fixation, node_rewards, dist_matrix,
                sigma_min_explore, alpha_obs_explore,
            )

            # 更新路径层信念和决策确定度
            mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
            D_t = decision_certainty(mu_path, sigma_path)

            # 步骤 4: 计算当前步 VOI
            voi_values = all_node_voi(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore)
            max_voi = float(np.max(voi_values))

            # 记录轨迹
            mu_list.append(mu.copy())
            sigma_list.append(sigma.copy())
            mu_path_list.append(mu_path.copy())
            sigma_path_list.append(sigma_path.copy())
            D_t_list.append(D_t)
            voi_list.append(voi_values.copy())

            # 停止检查
            if stop_mode == "voi":
                should_stop = voi_stop_check(max_voi, cost_per_fixation)
            else:  # stop_mode == "dt"
                should_stop = dt_stop_check(D_t, dt_threshold)

            if should_stop:
                break
        else:
            # for 循环正常结束（未被 break）→ 达到 max_steps 仍不停止
            forced_stop = True

    # ── 步骤 5: 路径选择 ──
    chosen_path = voi_choose_path(mu, sigma, geom)

    # 选择概率（用于对比分析）
    choice_probs = voi_path_probs(mu, sigma, geom)

    # ── 将列表转换成 ndarray ──
    T_plus_1 = len(mu_list)  # = len(fixation_seq) + 1

    return {
        "mu_traj": np.array(mu_list, dtype=np.float64),                    # (T+1, 14)
        "sigma_traj": np.array(sigma_list, dtype=np.float64),              # (T+1, 14)
        "mu_path_traj": np.array(mu_path_list, dtype=np.float64),          # (T+1, 8)
        "sigma_path_traj": np.array(sigma_path_list, dtype=np.float64),    # (T+1, 8)
        "D_t_seq": np.array(D_t_list, dtype=np.float64),                   # (T+1,)
        "voi_seq": voi_list,                                                # list[ndarray(14,)]
        "fixation_seq": fixation_seq,                                       # list[int]
        "chosen_path": chosen_path,                                         # tuple[int,int,int]
        "forced_stop": forced_stop,                                         # bool
        "choice_probs": choice_probs,                                       # ndarray(8,)
    }


# ═══════════════════════════════════════════════════════════════════════
# 4. 批量仿真
# ═══════════════════════════════════════════════════════════════════════

def simulate_voi_batch(
    trial_configs: list[dict],
    explore_params: dict,
    geom: dict,
    model_spec: dict | None = None,
    cost_per_fixation: float = 0.1,
    stop_mode: str = "voi",
    dt_threshold: float = 1.5,
    max_steps: int = 20,
    n_repeats: int = 1,
    seed: int = 0,
    depth: int = 1,
) -> list[dict]:
    """VOI agent 批量仿真：对多个 trial 配置重复调用 simulate_voi_trial。

    对每个 trial_config × n_repeats 次调用 simulate_voi_trial，收集结果。
    因 VOI agent 为纯确定性（注视选择用 argmax、停止用硬阈值、路径选择用 argmax），
    同一 trial_config 的 n_repeats 次结果完全相同——这是数学性质，非 bug。

    seed 参数保留用于未来可能引入的随机成分（如 stochastic VOI tie-breaking
    或 softmax 温度选择），当前纯确定性实现中 seed 不影响输出。

    参数:
        trial_configs: list[dict] — trial 配置列表，每个 dict 需包含:
            "node_rewards": ndarray(14,) — 14 个节点的真实奖励值
        explore_params: dict — 探索阶段参数字典（透传给 simulate_voi_trial）
        geom: dict — 几何字典（透传给 simulate_voi_trial）
        model_spec: dict | None — 模型族配置
        cost_per_fixation: float — 每次注视的信息成本，默认 0.1
        stop_mode: str — 停止模式，"voi" 或 "dt"
        dt_threshold: float — D_t 停止阈值，默认 1.5
        max_steps: int — 最大探索步数，默认 20
        n_repeats: int — 每个 trial_config 的重复次数，默认 1
        seed: int — 随机种子（当前纯确定性实现不影响输出），默认 0
        depth: int — VOI 前瞻深度，1=myopic，2=2-step 前瞻，默认 1

    返回:
        list[dict] — 仿真结果列表，长度 = len(trial_configs) × n_repeats。
        每个元素为 simulate_voi_trial 的返回值 dict。

    异常:
        ValueError — n_repeats < 0 或 trial_configs 格式错误
    """
    if n_repeats < 0:
        raise ValueError(f"n_repeats must be non-negative, got {n_repeats}.")
    if depth not in (1, 2):
        raise ValueError(f"depth must be 1 or 2, got {depth}.")

    # 空列表快速返回
    if not trial_configs or n_repeats == 0:
        return []

    # 创建 rng 对象——当前纯确定性实现不使用 rng，
    # 但保留接口与猴子模型一致，便于未来扩展
    _rng = np.random.default_rng(seed)

    results: list[dict] = []
    for trial_config in trial_configs:
        # 校验 trial_config 必须包含 node_rewards
        if "node_rewards" not in trial_config:
            raise ValueError(
                "Each trial_config must contain 'node_rewards' key."
            )
        node_rewards = np.asarray(trial_config["node_rewards"], dtype=np.float64)
        for _ in range(n_repeats):
            result = simulate_voi_trial(
                explore_params=explore_params,
                node_rewards=node_rewards,
                geom=geom,
                model_spec=model_spec,
                cost_per_fixation=cost_per_fixation,
                stop_mode=stop_mode,
                dt_threshold=dt_threshold,
                max_steps=max_steps,
                depth=depth,
            )
            results.append(result)

    return results
