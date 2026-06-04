# -*- coding: utf-8 -*-
"""14 节点任务中的最优主动注视 planner。

本模块实现 ``docs/optimal_agent_model.md`` 中的第一版 optimal agent。
核心思想是把单个 trial 看成一个静态 hidden-state POMDP：

- hidden state: 当前 trial 的真实节点奖励 ``node_rewards``；
- belief state: agent 对 14 个节点奖励的 ``mu`` / ``sigma``；
- action: 停止探索，或选择下一眼注视节点 1..14；
- observation: 注视后得到的 14 维带噪观测；
- objective: 最大化最终路径 reward，扣除注视成本。

代码里有两个很容易混淆的阶段：

1. planning 阶段：
   对每个候选 fixation 都做"如果我看这个点会怎样"的脑内模拟，
   估计每个动作的 Q value。
2. execution 阶段：
   只执行 Q value 最大的那个 fixation，并用真实 hidden reward 生成实际观测。

因此，在 ``_action_values_normalized`` 中循环 14 个节点时，那些节点都是
"候选动作 / 假设动作"；只有 ``run_optimal_trial`` 中被选中的节点才是真正执行的注视。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .belief import bayesian_update, compute_path_stats
from .constants import EXPLORE_FIXED_MU_PRIOR, NODE_COUNT
from .observation import obs_noise_sq, sampled_mean_observation
from .task import validate_fixation_node
from .utils import as_float64_vector


# optimal agent 的内部世界模型参数。它们必须由调用方显式传入或使用这里的
# baseline 默认值；代码不会自动读取猴子拟合结果。若实验想复用猴子参数，
# 应在 CLI 中手动填入等价字段。
DEFAULT_AGENT_PARAMS: dict[str, object] = {
    "mu_prior": EXPLORE_FIXED_MU_PRIOR,
    "sigma_prior": 5.0,
    "sigma_min_init": 0.2,
    "alpha_obs_init": 0.15,
    "sigma_min_explore": 0.2,
    "alpha_obs_explore": 0.15,
}

# Experimental scaling for prob_best terminal utility. PCS itself is in [0, 1],
# while reward-valued utilities are roughly on the path-reward scale; multiplying
# the terminal value makes zero/nonzero fixation costs comparable across models.
PROB_BEST_TERMINAL_SCALE = 10.0


# planner 的默认配置。这里仅保存规划、utility 和执行控制项，不保存 prior
# 或 observation 参数；后者属于 agent_params。
DEFAULT_PLANNING_CONFIG: dict[str, object] = {
    "fixation_cost": 0.05,
    "saccade_cost": 0.0,
    "max_steps": 8,
    "planning_depth": 1,
    "mc_samples": 64,
    "expectation_mode": "mc",
    "execution_observation_mode": "sampled_mean",
    "execution_observation_samples": 1,
    "utility_mode": "expected_value",
    "allow_revisit": True,
    # Risk-adjusted utility parameters (used when utility_mode="risk_adjusted" or "soft_risk_adjusted").
    "beta_utility_v": 1.0,
    "beta_utility_u": 0.0,
    "soft_utility_tau": 1.0,
    # prob_best: number of MC samples for PCS estimation.
    # Note: High computation cost. Default 256 provides decent precision.
    "pcs_samples": 256,
    "prob_best_terminal_scale": PROB_BEST_TERMINAL_SCALE,
}

_VALID_EXPECTATION_MODES = {"mc", "mean"}
_VALID_EXECUTION_OBSERVATION_MODES = {"sampled_mean", "oracle"}
_VALID_UTILITY_MODES = {"expected_value", "prob_best", "risk_adjusted", "soft_risk_adjusted"}


def _as_finite_float(value: object, name: str) -> float:
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _as_nonnegative_int(value: object, name: str) -> int:
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be non-negative, got {out}.")
    return out


def normalize_agent_params(params: dict | None = None) -> dict[str, float]:
    """补齐并校验 optimal agent 的内部世界模型参数。

    这些参数描述 agent 相信的先验和 observation kernel，独立于 planning
    config。它们可以手动设置为猴子拟合参数，也可以设置为任意实验条件；
    本模块不关心参数来源。
    """
    out: dict[str, object] = dict(DEFAULT_AGENT_PARAMS)
    if params is not None:
        unknown = sorted(set(params) - set(DEFAULT_AGENT_PARAMS))
        if unknown:
            raise ValueError(f"Unknown agent parameter keys: {unknown}.")
        out.update(params)

    normalized: dict[str, float] = {}
    for key in DEFAULT_AGENT_PARAMS:
        normalized[key] = _as_finite_float(out[key], key)

    if normalized["sigma_prior"] <= 0.0:
        raise ValueError("sigma_prior must be positive.")
    for key in ("sigma_min_init", "alpha_obs_init", "sigma_min_explore", "alpha_obs_explore"):
        if normalized[key] <= 0.0:
            raise ValueError(f"{key} must be positive.")
    return normalized


def normalize_planning_config(config: dict | None = None) -> dict[str, object]:
    """补齐并校验 planner 配置。

    这里做三件事：

    1. 用 ``DEFAULT_PLANNING_CONFIG`` 补齐缺失项；
    2. 把数值字段转成标准 Python 数值类型；
    3. 校验取值范围，防止 planner 在不合法的 POMDP 设置上运行。

    注意：``allow_revisit=False`` 暂时显式报错，因为 v1 的状态里没有记录
    visited set。如果未来要禁止重复注视，需要把 visited set 加入 belief-state。
    """
    cfg = dict(DEFAULT_PLANNING_CONFIG)
    if config is not None:
        unknown = sorted(set(config) - set(DEFAULT_PLANNING_CONFIG))
        if unknown:
            raise ValueError(f"Unknown planning config keys: {unknown}.")
        cfg.update(config)

    for key in (
        "fixation_cost",
        "saccade_cost",
        "beta_utility_v",
        "beta_utility_u",
        "soft_utility_tau",
        "prob_best_terminal_scale",
    ):
        cfg[key] = _as_finite_float(cfg[key], key)

    for key in ("max_steps", "planning_depth", "mc_samples", "pcs_samples", "execution_observation_samples"):
        cfg[key] = int(cfg[key])

    for key in ("fixation_cost", "saccade_cost"):
        if float(cfg[key]) < 0.0:
            raise ValueError(f"{key} must be non-negative.")
    if float(cfg["soft_utility_tau"]) <= 0.0:
        raise ValueError("soft_utility_tau must be positive.")
    if float(cfg["prob_best_terminal_scale"]) <= 0.0:
        raise ValueError("prob_best_terminal_scale must be positive.")
    for key in ("max_steps", "planning_depth"):
        if int(cfg[key]) < 0:
            raise ValueError(f"{key} must be non-negative.")
    if int(cfg["mc_samples"]) < 1:
        raise ValueError("mc_samples must be at least 1.")
    if int(cfg["pcs_samples"]) < 1:
        raise ValueError("pcs_samples must be at least 1.")
    if int(cfg["execution_observation_samples"]) < 1:
        raise ValueError("execution_observation_samples must be at least 1.")

    cfg["expectation_mode"] = str(cfg["expectation_mode"]).lower()
    if cfg["expectation_mode"] not in _VALID_EXPECTATION_MODES:
        raise ValueError(f"expectation_mode must be one of {_VALID_EXPECTATION_MODES}.")

    cfg["execution_observation_mode"] = str(cfg["execution_observation_mode"]).lower()
    if cfg["execution_observation_mode"] not in _VALID_EXECUTION_OBSERVATION_MODES:
        raise ValueError(
            f"execution_observation_mode must be one of {_VALID_EXECUTION_OBSERVATION_MODES}."
        )

    cfg["utility_mode"] = str(cfg["utility_mode"]).lower()
    if cfg["utility_mode"] not in _VALID_UTILITY_MODES:
        raise ValueError(f"utility_mode must be one of {_VALID_UTILITY_MODES}.")

    cfg["allow_revisit"] = bool(cfg["allow_revisit"])
    if not cfg["allow_revisit"]:
        raise ValueError("allow_revisit=False is not supported by the v1 planner state.")
    return cfg


def _fmt_suffix_number(value: object) -> str:
    text = f"{float(value):g}"
    return text.replace("-", "m").replace(".", "p")


def planning_config_suffix(
    config: dict | None = None,
    agent_params: dict | None = None,
) -> str:
    """为输出目录生成稳定后缀，便于区分不同 planner 配置。"""
    cfg = normalize_planning_config(config)
    agent = normalize_agent_params(agent_params)
    base = (
        f"optimal_steps-{cfg['max_steps']}"
        f"_depth-{cfg['planning_depth']}"
        f"_mc-{cfg['mc_samples']}"
        f"_pcs-{cfg['pcs_samples']}"
        f"_utility-{cfg['utility_mode']}"
        f"_cost-{_fmt_suffix_number(cfg['fixation_cost'])}"
        f"_expect-{cfg['expectation_mode']}"
        f"_exec-{cfg['execution_observation_mode']}"
    )
    if cfg["execution_observation_mode"] == "sampled_mean":
        base += f"-n{int(cfg['execution_observation_samples'])}"
    agent_part = (
        f"_prior-{_fmt_suffix_number(agent['mu_prior'])}-{_fmt_suffix_number(agent['sigma_prior'])}"
        f"_init-{_fmt_suffix_number(agent['sigma_min_init'])}-{_fmt_suffix_number(agent['alpha_obs_init'])}"
        f"_explore-{_fmt_suffix_number(agent['sigma_min_explore'])}-{_fmt_suffix_number(agent['alpha_obs_explore'])}"
    )
    risk_part = ""
    if cfg["utility_mode"] in {"risk_adjusted", "soft_risk_adjusted"}:
        risk_part = (
            f"_b-{_fmt_suffix_number(cfg['beta_utility_v'])}-{_fmt_suffix_number(cfg['beta_utility_u'])}"
        )
    if cfg["utility_mode"] == "soft_risk_adjusted":
        risk_part += f"_tau-{_fmt_suffix_number(cfg['soft_utility_tau'])}"
    if cfg["utility_mode"] == "prob_best":
        risk_part += f"_pbscale-{_fmt_suffix_number(cfg['prob_best_terminal_scale'])}"
    return base + agent_part + risk_part


# ─────────────────────────────────────────────────────────────────────────────
# Terminal utility functions
# ─────────────────────────────────────────────────────────────────────────────

def _utility_expected_value(mu_path: np.ndarray, _sigma_path: np.ndarray, _cfg: dict) -> float:
    """Terminal utility: max路径期望 value。U = max_p μ_p。"""
    return float(np.max(mu_path))


def _utility_prob_best(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    """Terminal utility: 最优路径的概率正确选择（PCS）。

    通过 Monte Carlo 采样近似：先在 14 个节点层面采样 hidden reward，
    再按合法路径求和。这样能保留路径共享节点带来的相关性。

        node_samples_j ~ N(mu_j, sigma_j^2)
        path_samples_p = sum_{j in path p} node_samples_j
        U_PCS = max_p P(path p is sampled best)

    返回值同时包含标量 utility 和每条 path 的 PCS，供 final choice 复用。
    """
    n = int(cfg["pcs_samples"])
    mu_node = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_node = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_node <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    node_samples = rng.normal(
        loc=mu_node,
        scale=np.maximum(sigma_node, 1e-16),
        size=(n, NODE_COUNT),
    )
    path_samples = np.sum(node_samples[:, path_indices], axis=2)
    sampled_best = np.argmax(path_samples, axis=1)
    pcs = np.bincount(sampled_best, minlength=path_indices.shape[0]).astype(np.float64) / float(n)
    return float(float(cfg["prob_best_terminal_scale"]) * np.max(pcs)), pcs


def _utility_risk_adjusted(mu_path: np.ndarray, sigma_path: np.ndarray, cfg: dict) -> float:
    """Terminal utility: 风险调整期望值（线性）。

        U_RA = max_p (β_v · μ_p − β_u · σ_p)

    β_v > 0 鼓励高期望路径；β_u > 0 惩罚不确定性。
    """
    beta_v = float(cfg["beta_utility_v"])
    beta_u = float(cfg["beta_utility_u"])
    scores = beta_v * mu_path - beta_u * sigma_path
    return float(np.max(scores))


def _utility_soft_risk_adjusted(mu_path: np.ndarray, sigma_path: np.ndarray, cfg: dict) -> float:
    """Terminal utility: 软风险调整（logsumexp 版本）。

        U_SRA = τ log Σ_p exp((β_v · μ_p − β_u · σ_p) / τ)

    相比 hard-max，logsumexp 在 planning 中更平滑，梯度更稳定；
    当 β_v 很大时与 risk_adjusted 收敛一致。
    """
    beta_v = float(cfg["beta_utility_v"])
    beta_u = float(cfg["beta_utility_u"])
    tau = float(cfg["soft_utility_tau"])
    scores = beta_v * mu_path - beta_u * sigma_path
    scaled = scores / tau
    max_scaled = float(np.max(scaled))
    return float(tau * (max_scaled + np.log(np.sum(np.exp(scaled - max_scaled)))))


def terminal_utility(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    cfg: dict,
    rng: np.random.Generator | None = None,
) -> float:
    """分发到对应 utility_mode 的终端价值函数。

    Args:
        mu: ndarray(14,) — 节点层 belief 均值。
        sigma: ndarray(14,) — 节点层 belief 标准差。
        geom: dict — 几何常量（需要 path_indices）。
        cfg: dict — 已规范化的 planning_config。
        rng: 仅 prob_best 模式需要；其他模式可以传 None。

    Returns:
        标量 float，当前 belief 下的终端效用。
    """
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    mode = str(cfg["utility_mode"])

    if mode == "expected_value":
        return _utility_expected_value(mu_path, sigma_path, cfg)
    if mode == "risk_adjusted":
        return _utility_risk_adjusted(mu_path, sigma_path, cfg)
    if mode == "soft_risk_adjusted":
        return _utility_soft_risk_adjusted(mu_path, sigma_path, cfg)
    if mode == "prob_best":
        if rng is None:
            raise ValueError("prob_best utility_mode requires rng.")
        value, _pcs = _utility_prob_best(mu, sigma, path_indices, cfg, rng)
        return value
    raise ValueError(f"Unknown utility_mode {mode!r}.")


def planning_update(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    observation: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> tuple[np.ndarray, np.ndarray]:
    """用显式 observation 向量执行一次贝叶斯 belief update。

    ``belief.bayesian_update`` 的参数名仍叫 ``node_rewards``，因为它来自
    descriptive replay 语境；在 optimal planner 中，这个位置实际上传入的是
    "本次注视得到的观测向量 observation"。公式完全相同：

        prior belief + noisy observation -> posterior belief
    """
    return bayesian_update(
        mu=mu,
        sigma=sigma,
        fixation_node=fixation_node,
        node_rewards=observation,
        dist_matrix=dist_matrix,
        sigma_min=sigma_min,
        alpha_obs=alpha_obs,
    )


def sample_environment_observation(
    node_rewards: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """execution 阶段：从真实 hidden reward 生成一次实际观测。

    这是"真的看了一眼"时调用的函数。给定真实 ``node_rewards`` 和注视位置
    ``fixation_node``，按任务 observation noise 生成：

        y = node_rewards + epsilon
        epsilon_j ~ Normal(0, obs_noise_j^2(fixation_node))

    与 planning 阶段不同，这里可以使用真实 hidden reward，因为动作已经被选中并执行。
    该函数等价于 ``sampled_mean_environment_observation(..., n_samples=1)``，
    保留为低层采样工具；配置层不再使用 ``noisy`` 这个模式名。
    """
    return sampled_mean_environment_observation(
        node_rewards,
        fixation_node,
        dist_matrix,
        sigma_min,
        alpha_obs,
        n_samples=1,
        rng=rng,
    )


def sampled_mean_environment_observation(
    node_rewards: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    n_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """execution 阶段：生成 fit-compatible sampled_mean observation。

    一次 fixation 内部平均 ``M`` 次 noisy observation，得到：

        o_j = r_j + z_j * sigma_obs,j / sqrt(M)

    后续 belief update 仍使用原始 ``sigma_obs,j^2`` 作为 likelihood 方差，
    与 descriptive fit 中的 ``observation_mode=sampled_mean`` 保持一致。
    """
    return sampled_mean_observation(
        node_rewards,
        fixation_node,
        dist_matrix,
        sigma_min,
        alpha_obs,
        n_samples=n_samples,
        rng=rng,
    )


def predictive_observation_samples(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    n_samples: int,
    rng: np.random.Generator,
    observation_average_samples: int = 1,
) -> np.ndarray:
    """planning 阶段：从 predictive distribution 采样"可能观测"。

    在脑内评估候选动作时，agent 不能偷看真实 ``node_rewards``。它只能根据
    当前 belief 想象：如果下一眼看 ``fixation_node``，可能会看到什么。

    对每个节点 j：

        y_j | belief, fixation ~ Normal(mu_j, sigma_j^2 + obs_noise_j^2 / M)

    其中 ``M=observation_average_samples``。M=1 时就是单次 noisy
    observation；M>1 时对应 fit-compatible sampled_mean 执行观测。

    返回 shape=(n_samples, 14)，每一行都是一次可能的未来观测。
    """
    count = int(n_samples)
    if count < 1:
        raise ValueError(f"n_samples must be at least 1, got {count}.")
    average_count = int(observation_average_samples)
    if average_count < 1:
        raise ValueError(f"observation_average_samples must be at least 1, got {average_count}.")
    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must contain strictly positive values.")

    noise_sq = obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs) / float(average_count)
    predictive_std = np.sqrt(np.square(sigma_array, dtype=np.float64) + noise_sq)
    return (
        mu_array[None, :]
        + rng.normal(loc=0.0, scale=1.0, size=(count, NODE_COUNT)) * predictive_std[None, :]
    ).astype(np.float64)


def stop_value(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    cfg: dict | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """计算'现在停止'的价值 V_stop。

    根据 cfg["utility_mode"] 分发到对应终端效用：

    - expected_value: V_stop = max_p mu_path[p]
    - prob_best: V_stop = max_p P(path p 在采样中胜出)，即理性选择下的最高可达 PCS
    - risk_adjusted: V_stop = max_p(beta_v * mu_p - beta_u * sigma_p)
    - soft_risk_adjusted: V_stop = logsumexp(beta_v * mu_p - beta_u * sigma_p)

    cfg=None 时退回 expected_value 默认行为（向后兼容）。
    """
    if cfg is None:
        cfg = normalize_planning_config(None)
    return terminal_utility(mu, sigma, geom, cfg, rng)


def _fixation_cost(current_fixation: int, fixation_node: int, dist_matrix: np.ndarray, cfg: dict) -> float:
    """计算执行某个 fixation action 的成本。"""
    return float(cfg["fixation_cost"]) + float(cfg["saccade_cost"]) * float(
        dist_matrix[current_fixation, fixation_node]
    )


def _child_value(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geom: dict,
    agent_params: dict[str, float],
    cfg: dict,
    depth: int,
    rng: np.random.Generator,
    common_eps: np.ndarray | None = None,
) -> float:
    """递归计算某个观测样本更新 belief 后的未来价值。

    这个函数对应 Bellman 方程里的 V_{h-1}(b')：

    - 如果 depth 已经为 0，就只能停止，返回 stop_value；
    - 如果还有规划深度，就再次枚举 stop/fixate 的动作价值，返回两者最大值。

    common_eps 参数用于 Common Random Numbers (CRN)：在同一深度的不同 fixation
    评估中使用相同的随机样本，以减少 Monte Carlo 方差，使 action 价值比较更稳定。
    """
    if depth <= 0:
        return stop_value(mu, sigma, geom, cfg, rng)
    values = _action_values_normalized(
        mu, sigma, current_fixation, geom, agent_params, cfg, depth, rng, common_eps
    )
    best_fixation = float(np.max(values["fixations"]))
    return float(max(float(values["stop"]), best_fixation))


def _observations_for_planning_action(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation_node: int,
    dist_matrix: np.ndarray,
    agent_params: dict[str, float],
    cfg: dict,
    rng: np.random.Generator,
    common_eps: np.ndarray | None,
) -> np.ndarray:
    """为"某一个候选 fixation 动作"生成 planning 用的未来观测样本。

    这是理解 planner 的关键函数之一。

    参数里的 ``fixation_node`` 不是已经实际执行的注视点，而是当前正在评估的
    候选动作。例如 ``_action_values_normalized`` 会依次传入 1,2,...,14，
    含义分别是：

        如果下一眼看 1，可能看到哪些 observation？
        如果下一眼看 2，可能看到哪些 observation？
        ...
        如果下一眼看 14，可能看到哪些 observation？

    对每个候选动作，函数返回若干个 14 维 observation 样本，用于近似：

        E_y [ V(B(b, fixation_node, y)) ]

    返回:
        ndarray(mc_samples, 14)，每一行是一种"看该候选点后可能出现的观测"。
    """
    # mean 模式是确定性近似：只用 predictive mean y=mu，不做 Monte Carlo。
    # 它适合 debug，但不能完整表达 observation 改变未来路径排序的价值。
    if cfg["expectation_mode"] == "mean":
        return as_float64_vector(mu, NODE_COUNT, "mu")[None, :]

    mu_array = as_float64_vector(mu, NODE_COUNT, "mu")
    sigma_array = as_float64_vector(sigma, NODE_COUNT, "sigma")

    # 如果假设看 fixation_node，任务 observation model 告诉我们：
    # 每个节点会有多大的观测噪声。被看点附近噪声小，远处噪声大。
    noise_sq = obs_noise_sq(
        fixation_node,
        dist_matrix,
        agent_params["sigma_min_explore"],
        agent_params["alpha_obs_explore"],
    )
    if cfg["execution_observation_mode"] == "sampled_mean":
        # fit-compatible sampled_mean: M 次 noisy observation 的均值作为
        # observation value；均值观测的生成噪声按 1/M 缩小。
        noise_sq = noise_sq / float(cfg["execution_observation_samples"])
    elif cfg["execution_observation_mode"] == "oracle":
        # oracle 执行观测直接返回 hidden reward，因此 predictive uncertainty
        # 只来自当前 belief 对 hidden reward 的不确定性。
        noise_sq = np.zeros_like(noise_sq, dtype=np.float64)

    # planning 时真实 reward 不可见，只能从当前 belief 的预测分布采样：
    #
    #   y_j | b, f ~ Normal(mu_j, sigma_j^2 + noise_j^2(f) / M)
    #
    # sigma_j^2 是 hidden reward 在当前 belief 下的不确定性；
    # noise_j^2(f) 是执行 fixation f 后观测本身的噪声。
    predictive_std = np.sqrt(np.square(sigma_array, dtype=np.float64) + noise_sq)

    # common_eps 让不同候选 fixation 使用同一批标准正态扰动。
    # 这样比较 Q(看1), Q(看2), ... 时，差异更多来自 action 本身，
    # 而不是 Monte Carlo 随机数碰巧不同。
    if common_eps is None:
        eps = rng.normal(loc=0.0, scale=1.0, size=(int(cfg["mc_samples"]), NODE_COUNT))
    else:
        eps = common_eps
    return (mu_array[None, :] + eps * predictive_std[None, :]).astype(np.float64)


def _action_values_normalized(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geom: dict,
    agent_params: dict[str, float],
    cfg: dict,
    depth: int,
    rng: np.random.Generator,
    common_eps: np.ndarray | None = None,
) -> dict[str, Any]:
    """计算当前 belief 下 stop 与 14 个 fixation 动作的 value.

    这是 planner 的核心 Bellman 近似。它做的事情是：

    1. 先计算"现在停止"的价值 ``stop``；
    2. 如果 depth=0，则不再考虑继续看，直接返回 stop；
    3. 如果 depth>0，则枚举所有候选 fixation 节点 1..14；
    4. 对每个候选节点 f：
       a. 假设下一眼看 f；
       b. 生成多种可能 observation；
       c. 对每种 observation 做 belief update；
       d. 递归计算更新后还能得到的未来价值；
       e. 平均这些未来价值，再减去注视成本，得到 Q(f)。

    注意：这里枚举的 14 个 fixation 都是"假设动作"。函数不会修改真实 trial
    状态，也不会真正追加 fixation_seq。真正执行动作发生在 ``run_optimal_trial``。

    common_eps: 若非 None，则在当前深度的 observation 采样中使用这批预生成的
    标准正态噪声（CRN）。若为 None，则在此处新生成一批用于本深度，并在递归调用
    child 时也传递同一批供下一深度使用，确保不同 fixation 子树之间的 CRN 对齐。
    """
    current = validate_fixation_node(current_fixation)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)

    # V_stop: 如果现在停止，基于当前路径 belief 能拿到的期望路径价值。
    stop = stop_value(mu, sigma, geom, cfg, rng)

    # fix_values[i] 对应"下一眼看节点 i+1"的 Q value。
    # 先填 -inf，这样 depth=0 时 fixation 动作天然不会被选中。
    fix_values = np.full(NODE_COUNT, -np.inf, dtype=np.float64)
    if int(depth) <= 0:
        return {"stop": stop, "fixations": fix_values}

    # 为所有候选动作预先生成同一批标准正态噪声，用于 common random numbers。
    # 若调用方已传入 common_eps，则沿用；否则在此处生成并复用于所有候选动作。
    if common_eps is None and cfg["expectation_mode"] == "mc":
        common_eps = rng.normal(loc=0.0, scale=1.0, size=(int(cfg["mc_samples"]), NODE_COUNT))

    # 枚举所有候选 fixation action。
    # 这一层循环是在"搜索下一眼看哪里"，不是实际注视 14 个点。
    for fixation_node in range(1, NODE_COUNT + 1):
        # 对当前候选动作 f，采样若干个"如果看 f 可能看到的 observation"。
        observations = _observations_for_planning_action(
            mu, sigma, fixation_node, dist_matrix, agent_params, cfg, rng, common_eps,
        )

        # child_values[k] 是第 k 个可能 observation 发生后，后续最优行动的价值。
        child_values = np.empty(observations.shape[0], dtype=np.float64)
        for sample_idx, observation in enumerate(observations):
            # 假设看 fixation_node 且看到 observation 后，belief 会变成 mu_next/sigma_next。
            # 这一步仍然是 planning 中的"想象更新"，不是实际 trial 状态更新。
            mu_next, sigma_next = planning_update(
                mu,
                sigma,
                fixation_node,
                observation,
                dist_matrix,
                agent_params["sigma_min_explore"],
                agent_params["alpha_obs_explore"],
            )
            # 在想象出的新 belief 上继续往前看 depth-1 层，同时传递 common_eps 保持 CRN 对齐。
            child_values[sample_idx] = _child_value(
                mu_next, sigma_next, fixation_node, geom, agent_params, cfg, int(depth) - 1, rng,
                common_eps,
            )

        # Q(f) = -cost(f) + E_y[V(next belief)]。
        # Monte Carlo 用 child_values 的平均来近似期望。
        fix_values[fixation_node - 1] = (
            -_fixation_cost(current, fixation_node, dist_matrix, cfg)
            + float(np.mean(child_values))
        )
    return {"stop": stop, "fixations": fix_values}


def action_values(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geom: dict,
    agent_params: dict | None,
    config: dict | None,
    depth: int,
    rng: np.random.Generator,
    model_spec: dict | None = None,
    common_eps: np.ndarray | None = None,
) -> dict[str, Any]:
    """公开入口：返回当前 belief 下 stop 和每个 fixation 的动作价值。

    返回结构：

        {
            "stop": float,              # 现在停止的价值
            "fixations": ndarray(14,),  # 看节点 1..14 的 Q value
        }

    调用方可以用它做诊断，比如查看 agent 为什么选择某个点。

    common_eps: 可选的预生成标准正态噪声，用于 Common Random Numbers (CRN) 以
    减少 Monte Carlo 方差。多个 action_values 调用使用同一批 common_eps 时，
    它们的 action 价值比较更稳定。
    """
    del model_spec
    agent = normalize_agent_params(agent_params)
    cfg = normalize_planning_config(config)
    return _action_values_normalized(mu, sigma, current_fixation, geom, agent, cfg, int(depth), rng, common_eps)


def optimal_action(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geom: dict,
    agent_params: dict | None,
    config: dict | None,
    depth: int,
    rng: np.random.Generator,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    """在 stop 和 14 个 fixation action 之间选择当前最优动作。

    流程：

    1. 调用 ``action_values`` 得到 V_stop 和 Q(看1)..Q(看14)；
    2. 找到 Q 最大的候选 fixation；
    3. 如果 V_stop >= max Q，则选择 stop；
    4. 否则选择 Q 最大的那个 fixation。

    tie-breaking：
        - ``np.argmax`` 会返回第一个最大值，因此 fixation 平局时选最小节点 ID；
        - stop 与 fixation 平局时选 stop，避免无收益地多看一眼。
    """
    values = action_values(mu, sigma, current_fixation, geom, agent_params, config, depth, rng, model_spec)
    fixation_values = np.asarray(values["fixations"], dtype=np.float64)
    best_idx = int(np.argmax(fixation_values))
    best_fixation_value = float(fixation_values[best_idx])
    stop = float(values["stop"])
    if stop >= best_fixation_value:
        return {
            "action": "stop",
            "fixation_node": None,
            "value": stop,
            "stop_value": stop,
            "fixation_values": fixation_values,
            "best_fixation": best_idx + 1,
            "best_fixation_value": best_fixation_value,
        }
    return {
        "action": "fixate",
        "fixation_node": best_idx + 1,
        "value": best_fixation_value,
        "stop_value": stop,
        "fixation_values": fixation_values,
        "best_fixation": best_idx + 1,
        "best_fixation_value": best_fixation_value,
    }


def _initial_belief_from_agent_params(
    node_rewards: np.ndarray,
    dist_matrix: np.ndarray,
    agent_params: dict[str, float],
    cfg: dict,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成探索开始前的初始 belief。

    ``execution_observation_mode`` 控制初始化观测：

    - ``sampled_mean``：M 次 noisy observation 的均值（默认，M=1 等价旧 noisy）；
    - ``oracle``：y = true reward（oracle/debug，不受感知噪声约束）。
    """
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu0 = np.full(NODE_COUNT, agent_params["mu_prior"], dtype=np.float64)
    sigma0 = np.full(NODE_COUNT, agent_params["sigma_prior"], dtype=np.float64)
    if cfg["execution_observation_mode"] == "oracle":
        observation = rewards.astype(np.float64)
    else:  # sampled_mean
        observation = sampled_mean_environment_observation(
            rewards,
            0,
            dist_matrix,
            agent_params["sigma_min_init"],
            agent_params["alpha_obs_init"],
            int(cfg["execution_observation_samples"]),
            rng,
        )
    mu, sigma = planning_update(
        mu0, sigma0, 0, observation, dist_matrix,
        agent_params["sigma_min_init"],
        agent_params["alpha_obs_init"],
    )
    return mu, sigma, observation


def _path_reward(node_rewards: np.ndarray, path: tuple[int, int, int]) -> float:
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    return float(sum(float(rewards[node - 1]) for node in path))


def _choose_final_path(
    mu: np.ndarray,
    sigma: np.ndarray,
    geom: dict,
    cfg: dict,
    rng: np.random.Generator,
) -> int:
    """根据 utility_mode 从最终 belief 选择路径索引（0-based）。

    最终路径选择规则与 terminal utility 保持一致：

    - expected_value:    argmax_p mu_path[p]
    - prob_best:         argmax_p P(path p 在采样中胜出) — 即 PCS 最高的路径
    - risk_adjusted:     argmax_p (beta_v * mu_p - beta_u * sigma_p)
    - soft_risk_adjusted:argmax_p (beta_v * mu_p - beta_u * sigma_p)（与 risk_adjusted 一致）
    """
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    mode = str(cfg["utility_mode"])

    if mode in ("expected_value", "prob_best"):
        if mode == "expected_value":
            return int(np.argmax(mu_path))
        _value, pcs = _utility_prob_best(mu, sigma, path_indices, cfg, rng)
        return int(np.argmax(pcs))

    if mode in ("risk_adjusted", "soft_risk_adjusted"):
        beta_v = float(cfg["beta_utility_v"])
        beta_u = float(cfg["beta_utility_u"])
        scores = beta_v * mu_path - beta_u * sigma_path
        return int(np.argmax(scores))

    raise ValueError(f"Unknown utility_mode {mode!r}.")


def run_optimal_trial(
    node_rewards: np.ndarray,
    geom: dict,
    agent_params: dict | None,
    config: dict | None,
    rng: np.random.Generator,
    max_steps: int | None = None,
    model_spec: dict | None = None,
) -> dict[str, Any]:
    """在一个固定 hidden reward trial 上运行 optimal agent。

    这是"真实执行"函数，与 ``_action_values_normalized`` 的 planning 模拟不同。
    每一步执行过程是：

    1. 用 ``optimal_action`` 在当前 belief 下搜索 stop / 看 1..14 的价值；
    2. 如果选择 stop，结束探索；
    3. 如果选择 fixate(f)，只真正执行这一个 f；
    4. 根据真实 hidden reward 生成本次 observation；
    5. 用该 observation 更新真实 belief trajectory；
    6. 进入下一步。

    最后根据最终 belief 选择 ``mu_path`` 最大的合法路径，并计算真实 reward。
    """
    del model_spec
    agent = normalize_agent_params(agent_params)
    cfg = normalize_planning_config(config)
    step_limit = int(cfg["max_steps"]) if max_steps is None else _as_nonnegative_int(max_steps, "max_steps")
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    legal_paths = list(geom["legal_paths"])

    # t=0: 先验 + 中心 O 初始化观测，得到探索开始前的 belief。
    mu, sigma, init_observation = _initial_belief_from_agent_params(rewards, dist_matrix, agent, cfg, rng)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

    current_fixation = 0
    fixation_seq: list[int] = []
    observation_seq: list[np.ndarray] = []
    action_value_traj: list[dict[str, Any]] = []
    stop_value_traj: list[float] = []
    total_cost = 0.0
    stopped = False

    mu_traj = [mu.copy()]
    sigma_traj = [sigma.copy()]
    mu_path_traj = [mu_path.copy()]
    sigma_path_traj = [sigma_path.copy()]

    for _ in range(step_limit):
        # planning/decision 阶段：
        # agent 只在脑内枚举所有候选点并计算 Q value，尚未真正看任何点。
        decision = optimal_action(
            mu, sigma, current_fixation, geom, agent, cfg, int(cfg["planning_depth"]), rng,
        )
        action_value_traj.append(decision)
        stop_value_traj.append(float(decision["stop_value"]))
        if decision["action"] == "stop":
            stopped = True
            break

        # execution 阶段：
        # 只执行刚刚选中的 fixation_node，而不是执行 planning 中枚举过的所有点。
        fixation_node = int(decision["fixation_node"])
        total_cost += _fixation_cost(current_fixation, fixation_node, dist_matrix, cfg)
        fixation_seq.append(fixation_node)

        # 生成"实际看这一眼"得到的 observation。
        # sampled_mean 模式使用 M 次 noisy observation 的均值；
        # oracle 模式直接使用 true reward，只作为性能上界/debug。
        if cfg["execution_observation_mode"] == "oracle":
            observation = rewards.astype(np.float64)
        else:  # sampled_mean
            observation = sampled_mean_environment_observation(
                rewards,
                fixation_node,
                dist_matrix,
                agent["sigma_min_explore"],
                agent["alpha_obs_explore"],
                int(cfg["execution_observation_samples"]),
                rng,
            )
        observation_seq.append(observation)

        # 用实际 observation 更新真实 belief trajectory。
        mu, sigma = planning_update(
            mu,
            sigma,
            fixation_node,
            observation,
            dist_matrix,
            agent["sigma_min_explore"],
            agent["alpha_obs_explore"],
        )
        mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
        mu_traj.append(mu.copy())
        sigma_traj.append(sigma.copy())
        mu_path_traj.append(mu_path.copy())
        sigma_path_traj.append(sigma_path.copy())
        current_fixation = fixation_node

    # 如果不是主动 stop，而是因为达到 max_steps 被截断，则 forced_stop=True。
    forced_stop = bool(step_limit > 0 and not stopped and len(fixation_seq) >= step_limit)

    # 结束后按 utility_mode 一致的选择规则选出最终路径。
    chosen_idx = _choose_final_path(mu, sigma, geom, cfg, rng)
    chosen_path = tuple(int(node) for node in legal_paths[chosen_idx])
    reward = _path_reward(rewards, chosen_path)
    return {
        "node_rewards": rewards,
        "fixation_seq": fixation_seq,
        "chosen_path": chosen_path,
        "reward": reward,
        "utility": float(reward - total_cost),
        "total_cost": float(total_cost),
        "forced_stop": forced_stop,
        "init_observation": init_observation,
        "observation_seq": (
            np.vstack(observation_seq).astype(np.float64)
            if observation_seq
            else np.empty((0, NODE_COUNT), dtype=np.float64)
        ),
        "mu_traj": np.vstack(mu_traj).astype(np.float64),
        "sigma_traj": np.vstack(sigma_traj).astype(np.float64),
        "mu_path_traj": np.vstack(mu_path_traj).astype(np.float64),
        "sigma_path_traj": np.vstack(sigma_path_traj).astype(np.float64),
        "action_value_traj": action_value_traj,
        "stop_value_traj": stop_value_traj,
        "config": dict(cfg),
        "agent_params": dict(agent),
    }


def run_optimal_batch(
    trials: list[dict],
    geom: dict,
    agent_params: dict | None,
    config: dict | None,
    seed: int = 0,
    n_repeats: int = 1,
    max_steps_mode: str = "fixed",
    model_spec: dict | None = None,
) -> list[dict[str, Any]]:
    """批量运行 optimal agent。

    ``max_steps_mode``:

    - ``fixed``：每个 trial 都使用 config["max_steps"]；
    - ``observed``：每个 trial 使用真实猴子 fixation_seq 的长度作为预算，
      便于比较"相同注视次数下 optimal agent 能做到什么"。
    """
    agent = normalize_agent_params(agent_params)
    cfg = normalize_planning_config(config)
    repeats = int(n_repeats)
    if repeats < 0:
        raise ValueError(f"n_repeats must be non-negative, got {repeats}.")
    mode = str(max_steps_mode).lower()
    if mode not in {"fixed", "observed"}:
        raise ValueError("max_steps_mode must be 'fixed' or 'observed'.")

    rng = np.random.default_rng(int(seed))
    results: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for trial in trials:
            step_limit = (
                len(trial.get("fixation_seq", ()))
                if mode == "observed"
                else int(cfg["max_steps"])
            )
            result = run_optimal_trial(
                trial["node_rewards"],
                geom,
                agent,
                cfg,
                rng,
                max_steps=step_limit,
                model_spec=model_spec,
            )
            result["trial_id"] = int(trial["trial_id"])
            result["repeat"] = int(repeat)
            result["max_steps_used"] = int(step_limit)
            results.append(result)
    return results


__all__ = [
    "DEFAULT_AGENT_PARAMS",
    "DEFAULT_PLANNING_CONFIG",
    "action_values",
    "normalize_agent_params",
    "normalize_planning_config",
    "optimal_action",
    "planning_config_suffix",
    "planning_update",
    "predictive_observation_samples",
    "run_optimal_batch",
    "run_optimal_trial",
    "sample_environment_observation",
    "sampled_mean_environment_observation",
    "stop_value",
    "terminal_utility",
]
