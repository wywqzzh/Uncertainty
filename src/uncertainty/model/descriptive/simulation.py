# 生成式仿真模块：基于已拟合的三阶段模型参数，合成完整的 trial 数据。
# 核心流程：初始化信念 → 循环采样注视点并贝叶斯更新 → 停止判断 → 最终选择。
# 主要对外接口：simulate_trial() 生成单个 trial，simulate_batch() 批量生成。
from __future__ import annotations

import numpy as np

from uncertainty.model.primitives import (
    bayesian_update_from_noise_sq,
    compute_path_stats,
    forget_unfixated_beliefs,
    sampled_mean_observation_from_noise_sq,
)
from .generative import (
    _observation_noise_sq,
    choice_prob,
    init_belief,
    decision_certainty,
    fixation_prob,
    stop_probability,
)
from uncertainty.task import NODE_COUNT, PATH_COUNT
from .params import get_update_params
from .params import normalize_model_spec


# simulate_trial：生成单个合成 trial
# 仿真循环 = 初始化 → 注视采样 → 更新 → 停止检查 → 选择
#   - 初始化：用 init_belief 计算先验 mu/sigma，再计算路径层面的先验
#   - 注视采样：每步用 fixation_prob 算 14 个节点的采样概率，按概率抽取下一注视节点
#   - 更新：用 bayesian_update 根据观测到的 reward 更新 mu/sigma
#   - 停止检查：用 stop_probability 算停止概率，按概率决定是否终止
#   - 选择：退出探索后，用 choice_prob 算路径选择概率，最终抽取 chosen_path
# forced_stop 机制：若在 max_steps 步内从未触发停止，forced_stop=True 表示被强制截断。
def simulate_trial(
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    node_rewards: np.ndarray,
    geom: dict,
    model_spec: dict | None = None,
    max_steps: int = 20,
    rng: np.random.Generator | None = None,
) -> dict:
    """从三阶段模型生成一个合成 trial。"""
    spec = normalize_model_spec(model_spec)
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}.")
    if rng is None:
        rng = np.random.default_rng()

    # ── 准备几何数据 ──
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    legal_paths = list(geom["legal_paths"])
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)

    # ── 步骤 1：初始化信念 ──
    # 使用先验参数和节点 reward 计算节点层面的初始 mu 和 sigma
    mu, sigma = init_belief(
        node_rewards,
        dist_matrix,
        explore_params,
        spec,
        rng=rng,
    )
    # 将节点层面信念投影到路径层面
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    # 提取探索阶段的 additive-power 观测噪声参数。
    update_params_explore = get_update_params(
        explore_params,
        "explore",
        spec,
    )

    fixation_seq: list[int] = []  # 注视节点序列
    d_seq: list[float] = []      # 决策确定性序列 D(t)
    current_fixation = 0         # 当前注视节点（0 表示无注视 / 中心点）
    forced_stop = False          # 是否因达到 max_steps 而强制截断

    # 计算初始决策确定性并判断是否在 step 0 就停止
    d_t = decision_certainty(mu_path, sigma_path)
    d_seq.append(d_t)
    stop_now = rng.random() < stop_probability(
        d_t,
        float(stop_params["theta_stop"]),
        float(stop_params["beta_s"]),
    )

    # ── 步骤 2-4：探索循环（注视采样 → 更新 → 停止检查）──
    if not stop_now:
        for _ in range(max_steps):
            # 步骤 2：计算注视概率并采样下一注视节点
            # fixation_prob 基于 value/uncertainty/distance 及 bias 计算 14 个节点的采样权重
            prob = fixation_prob(
                mu,
                sigma,
                current_fixation,
                dist_matrix,
                side_left_mask,
                position_class_index,
                float(explore_params["beta_v"]),
                float(explore_params["beta_u"]),
                float(explore_params["beta_d"]),
                float(explore_params.get("beta_side", 0.0)),
                float(explore_params.get("beta_switch", 0.0)),
                float(explore_params.get("beta_class1", 0.0)),
                float(explore_params.get("beta_class2", 0.0)),
                float(explore_params.get("beta_class3", 0.0)),
                model_spec=spec,
            )
            fixation_node = int(rng.choice(NODE_COUNT, p=prob)) + 1  # 内部 0..13 → 外部 1..14
            fixation_seq.append(fixation_node)

            # 步骤 3：贝叶斯更新——将 new_fixation 产生的观测纳入 mu/sigma
            noise_sq = _observation_noise_sq(
                fixation_node,
                dist_matrix,
                update_params_explore,
            )
            observation = node_rewards
            if spec.get("observation_mode", "expected") == "sampled_mean":
                observation = sampled_mean_observation_from_noise_sq(
                    node_rewards,
                    noise_sq,
                    n_samples=spec.get("observation_samples", 1),
                    rng=rng,
                )
            mu, sigma = bayesian_update_from_noise_sq(
                mu,
                sigma,
                observation,
                noise_sq,
                observation_samples=(
                    int(spec.get("observation_samples", 1))
                    if spec.get("observation_mode", "expected") == "sampled_mean"
                    else 1
                ),
            )
            if spec.get("forgetting", False):
                mu, sigma = forget_unfixated_beliefs(
                    mu,
                    sigma,
                    fixation_node,
                    float(explore_params["mu_prior"]),
                    float(explore_params["sigma_prior"]),
                    float(explore_params["retention"]),
                )
            # 更新后重新计算路径层面的信念和决策确定性
            mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
            current_fixation = fixation_node

            d_t = decision_certainty(mu_path, sigma_path)
            d_seq.append(d_t)

            # 步骤 4：停止检查——按 stop_probability 随机决定是否终止探索
            should_stop = rng.random() < stop_probability(
                d_t,
                float(stop_params["theta_stop"]),
                float(stop_params["beta_s"]),
            )
            if should_stop:
                break
        else:
            # for 循环正常结束（未被 break）→ 达到 max_steps 仍不停止
            forced_stop = True

    # ── 步骤 5：路径选择 ──
    # choice_prob 基于最后信念的 value/uncertainty 计算每条路径的选择概率
    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        model_spec=spec,
    )
    chosen_idx = int(rng.choice(PATH_COUNT, p=choice_probs))
    chosen_path = legal_paths[chosen_idx]
    reward = float(sum(float(node_rewards[node - 1]) for node in chosen_path))

    return {
        "fixation_seq": fixation_seq,
        "chosen_path": chosen_path,
        "forced_stop": forced_stop,
        "D_seq": d_seq,
        "choice_probs": choice_probs,
        "reward": reward,
    }


# simulate_batch：在固定 reward 配置下批量生成 n_repeats 个合成 trial
# 内部使用同一个 rng 连续调用 simulate_trial()，保证序列可复现。
def simulate_batch(
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    node_rewards: np.ndarray,
    geom: dict,
    model_spec: dict | None = None,
    n_repeats: int = 200,
    max_steps: int = 20,
    seed: int = 0,
) -> list[dict]:
    """在固定 reward 配置下重复调用 `simulate_trial`。"""
    if n_repeats < 0:
        raise ValueError(f"n_repeats must be non-negative, got {n_repeats}.")
    rng = np.random.default_rng(seed)
    return [
        simulate_trial(
            explore_params=explore_params,
            stop_params=stop_params,
            choice_params=choice_params,
            node_rewards=node_rewards,
            geom=geom,
            model_spec=model_spec,
            max_steps=max_steps,
            rng=rng,
        )
        for _ in range(n_repeats)
    ]
