from __future__ import annotations

import numpy as np

from .core import (
    bayesian_update,
    choice_prob,
    compute_path_stats,
    decision_certainty,
    fixation_prob,
    stop_probability,
)
from .forward import _get_update_params, init_belief


def simulate_trial(
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    node_rewards: np.ndarray,
    geom: dict,
    max_steps: int = 20,
    rng: np.random.Generator | None = None,
) -> dict:
    """从三阶段模型生成一个合成 trial。

    仿真流程对应模型的生成故事：
    - 从中央注视初始化 belief；
    - 反复采样下一注视，并在每步后判断是否停止；
    - 在终止时的路径层 belief 上做最终选择。

    `max_steps` 只是工程上的离散 fixation 上限，并不是把文档中的 1.2 s 重新定义成
    固定步数。
    """
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps}.")
    if rng is None:
        rng = np.random.default_rng()

    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    legal_paths = list(geom["legal_paths"])
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)

    mu, sigma = init_belief(node_rewards, dist_matrix, explore_params)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    sigma_min_explore, alpha_obs_explore = _get_update_params(explore_params, "explore")

    fixation_seq: list[int] = []
    d_seq: list[float] = []
    current_fixation = 0
    forced_stop = False

    # stopping 在 t=0 也要评估，因为模型允许只靠中央注视形成的粗略 belief
    # 就直接停止探索。
    d_t = decision_certainty(mu_path, sigma_path)
    d_seq.append(d_t)

    stop_now = rng.random() < stop_probability(
        d_t,
        float(stop_params["theta_stop"]),
        float(stop_params["beta_s"]),
    )
    if not stop_now:
        for _ in range(max_steps):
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
                float(explore_params["beta_side"]),
                float(explore_params["beta_switch"]),
                float(explore_params["beta_class1"]),
                float(explore_params["beta_class2"]),
                float(explore_params["beta_class3"]),
            )
            # rng.choice 返回的是 0-based 数组位置，因此这里加 1 转回任务的 1-based 节点编号。
            fixation_node = int(rng.choice(14, p=prob)) + 1
            fixation_seq.append(fixation_node)

            mu, sigma = bayesian_update(
                mu,
                sigma,
                fixation_node,
                node_rewards,
                dist_matrix,
                sigma_min_explore,
                alpha_obs_explore,
            )
            mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
            current_fixation = fixation_node

            d_t = decision_certainty(mu_path, sigma_path)
            d_seq.append(d_t)
            should_stop = rng.random() < stop_probability(
                d_t,
                float(stop_params["theta_stop"]),
                float(stop_params["beta_s"]),
            )
            if should_stop:
                break
        else:
            forced_stop = True

    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
    )
    chosen_idx = int(rng.choice(8, p=choice_probs))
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


def simulate_batch(
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    node_rewards: np.ndarray,
    geom: dict,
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
            max_steps=max_steps,
            rng=rng,
        )
        for _ in range(n_repeats)
    ]
