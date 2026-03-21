from __future__ import annotations

import numpy as np

from .core import choice_prob, stop_probability
from .forward import run_trial_forward
from .utils import LOG_EPS, as_fixation_list, safe_log


def negll_exploration_trial(explore_params: dict, trial: dict, geom: dict) -> float:
    """计算单个 trial 的 exploration 负对数似然。

    拟合方式采用 teacher forcing：
    - 用真实历史 `f_1, ..., f_{t-1}` 更新 belief；
    - 评估模型给真实下一注视 `f_t` 分配的概率。

    这正对应 `model.md` 中定义的条件似然。
    """
    fixation_seq = as_fixation_list(trial["fixation_seq"])
    forward_out = run_trial_forward(
        explore_params=explore_params,
        node_rewards=trial["node_rewards"],
        fixation_seq=fixation_seq,
        geom=geom,
    )

    negll = 0.0
    for fixation_node, prob in zip(fixation_seq, forward_out["fix_prob_seq"], strict=True):
        # fixation_node 是 1-based 编号，而 prob 数组是面向节点 1..14 的 0-based 表示。
        negll -= float(safe_log(prob[fixation_node - 1]))
    return negll


def negll_exploration(explore_params: dict, trials: list[dict], geom: dict) -> float:
    """计算 subject 层面的 exploration 负对数似然。"""
    return float(sum(negll_exploration_trial(explore_params, trial, geom) for trial in trials))


def negll_stopping_trial(stop_params: dict, D_seq: np.ndarray) -> float:
    """计算单个 trial 的 stopping 负对数似然。

    对于长度为 T 的真实探索序列，stopping 标签定义为：

        y_0 = 0, ..., y_{T-1} = 0, y_T = 1

    也就是在前面所有 belief 状态下都继续探索，而在最后一个状态下停止。
    """
    d_values = np.asarray(D_seq, dtype=np.float64)
    if d_values.ndim != 1 or d_values.size == 0:
        raise ValueError(f"D_seq must be a non-empty 1D array, got {d_values.shape}.")

    labels = np.zeros(d_values.shape[0], dtype=np.float64)
    labels[-1] = 1.0
    probs = np.array(
        [
            stop_probability(d_t, float(stop_params["theta_stop"]), float(stop_params["beta_s"]))
            for d_t in d_values
        ],
        dtype=np.float64,
    )
    # 当 sigmoid 数值饱和时，显式 clip 可以避免出现 log(0)。
    probs = np.clip(probs, LOG_EPS, 1.0 - LOG_EPS)
    ll = labels * np.log(probs) + (1.0 - labels) * np.log1p(-probs)
    return float(-ll.sum())


def negll_stopping(stop_params: dict, D_seq_list: list[np.ndarray]) -> float:
    """计算 subject 层面的 stopping 负对数似然。"""
    return float(sum(negll_stopping_trial(stop_params, D_seq) for D_seq in D_seq_list))


def negll_choice_trial(
    choice_params: dict,
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
    chosen_index: int,
) -> float:
    """计算单个 trial 的 choice 负对数似然。"""
    probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        float(choice_params["beta_t2"]),
    )
    if chosen_index < 0 or chosen_index >= probs.shape[0]:
        raise ValueError(f"chosen_index must be in [0, 7], got {chosen_index}.")
    return -float(safe_log(probs[chosen_index]))


def negll_choice(
    choice_params: dict,
    final_states: list[tuple[np.ndarray, np.ndarray]],
    chosen_indices: list[int],
) -> float:
    """计算 subject 层面的 choice 负对数似然。"""
    return float(
        sum(
            negll_choice_trial(choice_params, mu_path, sigma_path, chosen_index)
            for (mu_path, sigma_path), chosen_index in zip(
                final_states,
                chosen_indices,
                strict=True,
            )
        )
    )
