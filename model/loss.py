from __future__ import annotations

import numpy as np

from .core import choice_prob, stop_probability
from .forward import run_trial_forward, run_trials_forward
from .utils import LOG_EPS, as_fixation_list, normalize_model_spec, safe_log


def negll_exploration_trial(
    explore_params: dict,
    trial: dict,
    geom: dict,
    model_spec: dict | None = None,
    global_scaler: dict | None = None,
) -> float:
    """计算单个 trial 的 exploration 负对数似然。"""
    fixation_seq = as_fixation_list(trial["fixation_seq"])
    spec = normalize_model_spec(model_spec)
    if spec["normalization"] == "global_scaling" and global_scaler is None:
        raise ValueError(
            "negll_exploration_trial with global_scaling requires a global_scaler; "
            "use negll_exploration over a trial list or pass the scaler explicitly."
        )
    forward_out = run_trial_forward(
        explore_params=explore_params,
        node_rewards=trial["node_rewards"],
        fixation_seq=fixation_seq,
        geom=geom,
        model_spec=spec,
        global_scaler=global_scaler,
    )

    negll = 0.0
    for fixation_node, prob in zip(fixation_seq, forward_out["fix_prob_seq"], strict=True):
        negll -= float(safe_log(prob[fixation_node - 1]))
    return negll


def negll_exploration(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> float:
    """计算 subject 层面的 exploration 负对数似然。"""
    belief_trajs, global_scaler = run_trials_forward(
        explore_params,
        trials,
        geom,
        model_spec=model_spec,
    )
    negll = 0.0
    for trial, forward_out in zip(trials, belief_trajs, strict=True):
        fixation_seq = as_fixation_list(trial["fixation_seq"])
        if normalize_model_spec(model_spec)["normalization"] == "global_scaling":
            if global_scaler is None and fixation_seq:
                raise ValueError("global_scaler is required for non-empty global_scaling trials.")
        for fixation_node, prob in zip(fixation_seq, forward_out["fix_prob_seq"], strict=True):
            negll -= float(safe_log(prob[int(fixation_node) - 1]))
    return float(negll)


def negll_stopping_trial(stop_params: dict, D_seq: np.ndarray) -> float:
    """计算单个 trial 的 stopping 负对数似然。"""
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
    model_spec: dict | None = None,
    global_scaler: dict | None = None,
) -> float:
    """计算单个 trial 的 choice 负对数似然。"""
    kwargs = {}
    if global_scaler is not None:
        kwargs = {
            "global_mean": global_scaler["mean"],
            "global_std": global_scaler["std"],
        }
    probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        model_spec=model_spec,
        **kwargs,
    )
    if chosen_index < 0 or chosen_index >= probs.shape[0]:
        raise ValueError(f"chosen_index must be in [0, 7], got {chosen_index}.")
    return -float(safe_log(probs[chosen_index]))


def negll_choice(
    choice_params: dict,
    final_states: list[tuple[np.ndarray, np.ndarray]],
    chosen_indices: list[int],
    model_spec: dict | None = None,
) -> float:
    """计算 subject 层面的 choice 负对数似然。"""
    spec = normalize_model_spec(model_spec)
    global_scaler = None
    if spec["normalization"] == "global_scaling" and final_states:
        mu_stack = np.concatenate([state[0] for state in final_states])
        sigma_stack = np.concatenate([state[1] for state in final_states])
        global_scaler = {
            "mean": np.array([mu_stack.mean(), sigma_stack.mean()], dtype=np.float64),
            "std": np.array([mu_stack.std(), sigma_stack.std()], dtype=np.float64),
        }
    return float(
        sum(
            negll_choice_trial(
                choice_params,
                mu_path,
                sigma_path,
                chosen_index,
                model_spec=spec,
                global_scaler=global_scaler,
            )
            for (mu_path, sigma_path), chosen_index in zip(
                final_states,
                chosen_indices,
                strict=True,
            )
        )
    )
