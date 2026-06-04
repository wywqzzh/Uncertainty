# -*- coding: utf-8 -*-
"""Optimal agent 参数搜索的纯计算工具。

这里放与 CLI 无关的部分：参数网格生成、单次运行结果汇总、排序规则。
脚本层负责并行、I/O 和进度日志。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np

from uncertainty.model.task import NODE_COUNT


YAYA_AGENT_PARAMS = {
    "mu_prior": 3.5,
    "sigma_prior": 5.0,
    "sigma_min_init": 0.946,
    "alpha_obs_init": 4.899,
    "sigma_min_explore": 3.0,
    "alpha_obs_explore": 2.327,
}


SEARCH_FIELDNAMES = [
    "stage",
    "task_id",
    "utility_mode",
    "seed",
    "n_repeats",
    "n_trials",
    "execution_observation_mode",
    "execution_observation_samples",
    "accuracy",
    "no_look_accuracy",
    "mean_reward",
    "mean_no_look_reward",
    "mean_utility",
    "mean_regret",
    "mean_n_fixations",
    "forced_stop_rate",
    "runtime_seconds",
    "fixation_cost",
    "saccade_cost",
    "beta_utility_v",
    "beta_utility_u",
    "soft_utility_tau",
    "mc_samples",
    "pcs_samples",
    "prob_best_terminal_scale",
    "max_steps",
    "planning_depth",
]


def stage_a_specs() -> list[dict[str, Any]]:
    """第一轮 Yaya_mask 粗搜网格。

    网格刻意偏向低 fixation / saccade cost，因为当前 observation kernel 噪声
    较大，稍高成本就可能让 agent 过早停止。
    """
    fixation_costs = [0.0, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05]
    saccade_costs = [0.0, 0.001, 0.005]
    mc_samples_values = [8, 16]
    pcs_samples_values = [32, 64]
    beta_v_values = [0.5, 1.0, 2.0]
    beta_u_values = [0.0, 0.5, 1.0, 2.0]
    tau_values = [0.5, 1.0, 2.0]

    specs: list[dict[str, Any]] = []

    for fixation_cost in fixation_costs:
        for saccade_cost in saccade_costs:
            for mc_samples in mc_samples_values:
                specs.append(
                    _spec(
                        "expected_value",
                        fixation_cost,
                        saccade_cost,
                        mc_samples=mc_samples,
                        pcs_samples=1,
                    )
                )

    for fixation_cost in fixation_costs:
        for saccade_cost in saccade_costs:
            for mc_samples in mc_samples_values:
                for pcs_samples in pcs_samples_values:
                    specs.append(
                        _spec(
                            "prob_best",
                            fixation_cost,
                            saccade_cost,
                            mc_samples=mc_samples,
                            pcs_samples=pcs_samples,
                        )
                    )

    for fixation_cost in fixation_costs:
        for saccade_cost in saccade_costs:
            for mc_samples in mc_samples_values:
                for beta_v in beta_v_values:
                    for beta_u in beta_u_values:
                        specs.append(
                            _spec(
                                "risk_adjusted",
                                fixation_cost,
                                saccade_cost,
                                beta_utility_v=beta_v,
                                beta_utility_u=beta_u,
                                mc_samples=mc_samples,
                                pcs_samples=1,
                            )
                        )

    for fixation_cost in fixation_costs:
        for saccade_cost in saccade_costs:
            for mc_samples in mc_samples_values:
                for beta_v in beta_v_values:
                    for beta_u in beta_u_values:
                        for tau in tau_values:
                            specs.append(
                                _spec(
                                    "soft_risk_adjusted",
                                    fixation_cost,
                                    saccade_cost,
                                    beta_utility_v=beta_v,
                                    beta_utility_u=beta_u,
                                    soft_utility_tau=tau,
                                    mc_samples=mc_samples,
                                    pcs_samples=1,
                                )
                            )
    return specs


def pilot_specs() -> list[dict[str, Any]]:
    """很小的 smoke-test 网格，用于验证搜索脚本和并行环境。"""
    return [
        _spec("expected_value", 0.0, 0.0, mc_samples=4, pcs_samples=1),
        _spec("expected_value", 0.005, 0.0, mc_samples=4, pcs_samples=1),
        _spec("prob_best", 0.0, 0.0, mc_samples=4, pcs_samples=16),
        _spec("risk_adjusted", 0.0, 0.0, beta_utility_v=1.0, beta_utility_u=0.5, mc_samples=4, pcs_samples=1),
        _spec(
            "soft_risk_adjusted",
            0.0,
            0.0,
            beta_utility_v=1.0,
            beta_utility_u=0.5,
            soft_utility_tau=1.0,
            mc_samples=4,
            pcs_samples=1,
        ),
    ]


def planning_config_from_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """将搜索 spec 转成 ``run_optimal_batch`` 可用的 planning config。"""
    return {
        "fixation_cost": float(spec["fixation_cost"]),
        "saccade_cost": float(spec["saccade_cost"]),
        "max_steps": int(spec.get("max_steps", 8)),
        "planning_depth": int(spec.get("planning_depth", 1)),
        "mc_samples": int(spec["mc_samples"]),
        "expectation_mode": "mc",
        "execution_observation_mode": "sampled_mean",
        "execution_observation_samples": int(spec.get("execution_observation_samples", 1)),
        "utility_mode": str(spec["utility_mode"]),
        "allow_revisit": True,
        "beta_utility_v": float(spec["beta_utility_v"]),
        "beta_utility_u": float(spec["beta_utility_u"]),
        "soft_utility_tau": float(spec["soft_utility_tau"]),
        "pcs_samples": int(spec["pcs_samples"]),
        "prob_best_terminal_scale": float(spec.get("prob_best_terminal_scale", 10.0)),
    }


def summarize_optimal_results(results: list[dict[str, Any]], geom: dict) -> dict[str, float | int]:
    """把 ``run_optimal_batch`` 的 trajectory 结果压成搜索指标。"""
    legal_paths = [tuple(int(node) for node in path) for path in geom["legal_paths"]]
    if not results:
        raise ValueError("results must not be empty.")

    is_oracle: list[float] = []
    no_look_is_oracle: list[float] = []
    rewards: list[float] = []
    no_look_rewards: list[float] = []
    utilities: list[float] = []
    regrets: list[float] = []
    n_fixations: list[float] = []
    forced_stops: list[float] = []

    for result in results:
        node_rewards = _node_rewards(result)
        chosen_path = tuple(int(node) for node in result["chosen_path"])
        oracle_idx, oracle_path, oracle_reward = _oracle_path(node_rewards, legal_paths)
        no_look_idx = int(np.argmax(np.asarray(result["mu_path_traj"], dtype=np.float64)[0]))
        no_look_path = legal_paths[no_look_idx]
        reward = float(result["reward"])
        no_look_reward = _path_reward(node_rewards, no_look_path)

        is_oracle.append(float(chosen_path == oracle_path))
        no_look_is_oracle.append(float(no_look_idx == oracle_idx))
        rewards.append(reward)
        no_look_rewards.append(no_look_reward)
        utilities.append(float(result["utility"]))
        regrets.append(float(oracle_reward - reward))
        n_fixations.append(float(len(result.get("fixation_seq", ()))))
        forced_stops.append(float(bool(result.get("forced_stop", False))))

    return {
        "n_trials": int(len(results)),
        "accuracy": float(np.mean(is_oracle)),
        "no_look_accuracy": float(np.mean(no_look_is_oracle)),
        "mean_reward": float(np.mean(rewards)),
        "mean_no_look_reward": float(np.mean(no_look_rewards)),
        "mean_utility": float(np.mean(utilities)),
        "mean_regret": float(np.mean(regrets)),
        "mean_n_fixations": float(np.mean(n_fixations)),
        "forced_stop_rate": float(np.mean(forced_stops)),
    }


def best_rows_by_model(rows: Iterable[dict[str, Any]], top_n: int = 10) -> list[dict[str, Any]]:
    """按模型分别返回排序后的 top rows。"""
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[str(row["utility_mode"])].append(row)

    selected: list[dict[str, Any]] = []
    for mode in sorted(by_mode):
        selected.extend(sorted(by_mode[mode], key=search_sort_key)[:top_n])
    return selected


def search_sort_key(row: dict[str, Any]) -> tuple:
    """搜索结果排序：accuracy 优先，采样成本和注视次数其次。"""
    return (
        -float(row["accuracy"]),
        int(row["mc_samples"]),
        int(row["pcs_samples"]),
        float(row["mean_n_fixations"]),
        float(row["mean_regret"]),
        -float(row["mean_utility"]),
    )


def make_task_id(spec: dict[str, Any], seed: int) -> str:
    parts = [
        str(spec["utility_mode"]),
        f"exec={spec.get('execution_observation_mode', 'sampled_mean')}",
        f"execn={int(spec.get('execution_observation_samples', 1))}",
        f"steps={int(spec['max_steps'])}",
        f"depth={int(spec['planning_depth'])}",
        f"fc={_fmt(spec['fixation_cost'])}",
        f"sc={_fmt(spec['saccade_cost'])}",
        f"bv={_fmt(spec['beta_utility_v'])}",
        f"bu={_fmt(spec['beta_utility_u'])}",
        f"tau={_fmt(spec['soft_utility_tau'])}",
        f"mc={int(spec['mc_samples'])}",
        f"pcs={int(spec['pcs_samples'])}",
        f"pbscale={_fmt(spec.get('prob_best_terminal_scale', 10.0))}",
        f"seed={int(seed)}",
    ]
    return "|".join(parts)


def _spec(
    utility_mode: str,
    fixation_cost: float,
    saccade_cost: float,
    *,
    beta_utility_v: float = 1.0,
    beta_utility_u: float = 0.0,
    soft_utility_tau: float = 1.0,
    mc_samples: int,
    pcs_samples: int,
    prob_best_terminal_scale: float = 10.0,
) -> dict[str, Any]:
    return {
        "utility_mode": utility_mode,
        "fixation_cost": float(fixation_cost),
        "saccade_cost": float(saccade_cost),
        "beta_utility_v": float(beta_utility_v),
        "beta_utility_u": float(beta_utility_u),
        "soft_utility_tau": float(soft_utility_tau),
        "mc_samples": int(mc_samples),
        "pcs_samples": int(pcs_samples),
        "prob_best_terminal_scale": float(prob_best_terminal_scale),
        "max_steps": 8,
        "planning_depth": 1,
    }


def _fmt(value: Any) -> str:
    return f"{float(value):g}"


def _node_rewards(result: dict[str, Any]) -> np.ndarray:
    rewards = np.asarray(result["node_rewards"], dtype=np.float64)
    if rewards.shape != (NODE_COUNT,):
        raise ValueError(f"node_rewards must have shape ({NODE_COUNT},), got {rewards.shape}.")
    return rewards


def _path_reward(node_rewards: np.ndarray, path: tuple[int, int, int]) -> float:
    return float(sum(float(node_rewards[node - 1]) for node in path))


def _oracle_path(
    node_rewards: np.ndarray,
    legal_paths: list[tuple[int, int, int]],
) -> tuple[int, tuple[int, int, int], float]:
    values = np.array([_path_reward(node_rewards, path) for path in legal_paths], dtype=np.float64)
    idx = int(np.argmax(values))
    return idx, legal_paths[idx], float(values[idx])


__all__ = [
    "SEARCH_FIELDNAMES",
    "YAYA_AGENT_PARAMS",
    "best_rows_by_model",
    "make_task_id",
    "pilot_specs",
    "planning_config_from_spec",
    "search_sort_key",
    "stage_a_specs",
    "summarize_optimal_results",
]
