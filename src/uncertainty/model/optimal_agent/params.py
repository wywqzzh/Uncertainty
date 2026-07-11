# -*- coding: utf-8 -*-
"""Optimal-agent parameter defaults and normalization helpers."""

from __future__ import annotations

import numpy as np

from uncertainty.model.primitives import (
    SIGMA_MAX_CAP,
    endpoint_lambda,
    endpoint_sigma0_sigma_max,
    sigma0_sigma_max_to_eta_lambda_frac,
)
from uncertainty.model.descriptive.params import EXPLORE_FIXED_MU_PRIOR

_DEFAULT_ETA_INIT, _DEFAULT_LAMBDA_FRAC_INIT = sigma0_sigma_max_to_eta_lambda_frac(
    0.2,
    2.5,
    SIGMA_MAX_CAP,
)
_DEFAULT_ETA_EXPLORE, _DEFAULT_LAMBDA_FRAC_EXPLORE = sigma0_sigma_max_to_eta_lambda_frac(
    0.2,
    2.5,
    SIGMA_MAX_CAP,
)

# optimal agent 的内部世界模型参数。它们必须由调用方显式传入或使用这里的
# baseline 默认值；代码不会自动读取猴子拟合结果。若实验想复用猴子参数，
# 应在 CLI 中手动填入等价字段。
DEFAULT_AGENT_PARAMS: dict[str, object] = {
    "mu_prior": EXPLORE_FIXED_MU_PRIOR,
    "sigma_prior": 5.0,
    "eta_obs_init": _DEFAULT_ETA_INIT,
    "lambda_frac_obs_init": _DEFAULT_LAMBDA_FRAC_INIT,
    "eta_obs_explore": _DEFAULT_ETA_EXPLORE,
    "lambda_frac_obs_explore": _DEFAULT_LAMBDA_FRAC_EXPLORE,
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
    for key in ("eta_obs_init", "eta_obs_explore"):
        if not np.isfinite(normalized[key]):
            raise ValueError(f"{key} must be finite.")
    for key in ("lambda_frac_obs_init", "lambda_frac_obs_explore"):
        value = normalized[key]
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{key} must be in [0, 1].")
    endpoint_lambda(normalized["eta_obs_init"], normalized["lambda_frac_obs_init"], SIGMA_MAX_CAP)
    endpoint_lambda(normalized["eta_obs_explore"], normalized["lambda_frac_obs_explore"], SIGMA_MAX_CAP)
    return normalized


def agent_observation_params_from_sigmas(
    *,
    sigma0_init: float,
    sigma_max_init: float,
    sigma0_explore: float,
    sigma_max_explore: float,
) -> dict[str, float]:
    """Build internal agent observation params from endpoint sigmas."""
    eta_init, lambda_frac_init = sigma0_sigma_max_to_eta_lambda_frac(
        sigma0_init,
        sigma_max_init,
        SIGMA_MAX_CAP,
    )
    eta_explore, lambda_frac_explore = sigma0_sigma_max_to_eta_lambda_frac(
        sigma0_explore,
        sigma_max_explore,
        SIGMA_MAX_CAP,
    )
    return {
        "eta_obs_init": eta_init,
        "lambda_frac_obs_init": lambda_frac_init,
        "eta_obs_explore": eta_explore,
        "lambda_frac_obs_explore": lambda_frac_explore,
    }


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
    sigma0_init, sigma_max_init = endpoint_sigma0_sigma_max(
        agent["eta_obs_init"],
        agent["lambda_frac_obs_init"],
        SIGMA_MAX_CAP,
    )
    sigma0_explore, sigma_max_explore = endpoint_sigma0_sigma_max(
        agent["eta_obs_explore"],
        agent["lambda_frac_obs_explore"],
        SIGMA_MAX_CAP,
    )
    agent_part = (
        f"_prior-{_fmt_suffix_number(agent['mu_prior'])}-{_fmt_suffix_number(agent['sigma_prior'])}"
        f"_init-{_fmt_suffix_number(sigma0_init)}-{_fmt_suffix_number(sigma_max_init)}"
        f"_explore-{_fmt_suffix_number(sigma0_explore)}-{_fmt_suffix_number(sigma_max_explore)}"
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


__all__ = [
    "DEFAULT_AGENT_PARAMS",
    "DEFAULT_PLANNING_CONFIG",
    "PROB_BEST_TERMINAL_SCALE",
    "agent_observation_params_from_sigmas",
    "normalize_agent_params",
    "normalize_planning_config",
    "planning_config_suffix",
]
