# -*- coding: utf-8 -*-
# constants.py — 全局编译时常量定义
#
# 本模块定义整个模型库中固定不变的常量，包括：
#   - 固定模型参数（μ_prior = 3.5）
#   - 模型族默认配置（DEFAULT_MODEL_SPEC）
#   - 数值稳定性保护常量
#   - 参数拟合边界（bounds）
#   - 优化器选项与并行执行默认值
#
# 所有常量均不可在运行时修改；本模块不导入其他 model 子模块以避免循环依赖。

from __future__ import annotations

import numpy as np

from uncertainty.model.primitives import (
    SIGMA0_MAX,
    SIGMA0_MIN,
    sigma_min_max_from_log_fraction,
)

# ── 固定模型参数 ──────────────────────────────────────────────────────
# μ_prior = 3.5 是六种图形奖励 (1,2,3,4,5,6) 的算术平均。
# 该值固定，不作为拟合参数。

EXPLORE_FIXED_MU_PRIOR = 3.5                  # 初始化阶段的先验均值
EXPLORE_FIXED_PARAMS = {"mu_prior": EXPLORE_FIXED_MU_PRIOR}  # dict 形式，方便合并
DESCRIPTIVE_SIGMA_MAX_CAP = 30.0
DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT = 3200.0
DEFAULT_SIGMA0_MIN = 0.005
EXPANDED_MAIN_SIGMA0_MIN = 0.0005
WIDE_NOISE_SIGMA0_MIN = 0.0001
DEFAULT_EXPLORE_BOUND_PRESET = "default"
VALID_EXPLORE_BOUND_PRESETS = {
    DEFAULT_EXPLORE_BOUND_PRESET,
    "expanded_main",
    "expanded_single_bias4",
    "wide_noise_single_bias4",
    "wide_noise_single_bias4_signed_vd_50_10",
    "wide_noise_single_bias4_signed_vd_100_20",
    "wide_noise_single_bias4_signed_vd_200_40",
}

# ── 当前固定主流程 ────────────────────────────────────────────────────
# descriptive exploration 现在只保留一条数据处理路径：
#   single update + center observation + predict first + raw + expected
#   + fixed sigma_prior=5。
# model_spec 只记录仍然可变的实验开关。

EXPLORE_FIXED_SIGMA_PRIOR = 5.0
DEFAULT_MODEL_SPEC = {
    "enabled_biases": ("distance", "side", "switch", "class", "tree"),
    "observation_noise_curve": "additive_power",
}

VALID_EXPLORATION_POLICIES = {"direct", "lookahead_focal"}
VALID_LOOKAHEAD_OBJECTIVES = {"expected_reward", "sigma_confidence"}
VALID_LOOKAHEAD_CONFIDENCE_METHODS = {"margin"}
DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES = 2048
DEFAULT_LOOKAHEAD_CONFIDENCE_SEED = 20260719
RETIRED_MODEL_SPEC_FIELDS = {
    "update_mode",
    "initialization_mode",
    "first_fixation_mode",
    "normalization",
    "observation_mode",
    "observation_samples",
    "observation_seed",
    "sigma_prior_mode",
    "sigma_prior_value",
    "sigma_prior",
    "use_distance",
}

BIAS_ORDER = ("distance", "side", "switch", "class", "tree")
VALID_BIASES = set(BIAS_ORDER)
#   distance → 几何距离成本 β_d
#   side     → 左侧节点偏好 β_side
#   switch   → 左右侧切换偏好 β_switch
#   class    → 四类空间位置偏好 β_class1/2/3
#   tree     → 有方向的树拓扑距离偏好 β_tree

VALID_OBSERVATION_NOISE_CURVES = {"additive_power"}

# ── 数值稳定性常量 ────────────────────────────────────────────────────
# 在数值敏感操作（softmax、log、exp、z-score）中使用的裁剪/保护阈值。

EPS = 1e-12           # 通用 epsilon，用于零保护
LOG_EPS = 1e-300       # safe_log 的输入下限，防止 log(0)
EXP_CLIP = 700.0        # exp 输入的上限，防止溢出
ZSCORE_EPS = 1e-12      # z-score 的零标准差阈值：若 std ≤ 此值则返回全 0

# ── 参数拟合边界 ──────────────────────────────────────────────────────
# bounds 格式为 (lower, upper)，遵循 scipy.optimize 规范。
# EXPLORE_BOUNDS_BASE 是探索参数的完整边界字典；实际使用的键由
# exploration_param_keys(model_spec) 动态过滤，从而适配不同 model_spec。

EXPLORE_BOUNDS_BASE = {
    "log_sigma_min_obs": (float(np.log(DEFAULT_SIGMA0_MIN)), float(np.log(SIGMA0_MAX))),
    "sigma_max_frac_obs": (0.0, 1.0),
    "gamma_obs": (1.0, 2.0),
    "beta_v": (0.0, 20.0),                # 相对 value 权重，≥ 0
    "beta_u": (-200.0, 200.0),            # 相对 uncertainty 权重，可为负
    "beta_q": (0.0, 200.0),               # one-step lookahead value 权重
    "beta_v_path": (0.0, 50.0),           # lookahead path mean 权重
    "beta_u_path": (0.0, 50.0),           # lookahead path uncertainty 惩罚权重
    "retention": (0.0, 1.0),              # 未注视节点保留的证据比例
    "beta_d": (0.0, 3.0),                 # 相对距离成本，≥ 0
    "beta_side": (-3.0, 3.0),             # 左侧偏好
    "beta_switch": (-3.0, 3.0),           # 左右侧切换偏好
    "beta_class1": (-6.0, 6.0),           # 空间位置 class 1 偏好
    "beta_class2": (-6.0, 6.0),           # 空间位置 class 2 偏好
    "beta_class3": (-6.0, 6.0),           # 空间位置 class 3 偏好
    "beta_tree": (-3.0, 3.0),             # signed tree-distance 偏好
}


def exploration_optimizer_bounds(
    model_spec: dict | None = None,
    preset: str = DEFAULT_EXPLORE_BOUND_PRESET,
) -> dict[str, tuple[float, float]]:
    """Return effective optimizer bounds for one exploration configuration."""
    preset_name = str(preset).strip().lower()
    if preset_name not in VALID_EXPLORE_BOUND_PRESETS:
        raise ValueError(
            f"exploration bound preset must be one of "
            f"{sorted(VALID_EXPLORE_BOUND_PRESETS)}, got {preset!r}."
        )
    bounds = {key: tuple(value) for key, value in EXPLORE_BOUNDS_BASE.items()}
    if preset_name == "expanded_main":
        log_sigma_lower = float(np.log(EXPANDED_MAIN_SIGMA0_MIN))
        bounds["log_sigma_min_obs"] = (log_sigma_lower, float(np.log(SIGMA0_MAX)))
        bounds["gamma_obs"] = (0.01, 5.0)
        bounds["beta_switch"] = (-10.0, 10.0)
    elif preset_name in {
        "expanded_single_bias4",
        "wide_noise_single_bias4",
        "wide_noise_single_bias4_signed_vd_50_10",
        "wide_noise_single_bias4_signed_vd_100_20",
        "wide_noise_single_bias4_signed_vd_200_40",
    }:
        bounds["beta_switch"] = (-10.0, 10.0)
        for key in ("beta_class1", "beta_class2", "beta_class3"):
            bounds[key] = (-10.0, 10.0)
        if preset_name != "expanded_single_bias4":
            log_sigma_lower = float(np.log(WIDE_NOISE_SIGMA0_MIN))
            bounds["log_sigma_min_obs"] = (log_sigma_lower, float(np.log(SIGMA0_MAX)))
        signed_limits = {
            "wide_noise_single_bias4_signed_vd_50_10": (50.0, 10.0),
            "wide_noise_single_bias4_signed_vd_100_20": (100.0, 20.0),
            "wide_noise_single_bias4_signed_vd_200_40": (200.0, 40.0),
        }
        if preset_name in signed_limits:
            beta_v_limit, beta_d_limit = signed_limits[preset_name]
            bounds["beta_v"] = (-beta_v_limit, beta_v_limit)
            bounds["beta_d"] = (-beta_d_limit, beta_d_limit)
    keys = exploration_param_keys(model_spec)
    spec = normalize_model_spec(model_spec)
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        bounds["beta_q"] = (0.0, 50.0)
        bounds["beta_v_path"] = (0.0, 50.0)
        bounds["beta_u_path"] = (0.0, 50.0)
    return {key: bounds[key] for key in keys}

# 停止参数边界
STOP_BOUNDS = {
    "theta_stop": (-8.0, 15.0),   # 停止阈值：D_t 超过此值时停止概率 > 0.5
    "beta_s": (0.01, 30.0),       # sigmoid 陡峭度，> 0
}

# 选择参数边界
CHOICE_BOUNDS = {
    "beta_choice_v": (0.0, 20.0),      # 路径 value 权重，≥ 0
    "beta_choice_u": (-200.0, 200.0),  # 路径 uncertainty 权重，可为负
}

# ── 优化器选项 ────────────────────────────────────────────────────────
# 当前支持的优化策略。lbfgsb 和 de 基于 scipy.optimize；cmaes 需要可选依赖 cma。



# ═══════════════════════════════════════════════════════════════════════
# 模型族配置管理
# ═══════════════════════════════════════════════════════════════════════

def normalize_model_spec(model_spec: dict | None) -> dict:
    """Return the compact descriptive exploration model specification."""
    if model_spec is not None:
        retired = sorted(set(model_spec).intersection(RETIRED_MODEL_SPEC_FIELDS))
        if retired:
            raise ValueError(
                "These model_spec fields have been removed from descriptive "
                f"exploration: {retired}."
            )

    spec = dict(DEFAULT_MODEL_SPEC)
    if model_spec is not None:
        spec.update(model_spec)

    observation_noise_curve = str(
        spec.get("observation_noise_curve", "additive_power")
    ).lower()
    if observation_noise_curve not in VALID_OBSERVATION_NOISE_CURVES:
        raise ValueError(
            "observation_noise_curve must be one of "
            f"{sorted(VALID_OBSERVATION_NOISE_CURVES)}, got {observation_noise_curve!r}."
        )

    enabled_biases_raw = spec.get("enabled_biases", ())
    if isinstance(enabled_biases_raw, str):
        bias_text = enabled_biases_raw.strip().lower()
        enabled_biases = (
            ()
            if bias_text in {"", "none"}
            else tuple(
                token.strip().lower()
                for token in enabled_biases_raw.split(",")
                if token.strip()
            )
        )
    else:
        enabled_biases = tuple(str(token).lower() for token in enabled_biases_raw)
    invalid_biases = sorted(set(enabled_biases).difference(VALID_BIASES))
    if invalid_biases:
        raise ValueError(f"enabled_biases contains invalid entries: {invalid_biases}.")

    forgetting = bool(spec.get("forgetting", False))
    fixed_beta_u_raw = spec.get("fixed_beta_u", None)
    fixed_gamma_obs_raw = spec.get("fixed_gamma_obs", None)
    sigma_max_cap_raw = spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)
    exploration_policy = str(spec.get("exploration_policy", "direct")).lower()
    lookahead_objective_raw = spec.get("lookahead_objective", None)
    lookahead_confidence_method_raw = spec.get("lookahead_confidence_method", None)
    lookahead_objective = (
        "sigma_confidence"
        if lookahead_objective_raw is None
        else str(lookahead_objective_raw).lower()
    )
    lookahead_confidence_method = (
        "margin"
        if lookahead_confidence_method_raw is None
        else str(lookahead_confidence_method_raw).lower()
    )

    if exploration_policy not in VALID_EXPLORATION_POLICIES:
        raise ValueError(
            "exploration_policy must be one of "
            f"{sorted(VALID_EXPLORATION_POLICIES)}, got {exploration_policy!r}."
        )
    if exploration_policy == "lookahead_focal":
        if lookahead_objective not in VALID_LOOKAHEAD_OBJECTIVES:
            raise ValueError(
                "lookahead_objective must be one of "
                f"{sorted(VALID_LOOKAHEAD_OBJECTIVES)}, got {lookahead_objective!r}."
            )
        if (
            lookahead_objective == "sigma_confidence"
            and lookahead_confidence_method not in VALID_LOOKAHEAD_CONFIDENCE_METHODS
        ):
            raise ValueError(
                "lookahead_objective='sigma_confidence' only supports "
                "lookahead_confidence_method='margin'."
            )
    elif lookahead_objective_raw is not None or lookahead_confidence_method_raw is not None:
        raise ValueError("lookahead options require exploration_policy='lookahead_focal'.")

    fixed_beta_u: float | None
    if fixed_beta_u_raw is None:
        fixed_beta_u = None
    else:
        fixed_beta_u = float(fixed_beta_u_raw)
        beta_u_lower, beta_u_upper = EXPLORE_BOUNDS_BASE["beta_u"]
        if (
            not np.isfinite(fixed_beta_u)
            or fixed_beta_u < beta_u_lower
            or fixed_beta_u > beta_u_upper
        ):
            raise ValueError(
                "fixed_beta_u must be finite and within the beta_u bounds "
                f"[{beta_u_lower}, {beta_u_upper}], got {fixed_beta_u_raw}."
            )
    if exploration_policy == "lookahead_focal" and fixed_beta_u is not None:
        raise ValueError(
            "exploration_policy='lookahead_focal' does not use beta_u and cannot "
            "be combined with fixed_beta_u."
        )

    fixed_gamma_obs: float | None
    if fixed_gamma_obs_raw is None:
        fixed_gamma_obs = None
    else:
        fixed_gamma_obs = float(fixed_gamma_obs_raw)
        if (
            not np.isfinite(fixed_gamma_obs)
            or fixed_gamma_obs < 0.01
            or fixed_gamma_obs > 5.0
        ):
            raise ValueError(
                "fixed_gamma_obs must be finite and within [0.01, 5.0], "
                f"got {fixed_gamma_obs_raw}."
            )

    sigma_max_cap = float(sigma_max_cap_raw)
    if (
        not np.isfinite(sigma_max_cap)
        or sigma_max_cap <= SIGMA0_MAX
        or sigma_max_cap > DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT
    ):
        raise ValueError(
            "sigma_max_cap must be finite and within "
            f"(10, {DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT:g}], got {sigma_max_cap_raw}."
        )

    output = {
        "enabled_biases": tuple(sorted(set(enabled_biases), key=BIAS_ORDER.index)),
        "observation_noise_curve": observation_noise_curve,
    }
    if exploration_policy == "lookahead_focal":
        output["exploration_policy"] = exploration_policy
        output["lookahead_objective"] = lookahead_objective
        if lookahead_objective == "sigma_confidence":
            output["lookahead_confidence_method"] = "margin"
    if forgetting:
        output["forgetting"] = True
    if fixed_beta_u is not None:
        output["fixed_beta_u"] = fixed_beta_u
    if fixed_gamma_obs is not None:
        output["fixed_gamma_obs"] = fixed_gamma_obs
    if sigma_max_cap != DESCRIPTIVE_SIGMA_MAX_CAP:
        output["sigma_max_cap"] = sigma_max_cap
    return output


def bias_flags_from_spec(model_spec: dict | None) -> tuple[bool, bool, bool, bool, bool]:
    """从 model_spec 提取五类 policy feature 是否启用的布尔标志。

    返回:
        (distance_enabled, side_enabled, switch_enabled, class_enabled, tree_enabled)
    """
    spec = normalize_model_spec(model_spec)
    enabled = set(spec["enabled_biases"])
    return (
        "distance" in enabled,
        "side" in enabled,
        "switch" in enabled,
        "class" in enabled,
        "tree" in enabled,
    )


def model_spec_suffix(model_spec: dict | None) -> str:
    """生成用于结果目录命名的稳定 suffix 字符串。"""
    spec = normalize_model_spec(model_spec)
    bias_text = "none" if not spec["enabled_biases"] else "-".join(spec["enabled_biases"])
    suffix = (
        f"bias-{bias_text}_"
        f"noise-{spec['observation_noise_curve'].replace('_', '-')}"
    )
    if spec.get("fixed_beta_u") is not None:
        suffix += f"_betau-{float(spec['fixed_beta_u'])}"
    if spec.get("fixed_gamma_obs") is not None:
        suffix += f"_gamma-{float(spec['fixed_gamma_obs'])}"
    if float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)) != DESCRIPTIVE_SIGMA_MAX_CAP:
        suffix += f"_sigcap-{float(spec['sigma_max_cap'])}"
    if spec.get("forgetting", False):
        suffix += "_forget"
    if spec.get("exploration_policy", "direct") != "direct":
        suffix += f"_policy-{spec['exploration_policy'].replace('_', '-')}"
        if spec.get("lookahead_objective") == "sigma_confidence":
            suffix += "_q-sigma-confidence-path-score"
        else:
            suffix += "_q-expected-reward"
    return suffix


def exploration_param_keys(model_spec: dict | None = None) -> list[str]:
    """返回 exploration 阶段在当前 model_spec 下需要优化的参数键列表。

    参数键取决于 model_spec 的设置:
        - sigma_prior 固定为 5，不进入优化向量
        - gamma_obs 固定时不进入优化向量
        - enabled_biases 控制 beta_d/side/switch/class1-3/tree 的出现

    参数:
        model_spec: 部分或完整的模型族配置

    返回:
        list[str] — 有序的参数键列表
    """
    spec = normalize_model_spec(model_spec)
    keys: list[str] = []

    keys.extend(["log_sigma_min_obs", "sigma_max_frac_obs"])
    if spec.get("fixed_gamma_obs") is None:
        keys.append("gamma_obs")
    # ── 连续特征权重 ──
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        if spec.get("lookahead_objective") == "sigma_confidence":
            keys.extend(["beta_v_path", "beta_u_path"])
        keys.append("beta_q")
    else:
        keys.append("beta_v")
        if spec.get("fixed_beta_u") is None:
            keys.append("beta_u")
    enabled = set(spec["enabled_biases"])
    if "distance" in enabled:
        keys.append("beta_d")
    if spec.get("forgetting", False):
        keys.append("retention")

    # ── 偏置参数（根据 enabled_biases）──
    if "side" in enabled:
        keys.append("beta_side")
    if "switch" in enabled:
        keys.append("beta_switch")
    if "class" in enabled:
        keys.extend(["beta_class1", "beta_class2", "beta_class3"])
    if "tree" in enabled:
        keys.append("beta_tree")
    return keys


def _derived_obs_params_for_stage(
    params: dict,
    log_sigma_min_key: str,
    sigma_max_frac_key: str,
    suffix: str,
    sigma_max_cap: float,
) -> dict[str, float]:
    sigma_min_obs, sigma_max_obs = sigma_min_max_from_log_fraction(
        float(params[log_sigma_min_key]),
        float(params[sigma_max_frac_key]),
        sigma_max_cap,
    )
    return {
        f"sigma_min_obs{suffix}": float(sigma_min_obs),
        f"sigma_max_obs{suffix}": float(sigma_max_obs),
    }


def add_observation_noise_derived_params(
    explore_params: dict,
    model_spec: dict | None = None,
) -> dict[str, float]:
    """Return optimized parameters plus interpretable noise endpoints."""
    spec = normalize_model_spec(model_spec)
    params = dict(explore_params)
    sigma_max_cap = float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP))
    params.update(
        _derived_obs_params_for_stage(
            params, "log_sigma_min_obs", "sigma_max_frac_obs", "", sigma_max_cap
        )
    )
    return params


def get_update_params(
    explore_params: dict,
    stage: str,
    model_spec: dict | None = None,
) -> tuple[float, float, float]:
    """返回指定阶段的观测参数。

    当前模型把 belief 更新分成两个阶段：

    - ``stage="init"``：探索开始前，中心白点 O 触发的一次初始化更新；
    - ``stage="explore"``：自由探索过程中，每次真实 fixation 触发的更新。

    当前只保留 ``single``：初始化和探索阶段共用
    ``log_sigma_min_obs`` 和 ``sigma_max_frac_obs``。

    返回值为 ``(log_sigma_min, sigma_max_frac, gamma)``。
    """
    spec = normalize_model_spec(model_spec)
    if stage not in {"init", "explore"}:
        raise ValueError(f"Unknown update stage {stage!r}.")
    gamma = float(explore_params["gamma_obs"])

    values = (
        float(explore_params["log_sigma_min_obs"]),
        float(explore_params["sigma_max_frac_obs"]),
        gamma,
    )

    log_sigma_min, sigma_max_frac, gamma = values
    log_min_lower = float(np.log(SIGMA0_MIN))
    log_min_upper = float(np.log(SIGMA0_MAX))
    if not np.isfinite(log_sigma_min) or not log_min_lower <= log_sigma_min <= log_min_upper:
        raise ValueError(
            "log_sigma_min_obs must be finite and within "
            f"[{log_min_lower}, {log_min_upper}], got {log_sigma_min}."
        )
    if not np.isfinite(sigma_max_frac) or not 0.0 <= sigma_max_frac <= 1.0:
        raise ValueError(
            f"sigma_max_frac_obs must be in [0, 1], got {sigma_max_frac}."
        )
    if not np.isfinite(gamma) or not 0.01 <= gamma <= 5.0:
        raise ValueError(f"gamma_obs must be in [0.01, 5], got {gamma}.")
    return log_sigma_min, sigma_max_frac, gamma


__all__ = [
    "CHOICE_BOUNDS",
    "DEFAULT_EXPLORE_BOUND_PRESET",
    "DEFAULT_MODEL_SPEC",
    "EXPLORE_FIXED_SIGMA_PRIOR",
    "DEFAULT_SIGMA0_MIN",
    "DESCRIPTIVE_SIGMA_MAX_CAP",
    "EPS",
    "EXPLORE_BOUNDS_BASE",
    "EXPLORE_FIXED_MU_PRIOR",
    "EXPLORE_FIXED_PARAMS",
    "EXPANDED_MAIN_SIGMA0_MIN",
    "WIDE_NOISE_SIGMA0_MIN",
    "LOG_EPS",
    "STOP_BOUNDS",
    "BIAS_ORDER",
    "VALID_BIASES",
    "VALID_EXPLORE_BOUND_PRESETS",
    "VALID_EXPLORATION_POLICIES",
    "VALID_OBSERVATION_NOISE_CURVES",
    "ZSCORE_EPS",
    "add_observation_noise_derived_params",
    "bias_flags_from_spec",
    "exploration_optimizer_bounds",
    "exploration_param_keys",
    "get_update_params",
    "model_spec_suffix",
    "normalize_model_spec",
]
