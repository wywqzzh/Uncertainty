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

# ── 模型族默认配置 ────────────────────────────────────────────────────
# model_spec dict 控制以下四个维度的模型变体：
#   update_mode     → 初始化/探索参数分离程度
#   normalization   → 连续特征的归一化方式
#   enabled_biases  → 探索打分中激活的离散偏置项
#   sigma_prior_mode → σ_prior 是否作为自由参数（learn vs fixed）

DEFAULT_MODEL_SPEC = {
    "update_mode": "separate",          # 默认：初始化和探索参数完全独立
    "initialization_mode": "center_observation",
    "first_fixation_mode": "predict",
    "normalization": "stepwise_zscore", # 默认：每步在 14 节点内独立 z-score
    "enabled_biases": ("side", "switch", "class"),  # 默认：全部偏置激活
    "sigma_prior_mode": "learn",        # 默认：σ_prior 作为待拟合参数
    "sigma_prior_value": 10.0,          # fixed 模式下的 σ_prior 取值
    "observation_noise_curve": "additive_power",
}

# 各维度的合法取值集合
VALID_UPDATE_MODES = {"single", "init_sigma", "separate"}
#   single      → 初始化和探索共用一套噪声端点
#   init_sigma  → sigma_min 分开、sigma_max fraction 共享
#   separate    → 初始化和探索使用独立噪声端点

VALID_NORMALIZATION_MODES = {"raw", "stepwise_zscore"}
VALID_INITIALIZATION_MODES = {"center_observation", "prior_only"}
VALID_FIRST_FIXATION_MODES = {"predict", "condition"}
VALID_EXPLORATION_POLICIES = {"direct", "lookahead_focal"}
VALID_LOOKAHEAD_OBJECTIVES = {"expected_reward", "path_confidence"}
VALID_LOOKAHEAD_CONFIDENCE_METHODS = {
    "sobol",
    "mvn_cdf",
    "pairwise_closed",
    "qmc_diff",
}
DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES = 64
DEFAULT_LOOKAHEAD_CONFIDENCE_SEED = 20260719
DEFAULT_LOOKAHEAD_QUADRATURE_ORDER = 5
#   raw              → 不归一化，直接用原始特征值
#   stepwise_zscore  → 每决策步在候选集合内独立 z-score

VALID_BIASES = {"side", "switch", "class", "tree"}
#   side   → 左侧节点偏好 β_side
#   switch → 左右侧切换偏好 β_switch
#   class  → 四类空间位置偏好 β_class1/2/3
#   tree   → 有方向的树拓扑距离偏好 β_tree

VALID_SIGMA_PRIOR_MODES = {"learn", "fixed"}
#   learn → σ_prior 作为待拟合参数进入优化器
#   fixed → σ_prior 固定为 sigma_prior_value

VALID_OBSERVATION_MODES = {"expected", "sampled_mean"}
#   expected     → 使用当前 descriptive pipeline 的 obs = r 回放
#   sampled_mean → 每次更新采样 observation_samples 次 noisy observation 并取均值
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
    "sigma_prior": (0.2, 60.0),           # 先验标准差，> 0
    "log_sigma_min_obs": (float(np.log(DEFAULT_SIGMA0_MIN)), float(np.log(SIGMA0_MAX))),
    "sigma_max_frac_obs": (0.0, 1.0),
    "log_sigma_min_obs_init": (float(np.log(DEFAULT_SIGMA0_MIN)), float(np.log(SIGMA0_MAX))),
    "log_sigma_min_obs_explore": (float(np.log(DEFAULT_SIGMA0_MIN)), float(np.log(SIGMA0_MAX))),
    "sigma_max_frac_obs_init": (0.0, 1.0),
    "sigma_max_frac_obs_explore": (0.0, 1.0),
    "gamma_obs": (1.0, 2.0),
    "beta_v": (0.0, 20.0),                # 相对 value 权重，≥ 0
    "beta_u": (-200.0, 200.0),            # 相对 uncertainty 权重，可为负
    "beta_q": (0.0, 200.0),               # one-step lookahead value 权重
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
        for key in (
            "log_sigma_min_obs",
            "log_sigma_min_obs_init",
            "log_sigma_min_obs_explore",
        ):
            bounds[key] = (log_sigma_lower, float(np.log(SIGMA0_MAX)))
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
            for key in (
                "log_sigma_min_obs",
                "log_sigma_min_obs_init",
                "log_sigma_min_obs_explore",
            ):
                bounds[key] = (log_sigma_lower, float(np.log(SIGMA0_MAX)))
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
    if spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        bounds["beta_q"] = (0.0, 50.0)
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
    """规范化模型族配置 dict，填充默认值并校验所有维度的合法性。

    处理流程:
        1. 从 DEFAULT_MODEL_SPEC 复制默认值
        2. 用传入的 model_spec 更新（覆盖默认值）
        3. 校验 update_mode、normalization、sigma_prior_mode、observation_mode、enabled_biases 的合法性
        4. 统一 enabled_biases 的格式（按 side/switch/class/tree 排序去重）
        5. 统一 sigma_prior 键名为 sigma_prior_value

    参数:
        model_spec: 部分或完整的模型族配置 dict；传入 None 则使用全部默认值

    返回:
        规范化后的完整 model_spec dict
    """
    spec = dict(DEFAULT_MODEL_SPEC)               # 先复制默认值
    if model_spec is not None:
        spec.update(model_spec)                   # 用传入值覆盖

    update_mode = str(spec["update_mode"]).lower()
    initialization_mode = str(spec["initialization_mode"]).lower()
    first_fixation_mode = str(spec["first_fixation_mode"]).lower()
    normalization = str(spec["normalization"]).lower()
    observation_mode = str(spec.get("observation_mode", "expected")).lower()
    observation_noise_curve = str(
        spec.get("observation_noise_curve", "additive_power")
    ).lower()
    forgetting = bool(spec.get("forgetting", False))
    fixed_beta_u_raw = spec.get("fixed_beta_u", None)
    fixed_gamma_obs_raw = spec.get("fixed_gamma_obs", None)
    sigma_max_cap_raw = spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)
    exploration_policy = str(spec.get("exploration_policy", "direct")).lower()
    lookahead_objective = str(
        spec.get("lookahead_objective", "expected_reward")
    ).lower()
    lookahead_confidence_method = str(
        spec.get("lookahead_confidence_method", "sobol")
    ).lower()
    use_distance_raw = spec.get("use_distance", True)
    if not isinstance(use_distance_raw, (bool, np.bool_)):
        raise ValueError(f"use_distance must be boolean, got {use_distance_raw!r}.")
    use_distance = bool(use_distance_raw)

    # 处理 enabled_biases（可能是字符串 "side,switch,class" 或 tuple/list）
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

    # 校验各维度合法性
    if update_mode not in VALID_UPDATE_MODES:
        raise ValueError(
            f"update_mode must be one of {sorted(VALID_UPDATE_MODES)}, got {update_mode!r}."
        )
    if initialization_mode not in VALID_INITIALIZATION_MODES:
        raise ValueError(
            "initialization_mode must be one of "
            f"{sorted(VALID_INITIALIZATION_MODES)}, got {initialization_mode!r}."
        )
    if first_fixation_mode not in VALID_FIRST_FIXATION_MODES:
        raise ValueError(
            "first_fixation_mode must be one of "
            f"{sorted(VALID_FIRST_FIXATION_MODES)}, got {first_fixation_mode!r}."
        )
    if exploration_policy not in VALID_EXPLORATION_POLICIES:
        raise ValueError(
            "exploration_policy must be one of "
            f"{sorted(VALID_EXPLORATION_POLICIES)}, got {exploration_policy!r}."
        )
    if lookahead_objective not in VALID_LOOKAHEAD_OBJECTIVES:
        raise ValueError(
            "lookahead_objective must be one of "
            f"{sorted(VALID_LOOKAHEAD_OBJECTIVES)}, got {lookahead_objective!r}."
        )
    if lookahead_confidence_method not in VALID_LOOKAHEAD_CONFIDENCE_METHODS:
        raise ValueError(
            "lookahead_confidence_method must be one of "
            f"{sorted(VALID_LOOKAHEAD_CONFIDENCE_METHODS)}, "
            f"got {lookahead_confidence_method!r}."
        )
    if exploration_policy != "lookahead_focal" and lookahead_objective != "expected_reward":
        raise ValueError(
            "lookahead_objective='path_confidence' requires "
            "exploration_policy='lookahead_focal'."
        )
    if initialization_mode == "prior_only" and update_mode != "single":
        raise ValueError(
            "initialization_mode='prior_only' requires update_mode='single' because "
            "there is no initialization observation to identify stage-specific parameters."
        )
    if normalization not in VALID_NORMALIZATION_MODES:
        raise ValueError(
            "normalization must be one of "
            f"{sorted(VALID_NORMALIZATION_MODES)}, got {normalization!r}."
        )
    if observation_mode not in VALID_OBSERVATION_MODES:
        raise ValueError(
            "observation_mode must be one of "
            f"{sorted(VALID_OBSERVATION_MODES)}, got {observation_mode!r}."
        )
    if observation_noise_curve not in VALID_OBSERVATION_NOISE_CURVES:
        raise ValueError(
            "observation_noise_curve must be one of "
            f"{sorted(VALID_OBSERVATION_NOISE_CURVES)}, got {observation_noise_curve!r}."
        )

    sigma_prior_mode = str(spec.get("sigma_prior_mode", "learn")).lower()
    if sigma_prior_mode not in VALID_SIGMA_PRIOR_MODES:
        raise ValueError(
            "sigma_prior_mode must be one of "
            f"{sorted(VALID_SIGMA_PRIOR_MODES)}, got {sigma_prior_mode!r}."
        )

    # 处理 sigma_prior_value：兼容旧键名 "sigma_prior"
    if "sigma_prior_value" in spec:
        sigma_prior_value = float(spec["sigma_prior_value"])
    elif "sigma_prior" in spec:
        sigma_prior_value = float(spec["sigma_prior"])
    else:
        sigma_prior_value = float(DEFAULT_MODEL_SPEC["sigma_prior_value"])
    spec.pop("sigma_prior", None)    # 移除旧键，统一用 sigma_prior_value

    if not np.isfinite(sigma_prior_value) or sigma_prior_value <= 0.0:
        raise ValueError(
            f"sigma_prior_value must be a positive finite number, got {sigma_prior_value}."
        )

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
            f"(10, {DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT:g}], "
            f"got {sigma_max_cap_raw}."
        )

    observation_samples = int(spec.get("observation_samples", 1))
    if observation_samples < 1:
        raise ValueError(
            f"observation_samples must be >= 1, got {observation_samples}."
        )
    observation_seed = int(spec.get("observation_seed", 0))
    if observation_seed < 0:
        raise ValueError(f"observation_seed must be non-negative, got {observation_seed}.")

    confidence_samples = int(
        spec.get(
            "lookahead_confidence_samples",
            DEFAULT_LOOKAHEAD_CONFIDENCE_SAMPLES,
        )
    )
    confidence_seed = int(
        spec.get("lookahead_confidence_seed", DEFAULT_LOOKAHEAD_CONFIDENCE_SEED)
    )
    quadrature_order = int(
        spec.get(
            "lookahead_quadrature_order",
            DEFAULT_LOOKAHEAD_QUADRATURE_ORDER,
        )
    )
    if confidence_samples < 16 or confidence_samples > 4096:
        raise ValueError(
            "lookahead_confidence_samples must be within [16, 4096], "
            f"got {confidence_samples}."
        )
    if confidence_samples & (confidence_samples - 1):
        raise ValueError("lookahead_confidence_samples must be a power of two.")
    if confidence_seed < 0:
        raise ValueError(
            f"lookahead_confidence_seed must be non-negative, got {confidence_seed}."
        )
    if quadrature_order < 3 or quadrature_order > 15 or quadrature_order % 2 == 0:
        raise ValueError(
            "lookahead_quadrature_order must be an odd integer within [3, 15], "
            f"got {quadrature_order}."
        )

    # 校验偏置
    invalid_biases = sorted(set(enabled_biases).difference(VALID_BIASES))
    if invalid_biases:
        raise ValueError(f"enabled_biases contains invalid entries: {invalid_biases}.")

    # 规范化输出
    spec["update_mode"] = update_mode
    spec["initialization_mode"] = initialization_mode
    spec["first_fixation_mode"] = first_fixation_mode
    spec["normalization"] = normalization
    spec["sigma_prior_mode"] = sigma_prior_mode
    spec["sigma_prior_value"] = float(sigma_prior_value)
    spec["observation_noise_curve"] = observation_noise_curve
    if exploration_policy == "lookahead_focal":
        spec["exploration_policy"] = exploration_policy
        if lookahead_objective == "path_confidence":
            spec["lookahead_objective"] = lookahead_objective
            spec["lookahead_confidence_method"] = lookahead_confidence_method
            spec["lookahead_confidence_samples"] = confidence_samples
            spec["lookahead_confidence_seed"] = confidence_seed
            spec["lookahead_quadrature_order"] = quadrature_order
        else:
            spec.pop("lookahead_objective", None)
            spec.pop("lookahead_confidence_method", None)
            spec.pop("lookahead_confidence_samples", None)
            spec.pop("lookahead_confidence_seed", None)
            spec.pop("lookahead_quadrature_order", None)
    else:
        spec.pop("exploration_policy", None)
        spec.pop("lookahead_objective", None)
        spec.pop("lookahead_confidence_method", None)
        spec.pop("lookahead_confidence_samples", None)
        spec.pop("lookahead_confidence_seed", None)
        spec.pop("lookahead_quadrature_order", None)
    # Omit inactive optional fields so the legacy default model_spec and saved
    # metadata remain unchanged.
    if forgetting:
        spec["forgetting"] = True
    else:
        spec.pop("forgetting", None)
    if fixed_beta_u is not None:
        spec["fixed_beta_u"] = fixed_beta_u
    else:
        spec.pop("fixed_beta_u", None)
    if fixed_gamma_obs is not None:
        spec["fixed_gamma_obs"] = fixed_gamma_obs
    else:
        spec.pop("fixed_gamma_obs", None)
    if sigma_max_cap != DESCRIPTIVE_SIGMA_MAX_CAP:
        spec["sigma_max_cap"] = sigma_max_cap
    else:
        spec.pop("sigma_max_cap", None)
    if use_distance:
        spec.pop("use_distance", None)
    else:
        spec["use_distance"] = False
    # 为了保持既有 descriptive pipeline 的 joblib metadata 逐字节可比，
    # 默认 expected 模式不写入新增 observation 字段；只有显式使用
    # sampled_mean 时才把这些控制项纳入 model_spec 和输出后缀。
    if observation_mode != "expected":
        spec["observation_mode"] = observation_mode
        spec["observation_samples"] = int(observation_samples)
        spec["observation_seed"] = int(observation_seed)
    else:
        spec.pop("observation_mode", None)
        spec.pop("observation_samples", None)
        spec.pop("observation_seed", None)
    # enabled_biases 按固定顺序排序：(side, switch, class, tree)
    spec["enabled_biases"] = tuple(
        sorted(set(enabled_biases), key=("side", "switch", "class", "tree").index)
    )
    return spec


def bias_flags_from_spec(model_spec: dict | None) -> tuple[bool, bool, bool, bool]:
    """从 model_spec 提取四类偏置是否启用的布尔标志。

    返回:
        (use_side, use_switch, use_class, use_tree) — 四个 bool
    """
    spec = normalize_model_spec(model_spec)
    enabled = set(spec["enabled_biases"])
    return (
        "side" in enabled,
        "switch" in enabled,
        "class" in enabled,
        "tree" in enabled,
    )


def model_spec_suffix(model_spec: dict | None) -> str:
    """生成用于结果目录命名的稳定 suffix 字符串。

    格式:
        spf-{value}-upd-{update_mode}_norm-{normalization}_bias-{biases}

    示例:
        "spf-10.0-upd-separate_norm-stepwise_zscore_bias-side-switch-class"
        "upd-single_norm-raw_bias-side"    (sigma_prior_mode=learn 时无 spf- 前缀)

    参数:
        model_spec: 部分或完整的模型族配置

    返回:
        稳定的目录命名后缀字符串
    """
    spec = normalize_model_spec(model_spec)
    bias_text = "none" if not spec["enabled_biases"] else "-".join(spec["enabled_biases"])
    prefix = ""
    if spec["sigma_prior_mode"] == "fixed":
        prefix = f"spf-{float(spec['sigma_prior_value'])}-"
    suffix = (
        f"{prefix}"
        f"upd-{spec['update_mode']}_"
        f"norm-{spec['normalization']}_"
        f"bias-{bias_text}_"
        f"noise-{spec['observation_noise_curve'].replace('_', '-')}"
    )
    if spec["initialization_mode"] != "center_observation":
        suffix += f"_init-{spec['initialization_mode'].replace('_', '-')}"
    if spec["first_fixation_mode"] != "predict":
        suffix += f"_first-{spec['first_fixation_mode']}"
    if spec.get("observation_mode", "expected") != "expected":
        suffix += (
            f"_obs-{spec['observation_mode']}"
            f"-n{int(spec['observation_samples'])}"
            f"-seed{int(spec['observation_seed'])}"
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
        if spec.get("lookahead_objective", "expected_reward") == "path_confidence":
            confidence_method = spec.get("lookahead_confidence_method", "sobol")
            if confidence_method == "mvn_cdf":
                suffix += (
                    "_q-confidence-mvn"
                    f"-gh{int(spec['lookahead_quadrature_order'])}"
                )
            elif confidence_method == "pairwise_closed":
                suffix += (
                    "_q-confidence-pairwise"
                    f"-gh{int(spec['lookahead_quadrature_order'])}"
                )
            elif confidence_method == "qmc_diff":
                suffix += (
                    f"_q-confidence-qmcdiff-k{int(spec['lookahead_confidence_samples'])}"
                    f"-gh{int(spec['lookahead_quadrature_order'])}"
                    f"-seed{int(spec['lookahead_confidence_seed'])}"
                )
            else:
                suffix += (
                    "_q-confidence"
                    f"-k{int(spec['lookahead_confidence_samples'])}"
                    f"-gh{int(spec['lookahead_quadrature_order'])}"
                    f"-seed{int(spec['lookahead_confidence_seed'])}"
                )
    if not spec.get("use_distance", True):
        suffix += "_nodist"
    return suffix


def exploration_param_keys(model_spec: dict | None = None) -> list[str]:
    """返回 exploration 阶段在当前 model_spec 下需要优化的参数键列表。

    参数键取决于 model_spec 的设置:
        - sigma_prior_mode="learn"  → 包含 "sigma_prior"；"fixed" → 不含
        - update_mode="single"      → 一套共享端点参数
        - update_mode="init_sigma"  → 阶段特异 sigma_min，共享 sigma_max fraction
        - update_mode="separate"    → 初始化和探索各自拥有端点参数
        - gamma_obs 在所有 update_mode 下由 init/explore 共享；固定时不进入优化向量
        - enabled_biases 控制 beta_side/switch/class1-3/tree 的出现
        - use_distance=False 时 beta_d 不进入优化向量

    参数:
        model_spec: 部分或完整的模型族配置

    返回:
        list[str] — 有序的参数键列表
    """
    spec = normalize_model_spec(model_spec)
    keys: list[str] = []

    # ── sigma_prior ──
    if spec["sigma_prior_mode"] == "learn":
        keys.append("sigma_prior")

    # ── 观测噪声参数（取决于 update_mode）──
    if spec["update_mode"] == "single":
        keys.extend(["log_sigma_min_obs", "sigma_max_frac_obs"])
    elif spec["update_mode"] == "init_sigma":
        keys.extend(
            ["log_sigma_min_obs_init", "log_sigma_min_obs_explore", "sigma_max_frac_obs"]
        )
    else:  # separate
        keys.extend(
            [
                "log_sigma_min_obs_init",
                "sigma_max_frac_obs_init",
                "log_sigma_min_obs_explore",
                "sigma_max_frac_obs_explore",
            ]
        )
    if spec.get("fixed_gamma_obs") is None:
        keys.append("gamma_obs")
    # ── 连续特征权重 ──
    if spec.get("exploration_policy", "direct") == "lookahead_focal":
        keys.append("beta_q")
    else:
        keys.append("beta_v")
        if spec.get("fixed_beta_u") is None:
            keys.append("beta_u")
    if spec.get("use_distance", True):
        keys.append("beta_d")
    if spec.get("forgetting", False):
        keys.append("retention")

    # ── 偏置参数（根据 enabled_biases）──
    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        keys.append("beta_side")
    if "switch" in enabled:
        keys.append("beta_switch")
    if "class" in enabled:
        keys.extend(["beta_class1", "beta_class2", "beta_class3"])
    if "tree" in enabled:
        keys.append("beta_tree")
    return keys


def expand_sigma_prior_model_specs(
    model_spec: dict | None = None,
    sigma_prior_mode: str | None = None,
    sigma_prior_value: float | None = None,
) -> list[dict]:
    """将基础 model_spec 展开为一个或两个 sigma_prior 特化的 spec。

    用于网格搜索时自动生成 learn 和 fixed 两种 sigma_prior 变体。

    参数:
        model_spec:       基础模型族配置
        sigma_prior_mode: "learn" / "fixed" / "both"（覆盖 base_spec 中的设置）
        sigma_prior_value: fixed 模式下的 σ_prior 取值

    返回:
        list[dict] — 一个（learn 或 fixed）或两个（learn + fixed）规范化的 spec

    示例:
        expand_sigma_prior_model_specs(mode="both", value=10.0)
        → [{'sigma_prior_mode': 'learn', ...}, {'sigma_prior_mode': 'fixed', 'sigma_prior_value': 10.0, ...}]
    """
    base_spec = normalize_model_spec(model_spec)
    mode = base_spec["sigma_prior_mode"] if sigma_prior_mode is None else str(sigma_prior_mode).lower()
    if mode == "both":
        modes = ("learn", "fixed")
    elif mode in VALID_SIGMA_PRIOR_MODES:
        modes = (mode,)
    else:
        raise ValueError(
            "sigma_prior_mode must be one of "
            f"{sorted(VALID_SIGMA_PRIOR_MODES | {'both'})}, got {mode!r}."
        )

    if sigma_prior_value is None:
        value = float(base_spec["sigma_prior_value"])
    else:
        value = float(sigma_prior_value)

    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"sigma_prior_value must be a positive finite number, got {value}.")

    return [
        normalize_model_spec(
            {
                **base_spec,
                "sigma_prior_mode": item_mode,
                "sigma_prior_value": value,
            }
        )
        for item_mode in modes
    ]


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
    if spec["update_mode"] == "single":
        params.update(
            _derived_obs_params_for_stage(
                params, "log_sigma_min_obs", "sigma_max_frac_obs", "", sigma_max_cap
            )
        )
    elif spec["update_mode"] == "init_sigma":
        params.update(
            _derived_obs_params_for_stage(
                params,
                "log_sigma_min_obs_init",
                "sigma_max_frac_obs",
                "_init",
                sigma_max_cap,
            )
        )
        params.update(
            _derived_obs_params_for_stage(
                params,
                "log_sigma_min_obs_explore",
                "sigma_max_frac_obs",
                "_explore",
                sigma_max_cap,
            )
        )
    else:
        params.update(
            _derived_obs_params_for_stage(
                params,
                "log_sigma_min_obs_init",
                "sigma_max_frac_obs_init",
                "_init",
                sigma_max_cap,
            )
        )
        params.update(
            _derived_obs_params_for_stage(
                params,
                "log_sigma_min_obs_explore",
                "sigma_max_frac_obs_explore",
                "_explore",
                sigma_max_cap,
            )
        )
    return params


def get_update_params(
    explore_params: dict,
    stage: str,
    model_spec: dict | None = None,
) -> tuple[float, float, float]:
    """根据 ``model_spec["update_mode"]`` 返回指定阶段的观测参数。

    当前模型把 belief 更新分成两个阶段：

    - ``stage="init"``：探索开始前，中心白点 O 触发的一次初始化更新；
    - ``stage="explore"``：自由探索过程中，每次真实 fixation 触发的更新。

    ``update_mode`` 决定两个阶段是否共享 additive-power 端点参数：

    - ``single``：两阶段共用 ``log_sigma_min_obs`` 和 ``sigma_max_frac_obs``；
    - ``init_sigma``：两阶段使用不同 ``log_sigma_min_obs``，共享 ``sigma_max_frac_obs``；
    - ``separate``：两阶段各自拥有一组端点参数。

    返回值为 ``(log_sigma_min, sigma_max_frac, gamma)``。
    """
    spec = normalize_model_spec(model_spec)
    update_mode = spec["update_mode"]
    if stage not in {"init", "explore"}:
        raise ValueError(f"Unknown update stage {stage!r}.")
    gamma = float(explore_params["gamma_obs"])

    # single: 初始化和探索完全共用同一套 observation kernel。
    if update_mode == "single":
        values = (
            float(explore_params["log_sigma_min_obs"]),
            float(explore_params["sigma_max_frac_obs"]),
            gamma,
        )
    elif update_mode == "init_sigma":
        # init_sigma: sigma_min 分阶段，sigma_max fraction 共用。
        sigma_max_frac_obs = float(explore_params["sigma_max_frac_obs"])
        if stage == "init":
            values = (
                float(explore_params["log_sigma_min_obs_init"]),
                sigma_max_frac_obs,
                gamma,
            )
        else:
            values = (
                float(explore_params["log_sigma_min_obs_explore"]),
                sigma_max_frac_obs,
                gamma,
            )
    elif update_mode == "separate":
        # separate: 初始化和探索拥有独立端点，曲率仍共享。
        if stage == "init":
            values = (
                float(explore_params["log_sigma_min_obs_init"]),
                float(explore_params["sigma_max_frac_obs_init"]),
                gamma,
            )
        else:
            values = (
                float(explore_params["log_sigma_min_obs_explore"]),
                float(explore_params["sigma_max_frac_obs_explore"]),
                gamma,
            )
    else:  # normalize_model_spec 已校验，仅作穷尽保护。
        raise ValueError(f"Unknown update_mode {update_mode!r}.")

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
    "VALID_BIASES",
    "VALID_EXPLORE_BOUND_PRESETS",
    "VALID_FIRST_FIXATION_MODES",
    "VALID_EXPLORATION_POLICIES",
    "VALID_INITIALIZATION_MODES",
    "VALID_NORMALIZATION_MODES",
    "VALID_OBSERVATION_MODES",
    "VALID_OBSERVATION_NOISE_CURVES",
    "VALID_SIGMA_PRIOR_MODES",
    "VALID_UPDATE_MODES",
    "ZSCORE_EPS",
    "add_observation_noise_derived_params",
    "bias_flags_from_spec",
    "expand_sigma_prior_model_specs",
    "exploration_optimizer_bounds",
    "exploration_param_keys",
    "get_update_params",
    "model_spec_suffix",
    "normalize_model_spec",
]
