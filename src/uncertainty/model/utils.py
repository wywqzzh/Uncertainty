# -*- coding: utf-8 -*-
# utils.py — 数值稳定性工具、输入校验与模型族配置管理
#
# 本模块提供：
#   1. 数值稳定性包装器：softmax、sigmoid、safe_log、z-score
#   2. 输入校验工具：as_float64_vector、as_fixation_list、validate_fixation_node 等
#   3. 模型族配置管理：normalize_model_spec、model_spec_suffix、exploration_param_keys 等
#
# 所有函数均为纯函数——无状态、无副作用，输入参数显式传递。

from __future__ import annotations

from typing import Iterable

import numpy as np

from .constants import (
    DEFAULT_MODEL_SPEC,
    EPS,
    EXP_CLIP,
    LOG_EPS,
    VALID_BIASES,
    VALID_NORMALIZATION_MODES,
    VALID_OBSERVATION_MODES,
    VALID_SIGMA_PRIOR_MODES,
    VALID_UPDATE_MODES,
    ZSCORE_EPS,
)


# ═══════════════════════════════════════════════════════════════════════
# 输入校验工具
# ═══════════════════════════════════════════════════════════════════════

def as_float64_vector(values: Iterable[float], size: int, name: str) -> np.ndarray:
    """将一维数值输入转换为 float64 ndarray，并强制校验期望的 shape=(size,) 和有限性。

    参数:
        values: 可迭代的数值序列
        size:   期望的向量长度
        name:   变量名（用于错误消息）

    返回:
        shape=(size,)、dtype=np.float64 的向量

    异常:
        ValueError — shape 不匹配 或 存在非有限值 (NaN/Inf)
    """
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def as_fixation_list(fixation_seq: Iterable[int]) -> list[int]:
    """校验自由探索阶段的 fixation 序列，确保所有节点 ID 在 [1, 14] 范围内。

    参数:
        fixation_seq: 注视序列（可迭代的整数）

    返回:
        list[int] — 全部为有效节点 ID

    异常:
        ValueError — 存在超出 1..14 范围的节点
    """
    seq = [int(node) for node in fixation_seq]
    invalid = [node for node in seq if node < 1 or node > 14]
    if invalid:
        raise ValueError(f"fixation_seq contains invalid node ids: {invalid}.")
    return seq


def node_to_internal(external_node: int) -> int:
    """将 1-based 外部节点 ID (1..14) 转换为 0-based 内部索引 (0..13)。

    外部（数据侧）: 使用 fixation_seq、chosen_path、LEGAL_PATHS 中的 1..14 节点编号。
    内部（数组侧）: 使用 0..13 索引来访问 shape=(NODE_COUNT,) 的 mu/sigma 数组。

    异常:
        ValueError — external_node 不在 [1, NODE_COUNT] 范围内
    """
    from .constants import NODE_COUNT

    node = int(external_node)
    if node < 1 or node > NODE_COUNT:
        raise ValueError(f"external_node must be in [1, {NODE_COUNT}], got {node}.")
    return node - 1


def node_to_external(internal_index: int) -> int:
    """将 0-based 内部索引 (0..13) 转换为 1-based 外部节点 ID (1..14)。

    是 node_to_internal() 的逆操作。

    异常:
        ValueError — internal_index 不在 [0, NODE_COUNT-1] 范围内
    """
    from .constants import NODE_COUNT

    idx = int(internal_index)
    if idx < 0 or idx >= NODE_COUNT:
        raise ValueError(f"internal_index must be in [0, {NODE_COUNT - 1}], got {idx}.")
    return idx + 1


def normalize_path(path: Iterable[int]) -> tuple[int, int, int]:
    """将路径对象规范化为长度为 3 的节点编号元组。

    参数:
        path: 可迭代的整数节点 ID

    返回:
        tuple[int, int, int] — 长度为 3 的路径

    异常:
        ValueError — 长度不等于 3
    """
    normalized = tuple(int(node) for node in path)
    if len(normalized) != 3:
        raise ValueError(f"chosen_path must have length 3, got {normalized}.")
    return normalized


def validate_fixation_node(fixation_node: int) -> int:
    """校验 15 位置几何空间中的 fixation 索引，确保在 [0, 14] 范围内。

    参数:
        fixation_node: 注视位置索引（0=中央O, 1..14=任务节点）

    返回:
        int — 合法索引值

    异常:
        ValueError — 超出 [0, 14] 范围
    """
    node = int(fixation_node)
    if node < 0 or node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {node}.")
    return node


# ═══════════════════════════════════════════════════════════════════════
# 数值稳定性包装器
# ═══════════════════════════════════════════════════════════════════════

def softmax(x: np.ndarray) -> np.ndarray:
    """一维 logits 的数值稳定 softmax。

    计算: P_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))

    稳定性措施:
        - 先减去 max(x) 防止 exp 溢出
        - exp 输入裁剪到 EXP_CLIP (700)
        - 分母为 0 或非有限时抛出 FloatingPointError

    异常:
        ValueError — 输入不是 1D 或包含非有限值
        FloatingPointError — 分母不合法
    """
    array = np.asarray(x, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"softmax expects a 1D array, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("softmax input must be finite.")

    shifted = array - np.max(array)          # 减去 max，防止 exp 上溢
    exp_x = np.exp(np.clip(shifted, a_min=None, a_max=EXP_CLIP))  # 裁剪到 ≤ 700
    denom = exp_x.sum()
    if denom <= 0.0 or not np.isfinite(denom):
        raise FloatingPointError("softmax encountered an invalid normalization term.")
    return exp_x / denom


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """适用于标量和数组输入的数值稳定 sigmoid。

    计算: σ(x) = 1 / (1 + exp(-x))

    稳定性措施:
        - x ≥ 0 时使用 1/(1+exp(-x))，避免 exp(+大数)
        - x < 0 时使用 exp(x)/(1+exp(x))，避免 exp(+大数)

    返回:
        x 为标量时返回 float；x 为数组时返回同样 shape 的 ndarray
    """
    array = np.asarray(x, dtype=np.float64)
    positive = array >= 0.0
    out = np.empty_like(array)
    out[positive] = 1.0 / (1.0 + np.exp(-array[positive]))    # x>=0: 安全分支
    exp_x = np.exp(array[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)                     # x<0: 安全分支
    if np.isscalar(x):
        return float(out.item())
    return out


def safe_log(x: float | np.ndarray) -> float | np.ndarray:
    """在取对数前先将输入裁剪到 LOG_EPS=1e-300，防止 log(0) 产生 -inf。

    参数:
        x: 标量或数组

    返回:
        log(clip(x, 1e-300, ∞))
    """
    array = np.asarray(x, dtype=np.float64)
    clipped = np.clip(array, LOG_EPS, None)   # 下界 1e-300
    logged = np.log(clipped)
    if np.isscalar(x):
        return float(logged.item())
    return logged


def zscore_vector(values: np.ndarray) -> np.ndarray:
    """对一维向量做稳定 z-score 标准化。

    计算: z = (x - mean(x)) / std(x)

    稳定性措施:
        - 若 std(x) ≤ ZSCORE_EPS (1e-12)，即所有值近乎相等，返回全零向量
        - 使用总体标准差（ddof=0）

    异常:
        ValueError — 输入不是 1D
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"zscore_vector expects 1D input, got {array.shape}.")
    mean = float(np.mean(array))
    std = float(np.std(array))
    if std <= ZSCORE_EPS:          # 零方差保护：若所有值相同则返回全 0
        return np.zeros_like(array)
    return (array - mean) / std


def zscore_matrix_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对二维矩阵逐列做 z-score，并返回拟合好的 mean/std 以便后续复用。

    参数:
        values: shape=(N, K) — N 个样本，K 个特征列

    返回:
        z: shape=(N, K) — 列标准化后的矩阵（对 std≤1e-12 的列输出全 0）
        mean: shape=(K,) — 每列的均值
        std: shape=(K,) — 每列的总体标准差

    异常:
        ValueError — 输入不是 2D
    """
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {array.shape}.")
    mean = np.mean(array, axis=0)
    std = np.std(array, axis=0)
    safe_std = np.where(std <= ZSCORE_EPS, 1.0, std)  # 低方差列用 1.0 代替，避免除零
    z = (array - mean) / safe_std
    z[:, std <= ZSCORE_EPS] = 0.0                      # 低方差列强制输出 0
    return z, mean.astype(np.float64), std.astype(np.float64)


def apply_column_scaler(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """把预先拟合好的列级 scaler（mean/std）应用于新数据。

    用于 global_scaling 模式：在第一趟前向中拟合全局 mean/std，
    此后在第二趟前向或仿真中复用该 scaler。

    参数:
        values: shape=(N, K) 或 (K,) — 待缩放的数据
        mean: shape=(K,) — 预拟合的列均值
        std: shape=(K,) — 预拟合的列标准差

    返回:
        shape 与 values 相同的标准化后数组
    """
    array = np.asarray(values, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    safe_std = np.where(std_arr <= ZSCORE_EPS, 1.0, std_arr)  # 低标准差列用 1.0 除
    z = (array - mean_arr) / safe_std
    if array.ndim == 2:
        z[:, std_arr <= ZSCORE_EPS] = 0.0       # 二维：低方差列输出 0
    else:
        z[..., std_arr <= ZSCORE_EPS] = 0.0     # 一维：对应位置输出 0
    return z


# ═══════════════════════════════════════════════════════════════════════
# 模型族配置管理
# ═══════════════════════════════════════════════════════════════════════

def normalize_model_spec(model_spec: dict | None) -> dict:
    """规范化模型族配置 dict，填充默认值并校验所有维度的合法性。

    处理流程:
        1. 从 DEFAULT_MODEL_SPEC 复制默认值
        2. 用传入的 model_spec 更新（覆盖默认值）
        3. 校验 update_mode、normalization、sigma_prior_mode、observation_mode、enabled_biases 的合法性
        4. 统理 enabled_biases 的格式（排序去重，按 "side","switch","class" 顺序）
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
    normalization = str(spec["normalization"]).lower()
    observation_mode = str(spec.get("observation_mode", "expected")).lower()

    # 处理 enabled_biases（可能是字符串 "side,switch,class" 或 tuple/list）
    enabled_biases_raw = spec.get("enabled_biases", ())
    if isinstance(enabled_biases_raw, str):
        enabled_biases = tuple(
            token.strip().lower()
            for token in enabled_biases_raw.split(",")
            if token.strip()
        )
    else:
        enabled_biases = tuple(str(token).lower() for token in enabled_biases_raw)

    # 校验各维度合法性
    if update_mode not in VALID_UPDATE_MODES:
        raise ValueError(
            f"update_mode must be one of {sorted(VALID_UPDATE_MODES)}, got {update_mode!r}."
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

    observation_samples = int(spec.get("observation_samples", 1))
    if observation_samples < 1:
        raise ValueError(
            f"observation_samples must be >= 1, got {observation_samples}."
        )
    observation_seed = int(spec.get("observation_seed", 0))
    if observation_seed < 0:
        raise ValueError(f"observation_seed must be non-negative, got {observation_seed}.")

    # 校验偏置
    invalid_biases = sorted(set(enabled_biases).difference(VALID_BIASES))
    if invalid_biases:
        raise ValueError(f"enabled_biases contains invalid entries: {invalid_biases}.")

    # 规范化输出
    spec["update_mode"] = update_mode
    spec["normalization"] = normalization
    spec["sigma_prior_mode"] = sigma_prior_mode
    spec["sigma_prior_value"] = float(sigma_prior_value)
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
    # enabled_biases 按固定顺序排序：(side, switch, class)
    spec["enabled_biases"] = tuple(
        sorted(set(enabled_biases), key=("side", "switch", "class").index)
    )
    return spec


def bias_flags_from_spec(model_spec: dict | None) -> tuple[bool, bool, bool]:
    """从 model_spec 提取三类偏置是否启用的布尔标志。

    返回:
        (use_side, use_switch, use_class) — 三个 bool
    """
    spec = normalize_model_spec(model_spec)
    enabled = set(spec["enabled_biases"])
    return ("side" in enabled, "switch" in enabled, "class" in enabled)


def model_spec_suffix(model_spec: dict | None) -> str:
    """生成用于结果目录命名的稳定 suffix 字符串。

    格式:
        spf-{value}-upd-{update_mode}_norm-{normalization}_bias-{biases}

    示例:
        "spf-10.0-upd-separate_norm-global_scaling_bias-side-switch-class"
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
        f"bias-{bias_text}"
    )
    if spec.get("observation_mode", "expected") != "expected":
        suffix += (
            f"_obs-{spec['observation_mode']}"
            f"-n{int(spec['observation_samples'])}"
            f"-seed{int(spec['observation_seed'])}"
        )
    return suffix


def exploration_param_keys(model_spec: dict | None = None) -> list[str]:
    """返回 exploration 阶段在当前 model_spec 下需要优化的参数键列表。

    参数键取决于 model_spec 的设置:
        - sigma_prior_mode="learn"  → 包含 "sigma_prior"；"fixed" → 不含
        - update_mode="single"      → sigma_min + alpha_obs（共用）
        - update_mode="init_sigma"  → sigma_min_init + sigma_min_explore + alpha_obs
        - update_mode="separate"    → sigma_min_init + alpha_obs_init +
                                       sigma_min_explore + alpha_obs_explore
        - enabled_biases 控制 beta_side/switch/class1-3 的出现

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
        keys.extend(["sigma_min", "alpha_obs"])  # 一套参数用于两个阶段
    elif spec["update_mode"] == "init_sigma":
        keys.extend(["sigma_min_init", "sigma_min_explore", "alpha_obs"])
    else:  # separate
        keys.extend(
            [
                "sigma_min_init",
                "alpha_obs_init",
                "sigma_min_explore",
                "alpha_obs_explore",
            ]
        )
    # ── 连续特征权重 ──
    keys.extend(["beta_v", "beta_u", "beta_d"])

    # ── 偏置参数（根据 enabled_biases）──
    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        keys.append("beta_side")
    if "switch" in enabled:
        keys.append("beta_switch")
    if "class" in enabled:
        keys.extend(["beta_class1", "beta_class2", "beta_class3"])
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
