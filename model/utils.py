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
    VALID_SIGMA_PRIOR_MODES,
    VALID_UPDATE_MODES,
    ZSCORE_EPS,
)


def as_float64_vector(values: Iterable[float], size: int, name: str) -> np.ndarray:
    """将一维数值输入转换为 float64，并强制检查期望 shape。"""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def as_fixation_list(fixation_seq: Iterable[int]) -> list[int]:
    """校验自由探索阶段的 fixation 序列。"""
    seq = [int(node) for node in fixation_seq]
    invalid = [node for node in seq if node < 1 or node > 14]
    if invalid:
        raise ValueError(f"fixation_seq contains invalid node ids: {invalid}.")
    return seq


def node_to_internal(external_node: int) -> int:
    """Convert 1-based external node ID (1..14) to 0-based internal index (0..13).

    External (data-facing): uses nodes 1..14 as they appear in fixation_seq,
    chosen_path, and LEGAL_PATHS tuples.

    Internal (array-facing): uses indices 0..13 for indexing into arrays of
    shape (NODE_COUNT,).

    Raises ValueError if external_node is not in [1, NODE_COUNT].
    """
    from .constants import NODE_COUNT

    node = int(external_node)
    if node < 1 or node > NODE_COUNT:
        raise ValueError(f"external_node must be in [1, {NODE_COUNT}], got {node}.")
    return node - 1


def node_to_external(internal_index: int) -> int:
    """Convert 0-based internal index (0..13) to 1-based external node ID (1..14).

    Inverse of node_to_internal().

    Raises ValueError if internal_index is not in [0, NODE_COUNT-1].
    """
    from .constants import NODE_COUNT

    idx = int(internal_index)
    if idx < 0 or idx >= NODE_COUNT:
        raise ValueError(f"internal_index must be in [0, {NODE_COUNT - 1}], got {idx}.")
    return idx + 1


def normalize_path(path: Iterable[int]) -> tuple[int, int, int]:
    """将路径对象规范化为长度为 3 的节点编号元组。"""
    normalized = tuple(int(node) for node in path)
    if len(normalized) != 3:
        raise ValueError(f"chosen_path must have length 3, got {normalized}.")
    return normalized


def validate_fixation_node(fixation_node: int) -> int:
    """校验 15 位置几何空间中的 fixation 索引。"""
    node = int(fixation_node)
    if node < 0 or node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {node}.")
    return node


def softmax(x: np.ndarray) -> np.ndarray:
    """一维 logits 的数值稳定 softmax。"""
    array = np.asarray(x, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"softmax expects a 1D array, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError("softmax input must be finite.")

    shifted = array - np.max(array)
    exp_x = np.exp(np.clip(shifted, a_min=None, a_max=EXP_CLIP))
    denom = exp_x.sum()
    if denom <= 0.0 or not np.isfinite(denom):
        raise FloatingPointError("softmax encountered an invalid normalization term.")
    return exp_x / denom


def sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    """适用于标量和数组输入的数值稳定 sigmoid。"""
    array = np.asarray(x, dtype=np.float64)
    positive = array >= 0.0
    out = np.empty_like(array)
    out[positive] = 1.0 / (1.0 + np.exp(-array[positive]))
    exp_x = np.exp(array[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    if np.isscalar(x):
        return float(out.item())
    return out


def safe_log(x: float | np.ndarray) -> float | np.ndarray:
    """在取对数前先远离精确 0 的安全 log。"""
    array = np.asarray(x, dtype=np.float64)
    clipped = np.clip(array, LOG_EPS, None)
    logged = np.log(clipped)
    if np.isscalar(x):
        return float(logged.item())
    return logged


def zscore_vector(values: np.ndarray) -> np.ndarray:
    """对一维向量做稳定 z-score。"""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"zscore_vector expects 1D input, got {array.shape}.")
    mean = float(np.mean(array))
    std = float(np.std(array))
    if std <= ZSCORE_EPS:
        return np.zeros_like(array)
    return (array - mean) / std


def zscore_matrix_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对二维矩阵逐列做 z-score，并返回 mean/std 以便复用。"""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {array.shape}.")
    mean = np.mean(array, axis=0)
    std = np.std(array, axis=0)
    safe_std = np.where(std <= ZSCORE_EPS, 1.0, std)
    z = (array - mean) / safe_std
    z[:, std <= ZSCORE_EPS] = 0.0
    return z, mean.astype(np.float64), std.astype(np.float64)


def apply_column_scaler(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """把预先拟合好的列级 scaler 应用于新数据。"""
    array = np.asarray(values, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    safe_std = np.where(std_arr <= ZSCORE_EPS, 1.0, std_arr)
    z = (array - mean_arr) / safe_std
    if array.ndim == 2:
        z[:, std_arr <= ZSCORE_EPS] = 0.0
    else:
        z[..., std_arr <= ZSCORE_EPS] = 0.0
    return z


def normalize_model_spec(model_spec: dict | None) -> dict:
    """规范化模型族配置，并填充默认值。"""
    spec = dict(DEFAULT_MODEL_SPEC)
    if model_spec is not None:
        spec.update(model_spec)

    update_mode = str(spec["update_mode"]).lower()
    normalization = str(spec["normalization"]).lower()
    enabled_biases_raw = spec.get("enabled_biases", ())
    if isinstance(enabled_biases_raw, str):
        enabled_biases = tuple(
            token.strip().lower()
            for token in enabled_biases_raw.split(",")
            if token.strip()
        )
    else:
        enabled_biases = tuple(str(token).lower() for token in enabled_biases_raw)

    if update_mode not in VALID_UPDATE_MODES:
        raise ValueError(
            f"update_mode must be one of {sorted(VALID_UPDATE_MODES)}, got {update_mode!r}."
        )
    if normalization not in VALID_NORMALIZATION_MODES:
        raise ValueError(
            "normalization must be one of "
            f"{sorted(VALID_NORMALIZATION_MODES)}, got {normalization!r}."
        )
    sigma_prior_mode = str(spec.get("sigma_prior_mode", "learn")).lower()
    if sigma_prior_mode not in VALID_SIGMA_PRIOR_MODES:
        raise ValueError(
            "sigma_prior_mode must be one of "
            f"{sorted(VALID_SIGMA_PRIOR_MODES)}, got {sigma_prior_mode!r}."
        )
    if "sigma_prior_value" in spec:
        sigma_prior_value = float(spec["sigma_prior_value"])
    elif "sigma_prior" in spec:
        sigma_prior_value = float(spec["sigma_prior"])
    else:
        sigma_prior_value = float(DEFAULT_MODEL_SPEC["sigma_prior_value"])
    spec.pop("sigma_prior", None)
    if not np.isfinite(sigma_prior_value) or sigma_prior_value <= 0.0:
        raise ValueError(
            f"sigma_prior_value must be a positive finite number, got {sigma_prior_value}."
        )
    invalid_biases = sorted(set(enabled_biases).difference(VALID_BIASES))
    if invalid_biases:
        raise ValueError(f"enabled_biases contains invalid entries: {invalid_biases}.")

    spec["update_mode"] = update_mode
    spec["normalization"] = normalization
    spec["sigma_prior_mode"] = sigma_prior_mode
    spec["sigma_prior_value"] = float(sigma_prior_value)
    spec["enabled_biases"] = tuple(
        sorted(set(enabled_biases), key=("side", "switch", "class").index)
    )
    return spec


def bias_flags_from_spec(model_spec: dict | None) -> tuple[bool, bool, bool]:
    """返回 side / switch / class 三类 bias 是否启用。"""
    spec = normalize_model_spec(model_spec)
    enabled = set(spec["enabled_biases"])
    return ("side" in enabled, "switch" in enabled, "class" in enabled)


def model_spec_suffix(model_spec: dict | None) -> str:
    """生成用于结果目录命名的稳定 suffix。"""
    spec = normalize_model_spec(model_spec)
    bias_text = "none" if not spec["enabled_biases"] else "-".join(spec["enabled_biases"])
    prefix = ""
    if spec["sigma_prior_mode"] == "fixed":
        prefix = f"spf-{float(spec['sigma_prior_value'])}-"
    return (
        f"{prefix}"
        f"upd-{spec['update_mode']}_"
        f"norm-{spec['normalization']}_"
        f"bias-{bias_text}"
    )


def exploration_param_keys(model_spec: dict | None = None) -> list[str]:
    """返回 exploration 阶段在当前 model_spec 下需要优化的参数键。"""
    spec = normalize_model_spec(model_spec)
    keys: list[str] = []
    if spec["sigma_prior_mode"] == "learn":
        keys.append("sigma_prior")
    if spec["update_mode"] == "single":
        keys.extend(["sigma_min", "alpha_obs"])
    elif spec["update_mode"] == "init_sigma":
        keys.extend(["sigma_min_init", "sigma_min_explore", "alpha_obs"])
    else:
        keys.extend(
            [
                "sigma_min_init",
                "alpha_obs_init",
                "sigma_min_explore",
                "alpha_obs_explore",
            ]
        )
    keys.extend(["beta_v", "beta_u", "beta_d"])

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
    """Expand a base model_spec into one or two sigma-prior-specific specs."""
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
