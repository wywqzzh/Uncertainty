from __future__ import annotations

from typing import Iterable

import numpy as np

EPS = 1e-12
LOG_EPS = 1e-300
EXP_CLIP = 700.0

VALID_UPDATE_MODES = {"single", "init_sigma", "separate"}
VALID_NORMALIZATION_MODES = {"raw", "global_scaling", "stepwise_zscore"}
VALID_BIASES = {"side", "switch", "class"}

DEFAULT_MODEL_SPEC = {
    "update_mode": "separate",
    "normalization": "stepwise_zscore",
    "enabled_biases": ("side", "switch", "class"),
}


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
    if std <= EPS:
        return np.zeros_like(array)
    return (array - mean) / std


def zscore_matrix_columns(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对二维矩阵逐列做 z-score，并返回 mean/std 以便复用。"""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {array.shape}.")
    mean = np.mean(array, axis=0)
    std = np.std(array, axis=0)
    safe_std = np.where(std <= EPS, 1.0, std)
    z = (array - mean) / safe_std
    z[:, std <= EPS] = 0.0
    return z, mean.astype(np.float64), std.astype(np.float64)


def apply_column_scaler(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """把预先拟合好的列级 scaler 应用于新数据。"""
    array = np.asarray(values, dtype=np.float64)
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.asarray(std, dtype=np.float64)
    safe_std = np.where(std_arr <= EPS, 1.0, std_arr)
    z = (array - mean_arr) / safe_std
    if array.ndim == 2:
        z[:, std_arr <= EPS] = 0.0
    else:
        z[..., std_arr <= EPS] = 0.0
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
    invalid_biases = sorted(set(enabled_biases).difference(VALID_BIASES))
    if invalid_biases:
        raise ValueError(f"enabled_biases contains invalid entries: {invalid_biases}.")

    spec["update_mode"] = update_mode
    spec["normalization"] = normalization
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
    return (
        f"upd-{spec['update_mode']}_"
        f"norm-{spec['normalization']}_"
        f"bias-{bias_text}"
    )
