from __future__ import annotations

from typing import Iterable

import numpy as np

EPS = 1e-12
LOG_EPS = 1e-300
EXP_CLIP = 700.0


def as_float64_vector(values: Iterable[float], size: int, name: str) -> np.ndarray:
    """将一维数值输入转换为 float64，并强制检查期望 shape。

    该模型的核心状态维度是固定的：
    - 节点层变量使用 shape `(14,)`
    - 路径层变量使用 shape `(8,)`

    这里显式检查 shape，是为了避免 NumPy 广播造成静默错误。
    """
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def as_fixation_list(fixation_seq: Iterable[int]) -> list[int]:
    """校验自由探索阶段的 fixation 序列。

    按文档定义，自由探索阶段的有效注视只能落在 14 个任务节点上。
    中央白点 O 只用于初始化和阶段切换，因此 fixation_seq 中不允许出现 O=0。
    """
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
    """校验 15 位置几何空间中的 fixation 索引。

    几何模块使用 15x15 距离矩阵：
    - 索引 0 对应中央白点 O
    - 索引 1~14 对应任务节点 1~14
    """
    node = int(fixation_node)
    if node < 0 or node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {node}.")
    return node


def softmax(x: np.ndarray) -> np.ndarray:
    """一维 logits 的数值稳定 softmax。

    在指数化前减去最大值，不会改变 softmax 的数学结果，但能显著降低
    `exp(.)` 上溢的风险。
    """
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
    """在取对数前先远离精确 0 的安全 log。

    主要用于似然计算，因为在 softmax/sigmoid 很尖锐时，概率可能非常接近 0。
    """
    array = np.asarray(x, dtype=np.float64)
    clipped = np.clip(array, LOG_EPS, None)
    logged = np.log(clipped)
    if np.isscalar(x):
        return float(logged.item())
    return logged
