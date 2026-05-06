# -*- coding: utf-8 -*-
# geometry.py — 任务几何常量与坐标构建
#
# 本模块定义：
#   1. 固定的任务几何常量（合法路径、左右侧划分、空间位置类别）
#   2. build_geometry(l) 函数，生成包含坐标、距离矩阵等在内的几何 dict
#
# 坐标约定：
#   - 中央白点 O 位于原点 (0, 0)
#   - 节点 1..14 按 task.md 定义的位置排列
#   - 所有边长为 l（默认为 1.0）
#   - 索引 0 = O，索引 1..14 = 任务节点（用于 dist_matrix）
#
# 合法路径为固定 8 条、固定顺序；左右侧和位置类别的划分也是编译时固定。

from __future__ import annotations

import numpy as np
from scipy.spatial import distance_matrix as scipy_distance_matrix

from .constants import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT

# ── 合法路径（1-based 节点编号）────────────────────────────────────────
# 8 条合法路径、深度为 3 的节点组合，不可在运行时修改。
# 顺序固定：先左侧子树 (1→), 再右侧子树 (2→)。

LEGAL_PATHS = [
    (1, 3, 7),                # 左支 → 左上 → 左上外侧叶
    (1, 3, 8),                # 左支 → 左上 → 左上内侧叶
    (1, 4, 9),                # 左支 → 左下 → 左下内侧叶
    (1, 4, 10),               # 左支 → 左下 → 左下外侧叶
    (2, 5, 11),               # 右支 → 右上 → 右上外侧叶
    (2, 5, 12),               # 右支 → 右上 → 右上内侧叶
    (2, 6, 13),               # 右支 → 右下 → 右下外侧叶
    (2, 6, 14),               # 右支 → 右下 → 右下内侧叶
]

# ── 左右侧节点划分 ────────────────────────────────────────────────────
# 用于探索策略中的边侧偏好 (beta_side) 和切换偏好 (beta_switch)。
# 左侧 = 以 O 为界 x 轴负半轴方向；右侧 = x 轴正半轴方向。

LEFT_NODE_IDS = (1, 3, 4, 7, 8, 9, 10)     # 左侧 7 个节点
RIGHT_NODE_IDS = (2, 5, 6, 11, 12, 13, 14)  # 右侧 7 个节点

# ── 四类空间位置划分 ──────────────────────────────────────────────────
# 用于探索策略中的空间位置偏好 (beta_class1/2/3)。
# class 4（内侧叶节点 8,9,12,13）作为隐式基线，不配备独立的 β 参数。
# 每一类内的节点按先左后右的顺序排列。

POSITION_CLASS_IDS = (
    (1, 2),                   # Class 1: 第一层分叉节点（直连 O 的两侧起点）
    (3, 4, 5, 6),             # Class 2: 第二层分叉节点
    (7, 10, 11, 14),          # Class 3: 外侧叶节点（最外围的叶子）
    (8, 9, 12, 13),           # Class 4: 内侧叶节点（最靠近中心的叶子）— 隐式基线
)

# ── 编译时校验：LEGAL_PATHS 长度必须等于 PATH_COUNT ───────────────────
if len(LEGAL_PATHS) != PATH_COUNT:
    raise ValueError(f"LEGAL_PATHS length ({len(LEGAL_PATHS)}) != PATH_COUNT ({PATH_COUNT}).")


def build_geometry(l: float = 1.0) -> dict:
    """构建 task.md 中定义的固定任务几何，返回包含坐标、距离、路径索引、掩码的 dict。

    参数:
        l: float — 边长，必须 > 0。固定为 1.0（当前主模型不将 l 作为自由参数）。

    返回:
        dict 包含以下键:
            "l": float                       — 边长
            "node_coords": ndarray(14, 2)    — 14 个任务节点的 (x, y) 坐标
            "all_coords": ndarray(15, 2)     — 索引 0 = O, 索引 1..14 = 节点
            "dist_matrix": ndarray(15, 15)   — 欧式距离矩阵（对称）
            "legal_paths": list[tuple]       — 8 条合法路径（1-based 节点编号）
            "path_indices": ndarray(8, 3)    — 0-based 内部索引（用于 mu/sigma 索引）
            "side_left_mask": ndarray(14,)   — 左侧节点为 1.0，右侧为 0.0
            "position_class_index": ndarray(14,) — 0..3 空间位置类别索引

    坐标计算方法:
        a_coord = 1 + √3/2 用于确定第二层节点 x 坐标；
        角度 15° 和 75° 的正余弦用于确定叶子节点偏移。
        所有坐标乘以 l 缩放。
    """
    if l <= 0.0:
        raise ValueError(f"l must be positive, got {l}.")

    edge_length = float(l)

    # 几何常量（与 l 无关的比例因子）
    a_coord = 1.0 + np.sqrt(3.0) / 2.0   # 第二层节点 x 坐标的比例因子
    cos15 = np.cos(np.radians(15.0))       # cos(15°) — 外侧叶节点 x 偏移
    sin15 = np.sin(np.radians(15.0))       # sin(15°) — 外侧叶节点 y 偏移
    cos75 = np.cos(np.radians(75.0))       # cos(75°) — 内侧叶节点 x 偏移
    sin75 = np.sin(np.radians(75.0))       # sin(75°) — 内侧叶节点 y 偏移

    # ── 14 个节点坐标（1-based 编号）──────────────────────────────────
    # 按 task.md 定义的几何关系排列：左侧节点 x < 0，右侧 x > 0。
    # 索引 0..13 对应节点 1..14。
    node_coords = np.array(
        [
            [-1.0, 0.0],                        # 节点 1  — 左侧第一层
            [1.0, 0.0],                         # 节点 2  — 右侧第一层
            [-a_coord, 0.5],                     # 节点 3  — 左侧第二层 (上)
            [-a_coord, -0.5],                    # 节点 4  — 左侧第二层 (下)
            [a_coord, 0.5],                      # 节点 5  — 右侧第二层 (上)
            [a_coord, -0.5],                     # 节点 6  — 右侧第二层 (下)
            [-(a_coord + cos15), 0.5 - sin15],   # 节点 7  — 左上外侧叶
            [-(a_coord + cos75), 0.5 + sin75],   # 节点 8  — 左上内侧叶
            [-(a_coord + cos75), -(0.5 + sin75)],# 节点 9  — 左下内侧叶
            [-(a_coord + cos15), -(0.5 - sin15)],# 节点 10 — 左下外侧叶
            [a_coord + cos75, 0.5 + sin75],      # 节点 11 — 右上外侧叶
            [a_coord + cos15, 0.5 - sin15],      # 节点 12 — 右上内侧叶
            [a_coord + cos15, -(0.5 - sin15)],   # 节点 13 — 右下外侧叶
            [a_coord + cos75, -(0.5 + sin75)],   # 节点 14 — 右下内侧叶
        ],
        dtype=np.float64,
    ) * edge_length  # 乘以 l 缩放

    # 校验节点数量
    if node_coords.shape[0] != NODE_COUNT:
        raise ValueError(f"node_coords has {node_coords.shape[0]} nodes, expected {NODE_COUNT}.")

    # ── 加入中央点 O，构建 15×15 欧式距离矩阵 ──────────────────────────
    # all_coords[0] = O = (0,0); all_coords[1..14] = 节点 1..14
    center_coord = np.array([[0.0, 0.0]], dtype=np.float64)
    all_coords = np.vstack([center_coord, node_coords])
    dist_matrix = scipy_distance_matrix(all_coords, all_coords).astype(np.float64)

    if dist_matrix.shape != (DIST_MATRIX_DIM, DIST_MATRIX_DIM):
        raise ValueError(
            f"dist_matrix shape is {dist_matrix.shape}, "
            f"expected ({DIST_MATRIX_DIM}, {DIST_MATRIX_DIM})."
        )

    # ── 路径索引（0-based 内部版本）────────────────────────────────────
    # 将 1-based LEGAL_PATHS 转为 0-based 索引，用于索引 shape=(14,) 的 mu/sigma 数组
    path_indices = np.array(
        [[i - 1, j - 1, k - 1] for (i, j, k) in LEGAL_PATHS],
        dtype=np.int32,
    )

    # ── 左侧掩码 ──────────────────────────────────────────────────────
    # shape=(14,)，float64，左侧节点 = 1.0，右侧 = 0.0
    side_left_mask = np.array(
        [1.0 if node_id in LEFT_NODE_IDS else 0.0 for node_id in range(1, NODE_COUNT + 1)],
        dtype=np.float64,
    )

    # ── 位置类别索引 ──────────────────────────────────────────────────
    # shape=(14,)，int64，取值 0..3，对应 POSITION_CLASS_IDS 的四类
    position_class_index = np.empty(NODE_COUNT, dtype=np.int64)
    for class_idx, node_group in enumerate(POSITION_CLASS_IDS):
        for node_id in node_group:
            position_class_index[node_id - 1] = class_idx

    return {
        "l": edge_length,
        "node_coords": node_coords,
        "all_coords": all_coords,
        "dist_matrix": dist_matrix,
        "legal_paths": list(LEGAL_PATHS),
        "path_indices": path_indices,
        "side_left_mask": side_left_mask,
        "position_class_index": position_class_index,
    }
