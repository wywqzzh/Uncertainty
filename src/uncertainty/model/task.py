# -*- coding: utf-8 -*-
"""14 节点树任务的静态契约入口。

这个模块不定义新的任务逻辑，只把任务层面的稳定约定集中暴露出来：

- 节点数、路径数、距离矩阵维度等维度常量；
- 合法路径顺序、左右侧节点、位置类别等几何约定；
- 节点编号和 fixation/path 校验工具。

重构后其它模块优先从这里读取任务约定，而不是分别直接依赖
``constants.py``、``geometry.py``、``utils.py``。这样可以让 observation、
belief、descriptive policy 只关心自己的计算逻辑，同时保持外部行为完全不变。
"""

from __future__ import annotations

# 维度常量：所有数值函数都依赖这些固定 shape。
from .constants import (
    DIST_MATRIX_DIM,
    NODE_COUNT,
    PATH_COUNT,
)

# 几何常量：LEGAL_PATHS 的顺序会直接影响路径索引、拟合结果和输出文件，
# 因此这里只做 re-export，绝不重排或重新构造。
from .geometry import (
    LEGAL_PATHS,
    LEFT_NODE_IDS,
    POSITION_CLASS_IDS,
    RIGHT_NODE_IDS,
    build_geometry,
)

# 任务编号与输入校验工具：外部 trial 使用节点编号 1..14，
# 内部数组索引使用 0..13，中心点 O 仅在几何/初始化中作为索引 0 出现。
from .utils import (
    as_fixation_list,
    node_to_external,
    node_to_internal,
    normalize_path,
    validate_fixation_node,
)

# 显式声明任务层公共 API，避免调用方依赖底层模块的偶然实现细节。
__all__ = [
    "DIST_MATRIX_DIM",
    "LEGAL_PATHS",
    "LEFT_NODE_IDS",
    "NODE_COUNT",
    "PATH_COUNT",
    "POSITION_CLASS_IDS",
    "RIGHT_NODE_IDS",
    "as_fixation_list",
    "build_geometry",
    "node_to_external",
    "node_to_internal",
    "normalize_path",
    "validate_fixation_node",
]
