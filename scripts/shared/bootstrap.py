"""论文的分块重采样随机流。"""

import json
from pathlib import Path

import numpy as np


def remaining_conditions(panel, seed=1234):
    """从原论文 Xixi Mask 第一组的抽样起点继续，使 No mask 样本量不影响其余九组。"""
    rng = np.random.default_rng(seed)
    if seed == 1234:
        path = Path(__file__).resolve().parents[2] / "configs/bootstrap_after_no_mask.json"
        rng.bit_generator.state = json.loads(path.read_text())[panel]
    return rng
