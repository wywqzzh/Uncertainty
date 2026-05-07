# -*- coding: utf-8 -*-
# _common.py — 脚本层公共工具模块
#
# 提取自多个脚本中重复定义的常量和函数，避免每次修改需同步 5-9 个文件。
# 仅包含零差异或高度相似的代码。差异过大的代码（如 run_task/run_grid、
# Task dataclass）保留在各脚本中。
#
# 使用方式：
#   import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
#   from _common import THREAD_LIMIT_ENV, parse_biases, ...

from __future__ import annotations

import os
from pathlib import Path

from model.utils import model_spec_suffix, normalize_model_spec


# ═══════════════════════════════════════════════════════════════════════
# 1. 并行环境变量限制
# ═══════════════════════════════════════════════════════════════════════
# 限制底层数值库的线程数，防止子进程并行时线程过度竞争导致性能下降。
# 在每个使用 subprocess 的脚本中，通过 _limited_env() 注入到子进程环境。

THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def _limited_env() -> dict[str, str]:
    """构造限制了底层线程数的环境变量字典。"""
    env = dict(os.environ)
    env.update(THREAD_LIMIT_ENV)
    return env


# ═══════════════════════════════════════════════════════════════════════
# 2. 偏置解析
# ═══════════════════════════════════════════════════════════════════════

def parse_biases(biases_text: str) -> tuple[str, ...]:
    """解析逗号分隔的偏置类型字符串，返回去重后的元组。

    统一版本：保留出现顺序，去除重复项。
    与 model.utils 中同名函数不同，该版本不校验合法性（由 model_spec 校验）。

    参数:
        biases_text: 如 "side,switch,class" 或 "none" 或空字符串

    返回:
        去重后的偏置类型元组，如 ("side", "switch", "class")
    """
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    seen: list[str] = []
    for token in text.split(","):
        token = token.strip()
        if token and token not in seen:
            seen.append(token)
    return tuple(seen)


# ═══════════════════════════════════════════════════════════ ═══════════
# 3. 结果文件前缀和输出路径
# ═══════════════════════════════════════════════════════════════════════

def _derive_pipeline_prefix(path: str | Path) -> str:
    """从文件路径中剥离 _clean / _merged / _sim_clean 后缀，得到数据集前缀。

    例: Xixi_clean.joblib → Xixi
        Yaya_mask_merged.csv → Yaya_mask
    """
    stem = Path(path).stem
    for suffix in ("_sim_clean", "_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def result_prefix(path: str | Path, optimizer: str) -> str:
    """生成结果文件统一前缀，如 "Xixi_de_lbfgsb"。

    参数:
        path: 输入 joblib/csv 文件路径
        optimizer: 优化器名称（如 "de_lbfgsb"）
    """
    return f"{_derive_pipeline_prefix(path)}_{str(optimizer).lower()}"


def expected_output_paths(
    joblib_path: str | Path,
    output_dir: str | Path,
    optimizer: str,
    model_spec: dict,
) -> tuple[Path, Path]:
    """根据 model_spec 生成 exploration 和 choice 结果文件路径。

    统一版本：接受 model_spec dict 而非分散的参数。

    参数:
        joblib_path: 输入数据路径
        output_dir: 输出根目录
        optimizer: 优化器名
        model_spec: 模型族规格（会自动规范化）

    返回:
        (exploration_path, choice_path)
    """
    spec = normalize_model_spec(model_spec)
    result_dir = Path(output_dir) / model_spec_suffix(spec)
    prefix = result_prefix(joblib_path, optimizer)
    return (
        result_dir / f"{prefix}_exploration_params.joblib",
        result_dir / f"{prefix}_choice_params.joblib",
    )


# ═══════════════════════════════════════════════════════════════════════
# 4. 并行 worker 数
# ═══════════════════════════════════════════════════════════════════════

def default_max_workers(n_tasks: int) -> int:
    """网格批处理默认并行 worker 数。

    策略：任务数与 CPU 核数之半取较小值，且至少为 1。
    """
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))
