# =============================================================================
# 探索阶段左右侧注视比例分析脚本
# =============================================================================
# 用途：统计被试在探索阶段中注视左侧节点 vs 右侧节点的数量与比例。
# 背景：任务空间由 14 个节点组成，被划分为左侧 (1,3,4,7,8,9,10) 和
#       右侧 (2,5,6,11,12,13,14) 两组。分析左右注视偏好可以帮助判断被试
#       是否存在系统性空间偏向（例如倾向于注视某一侧）。
# 输入：预处理后的 *_clean.joblib 文件，包含 fixation_seq 字段。
# 输出：控制台打印左右注视计数、比例和比值。
# =============================================================================

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


# ---------------------------------------------------------------------------
# 项目根目录：用于定位 data/ 目录下的数据文件
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 任务空间的左右半球划分
# 节点编号 1..14，按空间位置分为左右两组。
# LEFT_NODES  / RIGHT_NODES  用于快速判断每个注视点属于哪一侧。
# ---------------------------------------------------------------------------
LEFT_NODES = frozenset((1, 3, 4, 7, 8, 9, 10))
RIGHT_NODES = frozenset((2, 5, 6, 11, 12, 13, 14))


# =============================================================================
# 工具函数：文件名规范化与数据路径解析
# =============================================================================

def _normalize_pipeline_prefix(file_prefix: str) -> str:
    """去除文件前缀中可能带有的 '_clean' 或 '_merged' 后缀，便于匹配。"""
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _data_path_from_prefix(file_prefix: str) -> Path:
    """根据文件前缀推导预处理数据的 joblib 路径。"""
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "data" / f"{normalized_prefix}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file: {candidate}")


# =============================================================================
# 数据加载与过滤
# =============================================================================

def load_trial_dataframe(data_path: str | Path) -> pd.DataFrame:
    """从 joblib 文件加载 trial 级 DataFrame，并校验必要字段。"""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find clean dataset file: {path}")

    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Clean dataset file must contain a DataFrame, got {type(df).__name__}.")
    if "fixation_seq" not in df.columns:
        raise ValueError("Clean dataset DataFrame must contain 'fixation_seq'.")
    return df


def _filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    """按条件过滤 trial：全部试次或仅正确试次。"""
    if trial_filter == "all":
        filtered = df.copy()
    elif trial_filter == "correct_only":
        if "trial_error" not in df.columns:
            raise ValueError("trial_filter='correct_only' requires 'trial_error' column.")
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}.")

    return filtered.reset_index(drop=True)


# =============================================================================
# 核心分析：统计左右侧注视比例
# =============================================================================

def analyze_left_right_fixation_ratio(
    df: pd.DataFrame,
    trial_filter: str = "all",
) -> dict[str, Any]:
    """逐 trial 遍历 fixation_seq，累计左右侧注视次数，计算比例与比值。

    参数
    ----
    df : pd.DataFrame
        预处理后的 trial 级数据，必须包含 'fixation_seq' 字段。
    trial_filter : str
        'all'（全部试次）或 'correct_only'（仅正确试次）。

    返回
    ----
    dict
        包含 n_trials, n_fixations, left_count, right_count,
        left_proportion, right_proportion, left_right_ratio 等指标。
    """
    filtered = _filter_dataframe(df, trial_filter)

    # 初始化左右两侧注视计数器
    left_count = 0
    right_count = 0
    total_fixations = 0

    # 逐 trial、逐注视点遍历统计
    for fixation_seq in filtered["fixation_seq"]:
        if not isinstance(fixation_seq, (list, tuple)):
            raise TypeError(f"fixation_seq must be a list/tuple, got {type(fixation_seq).__name__}.")
        for node in fixation_seq:
            node_int = int(node)
            total_fixations += 1
            # 按照左右节点集合分类累加
            if node_int in LEFT_NODES:
                left_count += 1
            elif node_int in RIGHT_NODES:
                right_count += 1
            else:
                raise ValueError(f"Fixation node {node_int} is outside the expected node set 1..14.")

    if total_fixations <= 0:
        raise ValueError("No fixation data found after filtering.")

    # 计算各项统计指标并返回
    return {
        "n_trials": int(len(filtered)),
        "n_fixations": int(total_fixations),
        "left_count": int(left_count),
        "right_count": int(right_count),
        "left_proportion": float(left_count / total_fixations),
        "right_proportion": float(right_count / total_fixations),
        "left_right_ratio": float(left_count / right_count) if right_count > 0 else float("inf"),
        "trial_filter": trial_filter,
    }


# =============================================================================
# 命令行入口
# =============================================================================

def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="Analyze the proportion of left-side vs right-side exploration fixations."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="Xixi",
        help="Original file prefix, e.g. eyeMovement_Xixi_5sessions.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to *_clean.joblib. If omitted, the script resolves it from --file-prefix.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Whether to analyze all trials or only correct trials.",
    )
    return parser


def main() -> None:
    """主入口：解析参数 -> 加载数据 -> 统计分析 -> 打印结果。"""
    parser = _build_parser()
    args = parser.parse_args()

    # 确定数据文件路径（支持直接指定或通过前缀自动解析）
    data_path = args.data_path if args.data_path is not None else _data_path_from_prefix(args.file_prefix)
    df = load_trial_dataframe(data_path)
    metrics = analyze_left_right_fixation_ratio(df, trial_filter=args.trial_filter)

    # 输出分析结果
    print(f"Data file: {Path(data_path).resolve()}")
    print(f"Trial filter: {metrics['trial_filter']}")
    print(f"Trials used: {metrics['n_trials']}")
    print(f"Fixations used: {metrics['n_fixations']}")
    print(f"Left count: {metrics['left_count']}")
    print(f"Right count: {metrics['right_count']}")
    print(f"Left proportion: {metrics['left_proportion']:.6f}")
    print(f"Right proportion: {metrics['right_proportion']:.6f}")
    print(f"Left/Right ratio: {metrics['left_right_ratio']:.6f}")


if __name__ == "__main__":
    main()
