"""
数据预处理脚本

功能:
    1. 读取原始 CSV 文件
    2. 清洗数据 (过滤无效注视)
    3. 解析所有 JSON 格式列
    4. 保存为 joblib 格式 (DataFrame)

输入: data/interim/<dataset>_merged.csv
输出: data/processed/<dataset>_clean.joblib
"""

# ============================================================================
# 本脚本将原始 CSV 实验数据转换为清洗后的 joblib 格式 DataFrame。
#
# 主要处理流程：
#   1. 加载 CSV 文件，解析所有 JSON 编码的列（列名在 JSON_COLUMNS 中定义）
#   2. 清洗注视序列（fixation_seq）：过滤非法节点编号，只保留 1..14 范围内的合法节点
#   3. 根据注视序列的过滤结果，同步清理 lookValue 列，保证序列与价值一一对应
#   4. 验证 chosen_path 是否为合法的三步路径（长度=3，节点均在 1..14）
#   5. 删除 chosen_path 非法的 trial
#   6. 重命名列、分配 trial_uid、保留最终需要的列子集
#   7. 保存清洗后数据为 joblib 格式，便于后续脚本快速加载
# ============================================================================

import argparse
import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.paths import INTERIM_DATA_DIR, PROCESSED_DATA_DIR  # noqa: E402

# 需要解析为 JSON 的列
# 原始 CSV 中这些列以 JSON 字符串形式存储，预处理时需要统一转为 Python list
JSON_COLUMNS = [
    "sample",
    "lookLoca_raw",
    "lookLoca",
    "lookValue_raw",
    "lookValue",
    "outcome",
    "chosen_path",
    "best_path",
    "optimal_path",
    "event_marker_time",
]


# ---------------------------------------------------------------------------
# 函数：load_raw_csv
# 输入：CSV 文件路径（字符串或 Path 对象）
# 输出：pandas DataFrame
# 功能：检查文件是否存在，存在则用 pandas 读取整个 CSV 并返回
# ---------------------------------------------------------------------------
def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    """加载原始 CSV 文件。"""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"文件不存在: {csv_path}")
    return pd.read_csv(csv_path)


# ---------------------------------------------------------------------------
# 函数：parse_json_column
# 输入：单个单元格的原始值（可能是 JSON 字符串、NaN、数字等）
# 输出：Python list（解析成功）/ []（解析失败或为空）
# 功能：尝试将输入解析为 JSON 列表；若输入为 NaN 或解析失败，返回空列表
# 注意：原始数据中部分列的 JSON 字符串格式不规范，这里做容错处理
# ---------------------------------------------------------------------------
def parse_json_column(value: str) -> list:
    """解析 JSON 字符串为 Python list。"""
    if pd.isna(value):
        return []
    try:
        result = json.loads(value)
        if isinstance(result, list):
            return result
        return [result] if result else []
    except (json.JSONDecodeError, TypeError):
        return []


# ---------------------------------------------------------------------------
# 函数：clean_fixation_seq
# 输入：原始的注视序列列表（可能包含无效值如 NaN、字符串、>= 9000 的标记值）
# 输出：只包含 1..14 范围内整数的合法注视序列
# 功能：过滤掉非任务图节点范围的无效注视记录
# 任务图中的合法节点编号为 1 到 14，其他值（包括 9000+ 的无效标记）均被丢弃
# ---------------------------------------------------------------------------
def clean_fixation_seq(fixation_seq: list) -> list[int]:
    """
    清洗探索序列。
    
    规则:
        - 过滤掉 >= 9000 的值 (无效标记)
        - 返回清洗后的列表
    """
    # 只保留任务图上的合法节点 1..14，其他值视为无效注视。
    return [int(x) for x in fixation_seq if isinstance(x, (int, float)) and 1 <= x <= 14]


# ---------------------------------------------------------------------------
# 函数：clean_lookValue
# 输入：
#   lookValue: 原始价值列表（与原始注视序列等长）
#   original_fixation_seq: 原始注视序列（清洗前）
# 输出：清洗后的价值列表（长度等于合法注视节点数）
# 功能：根据 clean_fixation_seq 的过滤逻辑，取出 lookValue 中对应合法位置的值
# 原因：lookLoca 和 lookValue 是一一对应的并行列，清洗注视序列后需同步裁剪价值列
# ---------------------------------------------------------------------------
def clean_lookValue(lookValue: list, original_fixation_seq: list) -> list[int]:
    """
    清洗 lookValue 列。
    
    规则:
        - 根据 fixation_seq 的过滤结果，删除对应位置的值
    """
    valid_indices = []
    for i, x in enumerate(original_fixation_seq):
        if isinstance(x, (int, float)) and 1 <= x <= 14:
            valid_indices.append(i)
    
    return [lookValue[i] for i in valid_indices if i < len(lookValue)]


# ---------------------------------------------------------------------------
# 函数：is_valid_chosen_path
# 输入：chosen_path 的任意值
# 输出：bool —— 是否为合法的三步路径
# 功能：验证 chosen_path 是否为 list/tuple、长度等于 3、所有节点编号在 1..14
# 原因：后续 choice 拟合依赖 chosen_path 作为监督标签，非法路径无法参与拟合
# ---------------------------------------------------------------------------
def is_valid_chosen_path(chosen_path: object) -> bool:
    """检查 chosen_path 是否是长度为 3 的合法路径。"""
    if not isinstance(chosen_path, (list, tuple)):
        return False
    if len(chosen_path) != 3:
        return False
    return all(isinstance(node, (int, float)) and 1 <= int(node) <= 14 for node in chosen_path)


# ---------------------------------------------------------------------------
# 函数：preprocess_data
# 输入：CSV 文件路径（可选，默认使用 data/interim 下的默认文件）
# 输出：清洗后的 pandas DataFrame
# 功能：完整的数据预处理流水线，串联以下步骤：
#   1. 加载原始 CSV
#   2. 解析 JSON 格式列
#   3. 清洗注视序列及对应的价值列
#   4. 过滤 chosen_path 非法的 trial
#   5. 重命名列、分配唯一 trial_uid、筛选保留列
# ---------------------------------------------------------------------------
def preprocess_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """
    预处理实验数据。
    
    参数
    ----
    csv_path : str | Path | None
        原始 CSV 文件路径。默认为 data/interim/Yaya_mask_merged.csv
    
    返回
    ----
    pd.DataFrame
        清洗后的数据表
    """
    if csv_path is None:
        csv_path = INTERIM_DATA_DIR / "Yaya_mask_merged.csv"
    
    df = load_raw_csv(csv_path)
    
    # 原始 CSV 里很多列都是 JSON 字符串，这里统一转成 Python list，后续才好做逐 trial 处理。
    for col in JSON_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(parse_json_column)
    
    # 清洗 fixation 序列：先丢掉非法节点，再把 lookValue 按合法位置对齐。
    cleaned_fixation_seq = []
    cleaned_lookValue = []
    
    for i, row in df.iterrows():
        lookLoca = row["lookLoca"]
        lookValue = row["lookValue"]
        
        cleaned_seq = clean_fixation_seq(lookLoca)
        cleaned_val = clean_lookValue(lookValue, lookLoca)
        
        cleaned_fixation_seq.append(cleaned_seq)
        cleaned_lookValue.append(cleaned_val)
    
    df["lookLoca"] = cleaned_fixation_seq
    df["lookValue"] = cleaned_lookValue

    # 当前预处理约定：choice 无效时删除整条 trial，使 clean joblib 中的每条记录
    # 都能用于后续 choice 阶段。现有原始数据中该比例较低：完整 Xixi 约 3.48%，
    # 其余数据集为 0%～0.03%，因此当前不再拆分阶段专用的 trial 有效性集合。
    valid_choice_mask = df["chosen_path"].apply(is_valid_chosen_path)
    dropped_choice_count = int((~valid_choice_mask).sum())
    if dropped_choice_count > 0:
        df = df.loc[valid_choice_mask].copy()
        print(f"已删除无效 chosen_path trial: {dropped_choice_count}")
    
    # 把语义更清晰的字段名暴露给模型层，避免后续脚本继续使用旧命名。
    df = df.rename(columns={
        "sample": "node_rewards",
        "lookLoca": "fixation_seq",
    })

    # trial_uid 是后续拟合、仿真、画图统一使用的稳定主键。
    df = df.reset_index(drop=True)
    df.insert(0, "trial_uid", np.arange(1, len(df) + 1, dtype=np.int64))
    
    # 列挑选：只保留模型计算和后续分析实际需要的列，减少 DataFrame 体积
    keep_columns = [
        "trial_uid",
        "trial_num",
        "condition",
        "trial_error",
        "node_rewards",
        "fixation_seq",
        "chosen_path",
        "chosen_path_reward",
        "optimal_path",
        "optimal_path_reward",
        "is_optimal",
    ]
    df = df[keep_columns]
    
    return df


# ---------------------------------------------------------------------------
# 函数：save_to_joblib
# 输入：DataFrame + 输出路径
# 输出：None（副作用：写文件）
# 功能：将 DataFrame 保存为 joblib 格式，使用 compress=3 进行压缩
# ---------------------------------------------------------------------------
def save_to_joblib(df: pd.DataFrame, output_path: str | Path) -> None:
    """
    保存预处理后的数据为 joblib 格式。
    
    参数
    ----
    df : pd.DataFrame
        数据表
    output_path : str | Path
        输出文件路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(df, output_path, compress=3)
    print(f"已保存: {output_path}")


# ---------------------------------------------------------------------------
# 函数：derive_clean_joblib_path
# 输入：原始 CSV 文件名或路径
# 输出：对应的清洗后 joblib 文件路径
# 功能：根据原始 CSV 文件的 stem 推导出 "{stem}_clean.joblib" 文件名
# 例如：Yaya_mask_merged.csv → Yaya_mask_clean.joblib
# ---------------------------------------------------------------------------
def derive_clean_joblib_path(
    input_csv_name: str | Path,
    output_dir: str | Path = PROCESSED_DATA_DIR,
) -> Path:
    """Derive the clean joblib name from the original-file prefix."""
    input_csv_name = Path(input_csv_name)
    stem = input_csv_name.stem
    if stem.endswith("_merged"):
        stem = stem[: -len("_merged")]
    if stem.endswith("_clean"):
        stem = stem[: -len("_clean")]
    return Path(output_dir) / f"{stem}_clean.joblib"


# ---------------------------------------------------------------------------
# 函数：load_from_joblib
# 输入：joblib 文件路径
# 输出：pandas DataFrame
# 功能：从 joblib 文件加载预处理后的 DataFrame，文件不存在时抛出异常
# ---------------------------------------------------------------------------
def load_from_joblib(joblib_path: str | Path) -> pd.DataFrame:
    """
    从 joblib 文件加载预处理后的数据。
    
    参数
    ----
    joblib_path : str | Path
        joblib 文件路径
    
    返回
    ----
    pd.DataFrame
        数据表
    """
    joblib_path = Path(joblib_path)
    if not joblib_path.exists():
        raise FileNotFoundError(f"文件不存在: {joblib_path}")
    
    return joblib.load(joblib_path)


# ---------------------------------------------------------------------------
# 函数：print_summary
# 输入：清洗后的 DataFrame
# 输出：None（副作用：打印统计摘要到 stdout）
# 功能：打印数据集的描述统计信息，包括：
#   - 总 trial 数、列数、列名
#   - trial_error 分布
#   - 注视序列长度统计（最小/最大/平均/空序列数）
#   - condition 分布
#   - is_optimal 比例
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame) -> None:
    """打印数据摘要。"""
    print("=" * 50)
    print("数据摘要")
    print("=" * 50)
    print(f"总 trial 数: {len(df)}")
    print(f"列数: {len(df.columns)}")
    print(f"列名: {list(df.columns)}")
    
    # trial_error 统计
    print("\ntrial_error 统计:")
    print(df["trial_error"].value_counts().sort_index())
    
    # 探索长度统计 (基于 fixation_seq)
    lengths = [len(seq) for seq in df['fixation_seq']]
    print(f"\n探索长度统计:")
    print(f"  - 最小: {min(lengths)}")
    print(f"  - 最大: {max(lengths)}")
    print(f"  - 平均: {np.mean(lengths):.2f}")
    
    # 空探索统计
    empty_count = sum(1 for seq in df['fixation_seq'] if len(seq) == 0)
    print(f"  - 空探索 (fixation_seq=[]): {empty_count}")
    
    # condition 分布
    print(f"\nCondition 分布:")
    print(df["condition"].value_counts().sort_index())
    
    # is_optimal 统计
    print(f"\n选择最优路径: {(df['is_optimal'] == 1).sum()} ({df['is_optimal'].mean():.1%})")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the preprocessing command line."""
    parser = argparse.ArgumentParser(description="Convert an interim CSV to clean joblib data.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=INTERIM_DATA_DIR / "Yaya_mask_merged.csv",
        help="Interim merged CSV to preprocess.",
    )
    parser.add_argument(
        "--output-joblib",
        type=Path,
        default=None,
        help="Output path. Defaults to data/processed/<dataset>_clean.joblib.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the preprocessing pipeline."""
    args = parse_args(argv)
    input_csv = args.input_csv
    output_joblib = (
        args.output_joblib
        if args.output_joblib is not None
        else derive_clean_joblib_path(input_csv)
    )
    
    # 执行预处理
    print("=" * 50)
    print("数据预处理")
    print("=" * 50)
    print(f"输入: {input_csv}")
    print(f"输出: {output_joblib}")
    print()
    
    # 加载并清洗数据
    print("Step 1: 加载原始数据...")
    df = preprocess_data(input_csv)
    print(f"  加载完成: {len(df)} trials")
    
    # 打印摘要
    print("\nStep 2: 数据摘要...")
    print_summary(df)
    
    # 保存为 joblib
    print(f"\nStep 3: 保存为 joblib 格式...")
    save_to_joblib(df, output_joblib)
    
    # 验证加载
    print(f"\nStep 4: 验证加载...")
    loaded_df = load_from_joblib(output_joblib)
    print(f"  加载成功: {len(loaded_df)} trials")
    print(f"  列名: {list(loaded_df.columns)}")
    
    print("\n" + "=" * 50)
    print("预处理完成")
    print("=" * 50)
    return 0


# ============================================================================
# 主入口
#
# 当直接运行此脚本时：
#   1. 根据硬编码的 CSV 文件名构建输入路径和输出路径
#   2. 依次执行：加载 → 清洗 → 打印摘要 → 保存 → 验证加载
# ============================================================================
if __name__ == "__main__":
    raise SystemExit(main())
