"""
数据预处理脚本

功能:
    1. 读取原始 CSV 文件
    2. 清洗数据 (过滤无效注视)
    3. 解析所有 JSON 格式列
    4. 保存为 joblib 格式 (DataFrame)

输入: data/explorationEyeTrackDemo_merged.csv
输出: data/explorationEyeTrackDemo_clean.joblib
"""

import json
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# 需要解析为 JSON 的列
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


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    """加载原始 CSV 文件。"""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"文件不存在: {csv_path}")
    return pd.read_csv(csv_path)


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


def clean_fixation_seq(fixation_seq: list) -> list[int]:
    """
    清洗探索序列。
    
    规则:
        - 过滤掉 >= 9000 的值 (无效标记)
        - 返回清洗后的列表
    """
    # 只保留任务图上的合法节点 1..14，其他值视为无效注视。
    return [int(x) for x in fixation_seq if isinstance(x, (int, float)) and 1 <= x <= 14]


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


def is_valid_chosen_path(chosen_path: object) -> bool:
    """检查 chosen_path 是否是长度为 3 的合法路径。"""
    if not isinstance(chosen_path, (list, tuple)):
        return False
    if len(chosen_path) != 3:
        return False
    return all(isinstance(node, (int, float)) and 1 <= int(node) <= 14 for node in chosen_path)


def preprocess_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """
    预处理实验数据。
    
    参数
    ----
    csv_path : str | Path | None
        原始 CSV 文件路径。默认为 data/explorationEyeTrackDemo_merged.csv
    
    返回
    ----
    pd.DataFrame
        清洗后的数据表
    """
    if csv_path is None:
        csv_path = Path(__file__).parent.parent / "data" / "explorationEyeTrackDemo_merged.csv"
    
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

    # choice 监督依赖 chosen_path，因此先删掉无法形成合法三步路径的 trial。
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
    
    # 列挑选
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


def derive_clean_joblib_path(input_csv_name: str | Path) -> Path:
    """Derive the clean joblib name from the original-file prefix."""
    input_csv_name = Path(input_csv_name)
    stem = input_csv_name.stem
    if stem.endswith("_merged"):
        stem = stem[: -len("_merged")]
    if stem.endswith("_clean"):
        stem = stem[: -len("_clean")]
    return input_csv_name.with_name(f"{stem}_clean.joblib")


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


def print_summary(df: pd.DataFrame) -> None:
    """打印数据摘要。"""
    print("=" * 50)
    print("数据摘要")
    print("=" * 50)
    print(f"总 trial 数: {len(df)}")
    print(f"列数: {len(df.columns)}")
    print(f"列名: {list(df.columns)}")
    
    # trial_error 统计
    print(f"\ntrial_error 统计:")
    print(f"  - trial_error=0: {(df['trial_error'] == 0).sum()}")
    print(f"  - trial_error=6: {(df['trial_error'] == 6).sum()}")
    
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


if __name__ == "__main__":
    # 定义路径
    data_dir = Path(__file__).parent.parent / "data"
    input_csv_name = "Yaya_mask_merged.csv"
    input_csv = data_dir / input_csv_name
    output_joblib = derive_clean_joblib_path(input_csv)
    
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
