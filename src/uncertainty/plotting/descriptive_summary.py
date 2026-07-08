# 模型摘要可视化脚本
# 生成包含三个子图的总览图：
#   1. 探索阶段准确率 — 每个注视步骤上模型预测下一个注视点的 top-1 准确率，对比随机基线 (1/14)
#   2. 选择阶段准确率 — 模型预测最终路径选择的准确率，对比随机基线 (1/8)
#   3. 行为策略参数 — 以水平条形图展示探索与选择阶段的关键参数（beta_u, beta_v, bias 项等）
# 支持批量网格扫描：多种 update_mode × normalization × biases 组合，通过并行进程加速出图。

from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import types

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from uncertainty.model.descriptive.generative import choice_prob as model_choice_prob
from uncertainty.model.descriptive.params import expand_sigma_prior_model_specs, normalize_model_spec
from uncertainty.outputs import fit_result_path, fit_result_stem

# 输出目录与颜色常量
FIGS_DIR = PROJECT_ROOT / "outputs" / "figures" / "descriptive"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "descriptive_fit"
EXPLORE_COLOR = "#1f77b4"      # 探索阶段相关图形颜色
CHOICE_COLOR = "#ff7f0e"        # 选择阶段相关图形颜色
BASELINE_COLOR = "#8a8f98"      # 随机基线/辅助信息颜色
_NODE_COUNT = 14                # 任务图共有 14 个节点（编号 1..14）
_PATH_COUNT = 8                 # 合法路径共 8 条（三层二叉树的全路径组合）
_LEGAL_PATHS = (
    (1, 3, 7),
    (1, 3, 8),
    (1, 4, 9),
    (1, 4, 10),
    (2, 5, 11),
    (2, 5, 12),
    (2, 6, 13),
    (2, 6, 14),
)


@dataclass(frozen=True)
class SummaryTask:
    """单个模型摘要绘图任务的参数封装，包含数据前缀、优化器类型、模型规格等。"""
    file_prefix: str
    optimizer: str
    output_dir: Path
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    title: str
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    """单个任务执行完毕后返回的结果记录。"""
    file_prefix: str
    update_mode: str
    normalization: str
    biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    output_path: Path
    elapsed_seconds: float
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行画图前先输出当前组合，方便知道是哪一张图在生成。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    """去除文件前缀中 `_clean` 或 `_merged` 等流水线后缀，得到统一的数据标识名。"""
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _result_prefix(file_prefix: str, optimizer: str) -> str:
    """拼接拟合结果文件的前缀，格式为 `<数据标识>_<优化器名>`。"""
    return f"{_normalize_pipeline_prefix(file_prefix)}_{str(optimizer).lower()}"


def _model_spec(
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> dict:
    """Build the normalized descriptive model spec used by flat filenames."""

    return normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
            "sigma_prior_mode": sigma_prior_mode,
            "sigma_prior_value": sigma_prior_value,
        }
    )


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    """将逗号分隔的偏置字符串解析为去重后的元组，空字符串或 "none" 返回空元组。"""
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _parse_csv_values(value: str, label: str) -> list[str]:
    """解析逗号分隔的字符串值列表。"""
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def _parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    """解析逗号分隔值，并校验每个值必须在合法集合中。"""
    values = _parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def _parse_bias_specs(value: str) -> list[str]:
    """解析分号分隔的多组偏置规格，每组是一个逗号分隔的偏置列表。"""
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def _result_dir(
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """返回扁平拟合结果目录；模型规格写入文件名。"""
    _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(output_dir)


def _figure_dir(
    figs_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """返回扁平图片输出目录；模型规格写入文件名。"""
    _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(figs_dir)


def default_max_workers(n_tasks: int) -> int:
    """根据任务数和 CPU 核心数自动确定并行工作进程数（取任务数与 CPU 半核数的最小值）。"""
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def _data_path_from_prefix(file_prefix: str) -> Path:
    """根据文件前缀查找对应的预处理数据集文件 *_clean.joblib。"""
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "data" / f"{normalized_prefix}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}.")


def _belief_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """根据模型参数定位探索阶段信念轨迹文件 *_exploration_belief.joblib。"""
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    candidate = fit_result_path(output_dir, file_prefix, optimizer, model_spec, "exploration_belief")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration belief file: {candidate}")


def _exploration_params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """根据模型参数定位探索阶段拟合参数文件 *_exploration_params.joblib。"""
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    candidate = fit_result_path(output_dir, file_prefix, optimizer, model_spec, "exploration_params")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration params file: {candidate}")


def _choice_params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """根据模型参数定位选择阶段拟合参数文件 *_choice_params.joblib。"""
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    candidate = fit_result_path(output_dir, file_prefix, optimizer, model_spec, "choice_params")
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find choice result file: {candidate}")


def load_trial_dataframe(data_path: str | Path) -> pd.DataFrame:
    """加载预处理后的 trial 数据 DataFrame，并进行基本类型校验。"""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find clean dataset file: {path}")

    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Clean dataset file must contain a DataFrame, got {type(df).__name__}.")
    return df


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    """加载信念轨迹 payload 文件，校验必须包含 belief_trajs, final_beliefs, trial_ids, metadata。"""
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration belief file must contain a dict, got {type(payload).__name__}."
        )

    required_keys = {"belief_trajs", "final_beliefs", "trial_ids", "metadata"}
    missing = required_keys.difference(payload.keys())
    if missing:
        raise ValueError(f"Exploration belief file is missing keys: {sorted(missing)}")
    return payload


def load_choice_payload(choice_path: str | Path) -> dict[str, Any]:
    """加载选择阶段拟合结果 payload，校验必须包含 params 和 metadata。"""
    path = Path(choice_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find choice result file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Choice result file must contain a dict, got {type(payload).__name__}.")
    required_keys = {"params", "metadata"}
    missing = required_keys.difference(payload.keys())
    if missing:
        raise ValueError(f"Choice result file is missing keys: {sorted(missing)}")
    return payload


def _load_params_payload(path: str | Path, required_stage: str) -> dict[str, Any]:
    """加载拟合参数 payload 并校验 stage 字段与 params 字典的有效性。"""
    payload = joblib.load(Path(path))
    if not isinstance(payload, dict):
        raise TypeError(f"Parameter file must contain a dict, got {type(payload).__name__}.")
    if payload.get("stage") != required_stage:
        raise ValueError(
            f"Expected stage {required_stage!r}, got {payload.get('stage')!r} in {path}."
        )
    params = payload.get("params")
    if not isinstance(params, dict):
        raise ValueError(f"Parameter file {path} does not contain a valid 'params' dict.")
    return payload


def _filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    """按指定策略过滤 trial 数据：`all` 保留全部，`correct_only` 仅保留无错误 trial。"""
    if trial_filter == "all":
        filtered = df.copy()
    elif trial_filter == "correct_only":
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(
            f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}."
        )
    return filtered.reset_index(drop=True)


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    """确保 DataFrame 存在唯一的 trial_uid 列，若无则自动生成从 1 开始的整数序列。"""
    if "trial_uid" in df.columns:
        if df["trial_uid"].isna().any():
            raise ValueError("Column 'trial_uid' contains missing values.")
        if df["trial_uid"].duplicated().any():
            raise ValueError("Column 'trial_uid' must be unique.")
        return df.copy()

    df_with_uid = df.copy().reset_index(drop=True)
    df_with_uid.insert(0, "trial_uid", np.arange(1, len(df_with_uid) + 1, dtype=np.int64))
    return df_with_uid


def _choice_prob(
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
    beta_choice_v: float,
    beta_choice_u: float,
    model_spec: dict | None = None,
    choice_scaler: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """按模型规格计算 choice 概率，保证画图评估与拟合目标一致。"""
    spec = normalize_model_spec(model_spec)
    scaler_kwargs = {}
    if spec["normalization"] == "global_scaling":
        if choice_scaler is None:
            raise ValueError("global_scaling choice accuracy requires choice_scaler.")
        scaler_kwargs = {
            "global_mean": np.asarray(choice_scaler["mean"], dtype=np.float64),
            "global_std": np.asarray(choice_scaler["std"], dtype=np.float64),
        }
    return model_choice_prob(
        np.asarray(mu_path, dtype=np.float64),
        np.asarray(sigma_path, dtype=np.float64),
        beta_choice_v,
        beta_choice_u,
        model_spec=spec,
        **scaler_kwargs,
    )


def _choice_scaler_from_final_beliefs(final_beliefs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """为旧结果文件补算 choice global scaler，规则与 fit 阶段一致。
    从所有 trial 的最终信念中拼接 mu_path 和 sigma_path，计算全局均值与标准差。"""
    mu_stack = np.concatenate(
        [np.asarray(item["mu_path"], dtype=np.float64) for item in final_beliefs]
    )
    sigma_stack = np.concatenate(
        [np.asarray(item["sigma_path"], dtype=np.float64) for item in final_beliefs]
    )
    return {
        "mean": np.array([mu_stack.mean(), sigma_stack.mean()], dtype=np.float64),
        "std": np.array([mu_stack.std(), sigma_stack.std()], dtype=np.float64),
    }


def compute_stepwise_top1_accuracy(
    belief_payload: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    """逐步骤计算探索阶段 top-1 预测准确率。

    对每个 trial 的每个注视步骤，取模型预测概率最高的节点作为预测值，
    与真实下一个注视节点比较，统计各步骤的准确率。
    返回每步的准确率、正确/总计数、整体准确率及随机基线 (1/14)。
    """
    belief_trajs = belief_payload["belief_trajs"]
    trial_ids = belief_payload["trial_ids"]
    if len(belief_trajs) != len(trial_ids):
        raise ValueError("belief_trajs and trial_ids must have the same length.")
    metadata = belief_payload.get("metadata", {})
    trial_filter = str(metadata.get("trial_filter", "all"))
    trial_id_column = str(metadata.get("trial_id_column", ""))
    filtered_df = _filter_dataframe(_ensure_trial_uid_column(df), trial_filter)
    if len(filtered_df) != len(belief_trajs):
        raise ValueError(
            "Filtered clean dataset length does not match belief trajectory count: "
            f"{len(filtered_df)} vs {len(belief_trajs)}."
        )

    # 初始化每步正确次数和总次数列表（随遍历动态扩展）
    correct_counts: list[int] = []
    total_counts: list[int] = []

    # 根据 trial_id_column 选择按索引遍历或按 uid 查找
    if trial_id_column == "trial_uid":
        trial_lookup = filtered_df.set_index("trial_uid", drop=False)
        row_iter = []
        for trial_id in trial_ids:
            if int(trial_id) not in trial_lookup.index:
                raise KeyError(f"Trial uid {trial_id} was not found in the filtered clean dataset.")
            row_iter.append(trial_lookup.loc[int(trial_id)])
    else:
        row_iter = [row for _, row in filtered_df.iterrows()]

    # 遍历每个 trial，逐步比较预测与真实注视点
    for row, trial_id, belief_traj in zip(row_iter, trial_ids, belief_trajs, strict=True):
        fixation_seq = row["fixation_seq"] if isinstance(row, pd.Series) else row.fixation_seq
        fix_prob_seq = belief_traj["fix_prob_seq"]

        if len(fix_prob_seq) not in (max(0, len(fixation_seq) - 1), len(fixation_seq)):
            raise ValueError(
                f"Trial {trial_id} has inconsistent lengths: "
                f"len(fix_prob_seq)={len(fix_prob_seq)} vs len(fixation_seq)={len(fixation_seq)}."
            )

        if len(fix_prob_seq) == len(fixation_seq):
            true_next_fixations = fixation_seq
        else:
            true_next_fixations = fixation_seq[1:]

        for step_idx, (probs, true_next_node) in enumerate(
            zip(fix_prob_seq, true_next_fixations, strict=True)
        ):
            if step_idx >= len(total_counts):
                total_counts.append(0)
                correct_counts.append(0)

            probs_array = np.asarray(probs, dtype=np.float64)
            if probs_array.shape != (_NODE_COUNT,):
                raise ValueError(
                    f"Trial {trial_id} step {step_idx} probability shape must be (14,), "
                    f"got {probs_array.shape}."
                )

            # argmax + 1 得到预测的节点编号（1..14）
            predicted_node = int(np.argmax(probs_array)) + 1
            true_next_node = int(true_next_node)

            total_counts[step_idx] += 1
            if predicted_node == true_next_node:
                correct_counts[step_idx] += 1

    total_counts_array = np.asarray(total_counts, dtype=np.int64)
    correct_counts_array = np.asarray(correct_counts, dtype=np.int64)
    if total_counts_array.size == 0:
        raise ValueError("No exploration prediction steps were found in the belief payload.")

    accuracy = correct_counts_array / total_counts_array
    overall_correct = int(correct_counts_array.sum())
    overall_total = int(total_counts_array.sum())

    return {
        "step_index": np.arange(1, total_counts_array.size + 1, dtype=np.int64),
        "accuracy": accuracy,
        "correct_counts": correct_counts_array,
        "total_counts": total_counts_array,
        "overall_accuracy": float(overall_correct / overall_total),
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "random_accuracy": 1.0 / float(_NODE_COUNT),
    }


def compute_choice_accuracy_metrics(
    choice_payload: dict[str, Any],
    belief_payload: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, float]:
    """计算选择阶段的预测准确率。

    对每个 trial，根据最终信念 (mu_path, sigma_path) 和拟合的 choice 参数
    计算 8 条合法路径的选择概率，取概率最高者为预测路径，与真实 chosen_path 比较。
    """
    final_beliefs = belief_payload["final_beliefs"]
    trial_ids = belief_payload["trial_ids"]
    if len(final_beliefs) != len(trial_ids):
        raise ValueError("final_beliefs and trial_ids must have the same length.")

    metadata = belief_payload.get("metadata", {})
    trial_filter = str(metadata.get("trial_filter", "all"))
    trial_id_column = str(metadata.get("trial_id_column", "trial_uid"))
    filtered_df = _filter_dataframe(_ensure_trial_uid_column(df), trial_filter)

    if len(filtered_df) != len(final_beliefs):
        raise ValueError(
            "Filtered clean dataset length does not match final belief count: "
            f"{len(filtered_df)} vs {len(final_beliefs)}."
        )

    # 提取选择阶段参数，包括 beta_choice_v, beta_choice_u 和模型规格
    params = choice_payload["params"]
    beta_choice_v = float(params["beta_choice_v"])
    beta_choice_u = float(params["beta_choice_u"])
    choice_metadata = choice_payload.get("metadata", {})
    model_spec = normalize_model_spec(
        choice_metadata.get("model_spec", metadata.get("model_spec"))
    )
    choice_scaler = choice_payload.get("choice_scaler")
    if model_spec["normalization"] == "global_scaling" and choice_scaler is None:
        choice_scaler = _choice_scaler_from_final_beliefs(final_beliefs)
    path_to_index = {path: idx for idx, path in enumerate(_LEGAL_PATHS)}

    if trial_id_column == "trial_uid":
        trial_lookup = filtered_df.set_index("trial_uid", drop=False)
        rows = []
        for trial_id in trial_ids:
            if int(trial_id) not in trial_lookup.index:
                raise KeyError(f"Trial uid {trial_id} was not found in the filtered clean dataset.")
            rows.append(trial_lookup.loc[int(trial_id)])
    else:
        rows = [row for _, row in filtered_df.iterrows()]

    # 逐 trial 计算选择概率并统计正确预测次数
    correct = 0
    total = 0
    for row, final_belief in zip(rows, final_beliefs, strict=True):
        chosen_path = tuple(
            int(node) for node in (row["chosen_path"] if isinstance(row, pd.Series) else row.chosen_path)
        )
        if chosen_path not in path_to_index:
            raise ValueError(f"chosen_path {chosen_path} is not a legal path.")
        chosen_idx = path_to_index[chosen_path]
        probs = _choice_prob(
            np.asarray(final_belief["mu_path"], dtype=np.float64),
            np.asarray(final_belief["sigma_path"], dtype=np.float64),
            beta_choice_v,
            beta_choice_u,
            model_spec=model_spec,
            choice_scaler=choice_scaler,
        )
        pred_idx = int(np.argmax(probs))
        total += 1
        if pred_idx == chosen_idx:
            correct += 1

    if total <= 0:
        raise ValueError("No trials were available for choice accuracy computation.")

    return {
        "overall_accuracy": float(correct / total),
        "overall_correct": float(correct),
        "overall_total": float(total),
        "random_accuracy": 1.0 / float(_PATH_COUNT),
    }


def extract_behavioral_params(
    exploration_payload: dict[str, Any],
    choice_payload: dict[str, Any],
) -> dict[str, list[tuple[str, float]]]:
    """从探索和选择阶段的拟合结果中提取行为策略参数。

    探索阶段参数：beta_u, beta_v, beta_class1/2/3, beta_side, beta_switch, beta_d
    选择阶段参数：beta_choice_v, beta_choice_u
    返回按阶段分组的参数名-值对列表。
    """
    exploration_params = exploration_payload["params"]
    choice_params = choice_payload["params"]

    return {
        "exploration": [
            ("beta_u", float(exploration_params["beta_u"])),
            ("beta_v", float(exploration_params["beta_v"])),
            ("beta_class1", float(exploration_params.get("beta_class1", 0.0))),
            ("beta_class2", float(exploration_params.get("beta_class2", 0.0))),
            ("beta_class3", float(exploration_params.get("beta_class3", 0.0))),
            ("beta_side", float(exploration_params.get("beta_side", 0.0))),
            ("beta_switch", float(exploration_params.get("beta_switch", 0.0))),
            ("beta_d", float(exploration_params["beta_d"])),
        ],
        "choice": [
            ("beta_choice_v", float(choice_params["beta_choice_v"])),
            ("beta_choice_u", float(choice_params["beta_choice_u"])),
        ],
    }


def _format_param_label(name: str) -> str:
    """将内部参数名转换为 LaTeX 格式的轴标签，用于图表显示。"""
    label_map = {
        "beta_u": r"$\beta_u^{explore}$",
        "beta_choice_u": r"$\beta_u^{choice}$",
        "beta_v": r"$\beta_v^{explore}$",
        "beta_choice_v": r"$\beta_v^{choice}$",
        "beta_class1": r"$\beta_{class1}$",
        "beta_class2": r"$\beta_{class2}$",
        "beta_class3": r"$\beta_{class3}$",
        "beta_side": r"$\beta_{left}$",
        "beta_switch": r"$\beta_{switch}$",
        "beta_d": r"$\beta_d$",
    }
    return label_map.get(name, f"${name}$")


def _ordered_behavioral_params(behavioral_params: dict[str, list[tuple[str, float]]]) -> list[tuple[str, float, str]]:
    """将行为参数按固定顺序排列，每个元素为 (参数名, 值, 所属阶段)。"""
    exploration_dict = dict(behavioral_params["exploration"])
    choice_dict = dict(behavioral_params["choice"])
    ordered_names = [
        "beta_u",
        "beta_choice_u",
        "beta_v",
        "beta_choice_v",
        "beta_class1",
        "beta_class2",
        "beta_class3",
        "beta_side",
        "beta_switch",
        "beta_d",
    ]
    ordered: list[tuple[str, float, str]] = []
    for name in ordered_names:
        if name in exploration_dict:
            ordered.append((name, float(exploration_dict[name]), "exploration"))
        elif name in choice_dict:
            ordered.append((name, float(choice_dict[name]), "choice"))
    return ordered


def plot_model_summary(
    exploration_metrics: dict,
    choice_metrics: dict,
    behavioral_params: dict[str, list[tuple[str, float]]],
    output_path: str | Path,
    title: str,
) -> Path:
    """绘制模型摘要三合一图并保存为 PNG。

    子图布局（2 行 2 列，参数图跨整个右列）：
      - 左上：探索阶段逐步准确率折线图 + 使用 trial 数的柱状覆盖
      - 左下：选择阶段准确率柱状图（Random vs Model）
      - 右侧：行为策略参数水平条形图（探索参数蓝色，选择参数橙色）
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # 准备参数数据：顺序、名称、值、所属阶段、颜色
    ordered_params = _ordered_behavioral_params(behavioral_params)
    param_names = [_format_param_label(name) for name, _, _ in ordered_params]
    param_values = np.array([value for _, value, _ in ordered_params], dtype=np.float64)
    param_stage = [stage for _, _, stage in ordered_params]
    param_colors = [EXPLORE_COLOR if stage == "exploration" else CHOICE_COLOR for stage in param_stage]

    # 准备探索准确率数据
    step_index = np.asarray(exploration_metrics["step_index"], dtype=np.int64)
    step_accuracy = np.asarray(exploration_metrics["accuracy"], dtype=np.float64)
    step_total_counts = np.asarray(exploration_metrics.get("total_counts", []), dtype=np.int64)
    random_explore = float(exploration_metrics["random_accuracy"])
    overall_explore = float(exploration_metrics["overall_accuracy"])

    # 准备选择准确率数据
    choice_accuracy = float(choice_metrics["overall_accuracy"])
    random_choice = float(choice_metrics["random_accuracy"])

    # 创建图形与网格布局
    fig = plt.figure(figsize=(13.0, 6.4))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.15, 1.55],
        height_ratios=[1.0, 1.0],
        wspace=0.3,
        hspace=0.28,
    )
    ax_explore = fig.add_subplot(gs[0, 0])
    ax_choice = fig.add_subplot(gs[1, 0])
    ax_params = fig.add_subplot(gs[:, 1])

    # ---- 探索准确率子图 ----
    # 如果每步 trial 计数可用，则在右轴绘制柱状图表示使用量
    ax_explore_counts = None
    if step_total_counts.size == step_index.size and step_total_counts.size > 0:
        ax_explore_counts = ax_explore.twinx()
        ax_explore_counts.bar(
            step_index,
            step_total_counts,
            color=BASELINE_COLOR,
            alpha=0.22,
            width=0.55,
            label="Trials used",
            zorder=0,
        )
        ax_explore_counts.set_ylabel("Trials used", color=BASELINE_COLOR)
        ax_explore_counts.tick_params(axis="y", colors=BASELINE_COLOR)
        ax_explore_counts.spines["top"].set_visible(False)
        ax_explore_counts.spines["left"].set_visible(False)
        ax_explore_counts.spines["right"].set_color(BASELINE_COLOR)
        ax_explore_counts.set_ylim(0.0, max(1.0, float(step_total_counts.max()) * 1.15))

    # 模型准确率折线
    ax_explore.plot(
        step_index,
        step_accuracy,
        color=EXPLORE_COLOR,
        marker="o",
        linewidth=2.0,
        label="Model",
    )
    # 随机基线 (1/14)
    ax_explore.axhline(
        random_explore,
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1.4,
        label="Random (1/14)",
    )
    ax_explore.set_title("Exploration Accuracy")
    ax_explore.set_xlabel("Fixation step")
    ax_explore.set_ylabel("Accuracy")
    ax_explore.spines["top"].set_visible(False)
    ax_explore.spines["right"].set_visible(False)
    ax_explore.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_explore.set_axisbelow(True)
    ax_explore.legend(frameon=False, loc="upper right")
    # 显示整体准确率文本
    ax_explore.text(
        0.02,
        0.84,
        f"Overall = {overall_explore * 100:.2f}%",
        transform=ax_explore.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    # ---- 选择准确率子图 ----
    bars = ax_choice.bar(
        ["Random", "Model"],
        [random_choice, choice_accuracy],
        color=[BASELINE_COLOR, CHOICE_COLOR],
        width=0.6,
    )
    ax_choice.set_title("Choice Accuracy")
    ax_choice.set_ylabel("Accuracy")
    ax_choice.set_ylim(0.0, max(0.2, choice_accuracy * 1.25))
    ax_choice.spines["top"].set_visible(False)
    ax_choice.spines["right"].set_visible(False)
    ax_choice.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_choice.set_axisbelow(True)
    # 在每个柱上方显示百分比数值
    for bar, value in zip(bars, [random_choice, choice_accuracy], strict=True):
        ax_choice.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{value * 100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # ---- 行为策略参数子图 ----
    y_pos = np.arange(len(param_names))
    ax_params.axvline(0.0, color=BASELINE_COLOR, linestyle="--", linewidth=1.2)
    # 根据参数范围自动调整横轴边界
    x_min = float(np.min(param_values)) if param_values.size else 0.0
    x_max = float(np.max(param_values)) if param_values.size else 0.0
    x_span = max(x_max - x_min, 1.0)
    left_pad = max(0.28 * x_span, 0.45)
    right_pad = max(0.16 * x_span, 0.30)
    label_offset = max(0.04 * x_span, 0.14)
    # 逐参数绘制水平线、散点和数值标注
    for y_value, x_value, color in zip(y_pos, param_values, param_colors, strict=True):
        ax_params.hlines(y_value, 0.0, x_value, color=color, linewidth=2.2)
        ax_params.scatter(x_value, y_value, color=color, s=55, zorder=3)
        offset = label_offset if x_value >= 0.0 else -label_offset
        ha = "left" if x_value >= 0.0 else "right"
        ax_params.text(
            x_value + offset,
            y_value,
            f"{x_value:.2f}",
            ha=ha,
            va="center",
            fontsize=9,
        )
    ax_params.set_yticks(y_pos, labels=param_names)
    ax_params.invert_yaxis()          # 第一个参数显示在顶部
    ax_params.set_title("Behavioral Policy Parameters")
    ax_params.set_xlabel("Parameter value")
    ax_params.tick_params(axis="y", pad=10)
    ax_params.set_xlim(x_min - left_pad, x_max + right_pad)
    ax_params.spines["top"].set_visible(False)
    ax_params.spines["right"].set_visible(False)
    ax_params.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_params.set_axisbelow(True)
    # 图例：颜色区分探索/选择阶段
    ax_params.scatter([], [], color=EXPLORE_COLOR, label="Exploration")
    ax_params.scatter([], [], color=CHOICE_COLOR, label="Choice")
    ax_params.legend(frameon=False, loc="lower right")

    # 全局标题与布局调整，保存图片
    fig.suptitle(title, y=0.99)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.08, wspace=0.28, hspace=0.26)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return output


def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
    optimizer: str,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
) -> Path:
    """根据任务参数构建输出 PNG 文件的完整路径。"""
    model_spec = _model_spec(update_mode, normalization, biases, sigma_prior_mode, sigma_prior_value)
    return Path(figs_dir) / f"{fit_result_stem(file_prefix, optimizer, model_spec)}__model_summary.png"


def run_single_summary_task(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
    sigma_prior_mode: str,
    sigma_prior_value: float,
    title: str,
    output_path: str | Path,
) -> Path:
    """执行单个摘要图任务：加载数据与拟合结果，计算指标，生成图并返回保存路径。

    流程：
      1. 加载预处理数据
      2. 加载信念轨迹、选择参数、探索参数
      3. 计算探索步进准确率和选择准确率
      4. 提取行为参数
      5. 绘制并保存图片
    """
    data_path = _data_path_from_prefix(file_prefix)
    df = load_trial_dataframe(data_path)
    belief_path = _belief_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )
    choice_path = _choice_params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )
    exploration_path = _exploration_params_path_from_prefix(
        file_prefix,
        optimizer,
        output_dir,
        update_mode,
        normalization,
        biases,
        sigma_prior_mode,
        sigma_prior_value,
    )
    belief_payload = load_belief_payload(belief_path)
    exploration_metrics = compute_stepwise_top1_accuracy(belief_payload, df)
    choice_payload = load_choice_payload(choice_path)
    choice_metrics = compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    exploration_params_payload = _load_params_payload(exploration_path, "exploration")
    choice_params_payload = _load_params_payload(choice_path, "choice")
    behavioral_params = extract_behavioral_params(
        exploration_params_payload,
        choice_params_payload,
    )
    return plot_model_summary(
        exploration_metrics,
        choice_metrics,
        behavioral_params,
        output_path,
        title,
    )


def expand_tasks(
    file_prefixes: list[str],
    optimizer: str,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    sigma_prior_mode: str,
    sigma_prior_value: float | None,
    title: str,
    figs_dir: str | Path = FIGS_DIR,
) -> list[SummaryTask]:
    # 每个 task 对应一个"数据前缀 × 模型规格 × 偏置组合"的输出图。
    tasks: list[SummaryTask] = []
    for file_prefix in file_prefixes:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    base_spec = {
                        "update_mode": update_mode,
                        "normalization": normalization,
                        "enabled_biases": _parse_biases_text(biases),
                    }
                    for sigma_spec in expand_sigma_prior_model_specs(
                        base_spec,
                        sigma_prior_mode=sigma_prior_mode,
                        sigma_prior_value=sigma_prior_value,
                    ):
                        sigma_mode = str(sigma_spec["sigma_prior_mode"])
                        sigma_value = float(sigma_spec["sigma_prior_value"])
                        tasks.append(
                            SummaryTask(
                                file_prefix=file_prefix,
                                optimizer=optimizer,
                                output_dir=Path(output_dir),
                                update_mode=update_mode,
                                normalization=normalization,
                                biases=biases,
                                sigma_prior_mode=sigma_mode,
                                sigma_prior_value=sigma_value,
                                title=title,
                                output_path=_output_path_for_task(
                                    figs_dir,
                                    file_prefix,
                                    optimizer,
                                    update_mode,
                                    normalization,
                                    biases,
                                    sigma_mode,
                                    sigma_value,
                                ),
                            )
                        )
    return tasks


def task_output_exists(task: SummaryTask) -> bool:
    """检查任务输出图片是否已存在，用于跳过已有结果的增量生成。"""
    return task.output_path.exists()


def run_task(task: SummaryTask) -> TaskResult:
    """在并行进程中执行单个 SummaryTask，记录耗时并返回 TaskResult。"""
    start = time.perf_counter()
    _print_task_start(
        "plot-summary",
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output=task.output_path,
    )
    run_single_summary_task(
        file_prefix=task.file_prefix,
        optimizer=task.optimizer,
        output_dir=task.output_dir,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        title=task.title,
        output_path=task.output_path,
    )
    return TaskResult(
        file_prefix=task.file_prefix,
        update_mode=task.update_mode,
        normalization=task.normalization,
        biases=task.biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    """将所有任务的执行结果写入 CSV 汇总文件。"""
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file_prefix",
                "update_mode",
                "normalization",
                "biases",
                "sigma_prior_mode",
                "sigma_prior_value",
                "status",
                "elapsed_seconds",
                "output_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "file_prefix": result.file_prefix,
                    "update_mode": result.update_mode,
                    "normalization": result.normalization,
                    "biases": result.biases,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "status": result.status,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "output_path": str(result.output_path),
                }
            )
    return path


def run_grid(
    tasks: list[SummaryTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path | None,
) -> int:
    """并行或顺序执行一组任务，支持 dry-run、跳过已有输出和并行 worker 控制。

    执行流程：
      1. 遍历所有任务，对已有输出的任务标记为 skipped，dry-run 时仅打印路径
      2. 剩余任务通过 ProcessPoolExecutor 并行执行
      3. 结果按 (file_prefix, update_mode, normalization, biases, sigma_prior) 排序
      4. 写入 CSV 汇总
    """
    results: list[TaskResult] = []
    runnable: list[SummaryTask] = []
    for task in tasks:
        if skip_existing and task_output_exists(task):
            results.append(
                TaskResult(
                    file_prefix=task.file_prefix,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    output_path=task.output_path,
                    elapsed_seconds=0.0,
                    status="skipped",
                )
            )
            continue
        if dry_run:
            print(task.output_path)
            results.append(
                TaskResult(
                    file_prefix=task.file_prefix,
                    update_mode=task.update_mode,
                    normalization=task.normalization,
                    biases=task.biases,
                    sigma_prior_mode=task.sigma_prior_mode,
                    sigma_prior_value=task.sigma_prior_value,
                    output_path=task.output_path,
                    elapsed_seconds=0.0,
                    status="dry_run",
                )
            )
            continue
        runnable.append(task)

    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        # 多进程并行执行，每个任务独立运行 run_task
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())

    results.sort(
        key=lambda item: (
            item.file_prefix,
            item.update_mode,
            item.normalization,
            item.biases,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    if summary_path is not None:
        write_summary(results, summary_path)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 允许一次输入多个前缀和多个 model spec，输出则按 task 分开保存。
    """构建命令行参数解析器。支持多数据前缀、多模型规格、多偏置组合的批量扫描。"""
    parser = argparse.ArgumentParser(
        description="Plot exploration/choice accuracy and key behavioral parameters in one figure."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated file prefixes, e.g. Yaya_mask,eyeMovement_Yaya_20sessions,Xixi.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to outputs/figures/descriptive/<prefix>_model_summary.png.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de_lbfgsb",
        help="Optimizer suffix used to resolve fitted result files.(lbfgsb, de, de_lbfgsb, cmaes)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUBJECT_FIT_DIR,
        help="Flat directory that contains descriptive fit result joblib files.",
    )
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        default="single,init_sigma,separate",
        help="Comma-separated update modes.",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        default="raw,global_scaling,stepwise_zscore",
        help="Comma-separated normalization modes.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="side,switch,class",
        help="Bias spec. Use ';' to run multiple specs, e.g. 'side,switch,class;side;none'.",
    )
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="learn",
        help="Exploration sigma_prior handling: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=None,
        help="Fixed sigma_prior value used when --sigma-prior-mode includes fixed.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Model Summary",
        help="Figure title.",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    """主入口：解析参数，展开任务网格，执行单任务或并行批处理。"""
    parser = _build_parser()
    args = parser.parse_args()
    # 解析并校验所有参数
    try:
        file_prefixes = [_normalize_pipeline_prefix(item) for item in _parse_csv_values(args.file_prefixes, "file_prefix")]
        update_modes = _parse_choice_values(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = _parse_choice_values(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = _parse_bias_specs(args.biases)
        sigma_prior_mode = str(args.sigma_prior_mode).lower()
        if sigma_prior_mode not in {"learn", "fixed", "both"}:
            raise ValueError(
                "sigma_prior_mode must be one of ['learn', 'fixed', 'both'], "
                f"got {sigma_prior_mode!r}."
            )
        sigma_prior_value = None if args.sigma_prior is None else float(args.sigma_prior)
        if sigma_prior_mode in {"fixed", "both"} and sigma_prior_value is None:
            raise ValueError("--sigma-prior is required when sigma_prior_mode is fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))

    # 计算任务总数，单任务时走快速路径
    sigma_task_count = 2 if sigma_prior_mode == "both" else 1
    n_tasks = len(file_prefixes) * len(update_modes) * len(normalizations) * len(bias_specs) * sigma_task_count
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    tasks = expand_tasks(
        file_prefixes=file_prefixes,
        optimizer=args.optimizer,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        sigma_prior_mode=sigma_prior_mode,
        sigma_prior_value=sigma_prior_value,
        title=args.title,
    )
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_summary_task(
            file_prefix=task.file_prefix,
            optimizer=task.optimizer,
            output_dir=task.output_dir,
            update_mode=task.update_mode,
            normalization=task.normalization,
            biases=task.biases,
            sigma_prior_mode=task.sigma_prior_mode,
            sigma_prior_value=task.sigma_prior_value,
            title=task.title,
            output_path=output_path,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=args.summary_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
