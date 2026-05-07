# -*- coding: utf-8 -*-
# 3.paper_figures.py — 论文级统一绘图脚本
#
# 功能概述：
#   加载 Phase 4/6/3 的 joblib 输出，调用 model/plotting.py 的 7 个 plot_fig* 函数，
#   生成 F1-F7 共 7 张论文级可视化图，输出 PDF + PNG (DPI 300)。
#
# 使用方式：
#   python scripts/3.paper_figures.py --results-dir outputs/ --fit-path xxx.joblib --data-path data/Yaya_mask_clean.joblib
#   python scripts/3.paper_figures.py --results-dir outputs/ --figs 1,4,5 --format pdf
#
# 输出：
#   outputs/paper_figures/fig{N}_{descriptive}.pdf
#   outputs/paper_figures/fig{N}_{descriptive}.png

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

# 确保 model 包可被导入
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.plotting import (
    plot_fig1_exploration_length,
    plot_fig2_fixation_heatmap,
    plot_fig3_path_choice_bars,
    plot_fig4_sigma_trajectory,
    plot_fig5_voi_decay,
    plot_fig6_cost_efficiency,
    plot_fig7_implicit_cost,
)
from model.plot_style import setup_paper_style

# 图表描述性文件名后缀
FIG_DESCRIPTIONS: dict[int, str] = {
    1: "exploration_length",
    2: "fixation_heatmap",
    3: "path_choice",
    4: "sigma_trajectory",
    5: "voi_decay",
    6: "cost_efficiency",
    7: "implicit_cost",
}


# ═══════════════════════════════════════════════════════════════════════
# 1. 数据扫描与加载
# ═══════════════════════════════════════════════════════════════════════

def _scan_results_dir(results_dir: Path) -> dict[str, list[Path]]:
    """扫描 results_dir，按文件名模式识别数据来源（D-06）。

    匹配规则:
        - comparison_* → Phase 4（VOI agent 对比分析）
        - *_comparison.joblib → Phase 6（行为分布对比）
        - cost_sweep_* → Phase 3（成本扫描）

    参数:
        results_dir: Path — 结果目录

    返回:
        dict — 键 "phase4"/"phase6"/"phase3"，值为匹配文件路径列表
    """
    if not results_dir.exists():
        return {"phase4": [], "phase6": [], "phase3": []}

    all_files = list(results_dir.glob("*.joblib"))

    phase4_files: list[Path] = []
    phase6_files: list[Path] = []
    phase3_files: list[Path] = []

    for f in all_files:
        name = f.name
        # Phase 4: comparison_{dataset}_{timestamp}.joblib
        if name.startswith("comparison_"):
            phase4_files.append(f)
        # Phase 6: {subject}_{spec}_comparison.joblib
        elif name.endswith("_comparison.joblib"):
            phase6_files.append(f)
        # Phase 3: cost_sweep_depth{d}_{dataset}_{timestamp}.joblib
        elif name.startswith("cost_sweep_"):
            phase3_files.append(f)

    return {
        "phase4": sorted(phase4_files),
        "phase6": sorted(phase6_files),
        "phase3": sorted(phase3_files),
    }


def _load_phase4_data(path: Path) -> dict:
    """加载 Phase 4 对比分析 joblib 输出。

    提取键:
        - uncertainty_trajectories → F4 数据
        - efficiency_metrics → F5 数据
        - raw_results.voi_results → F4/F5/F7 数据
        - raw_results.monkey_results → F4/F5 数据
        - metadata.implicit_cost_result → F6/F7 数据
        - bias_decomposition → F5 补充

    参数:
        path: Path — Phase 4 输出 joblib 文件路径

    返回:
        dict — 加载的原始数据
    """
    if not path.exists():
        print(f"警告: Phase 4 文件不存在: {path}")
        return {}

    data = joblib.load(path)
    print(f"  加载 Phase 4 数据: {path.name}")
    return data


def _load_phase6_data(path: Path) -> dict:
    """加载 Phase 6 行为对比 joblib 输出。

    提取键:
        - exploration → F1 数据 (ecdf_x, sim_ecdf, data_ecdf, ks_stat, ks_pvalue)
        - fixation → F2 数据 (sim_freq_matrix, data_freq_matrix, cramers_v)
        - path_choice → F3 数据 (sim_path_freq, data_path_freq, chi2_stat, chi2_pvalue)

    参数:
        path: Path — Phase 6 输出 joblib 文件路径

    返回:
        dict — 加载的原始数据
    """
    if not path.exists():
        print(f"警告: Phase 6 文件不存在: {path}")
        return {}

    data = joblib.load(path)
    print(f"  加载 Phase 6 数据: {path.name}")
    return data


def _load_cost_sweep_data(path: Path) -> dict:
    """加载 Phase 3 成本扫描 joblib 输出。

    提取键:
        - costs → F6 x 轴
        - results_by_cost → F6 数据 (avg_steps, path_accuracy)

    参数:
        path: Path — Phase 3 输出 joblib 文件路径

    返回:
        dict — 加载的原始数据
    """
    if not path.exists():
        print(f"警告: Phase 3 文件不存在: {path}")
        return {}

    data = joblib.load(path)
    print(f"  加载 Phase 3 数据: {path.name}")
    return data


# ═══════════════════════════════════════════════════════════════════════
# 2. 图表数据准备函数
# ═══════════════════════════════════════════════════════════════════════

def _prepare_fig1_data(phase6: dict, phase4: dict | None = None) -> dict:
    """准备 F1 数据：探索长度分布。

    从 Phase 6 提取 ECDF 数据 + KS 统计量。
    从 Phase 4 提取 VOI agent 步数分布（动态计算 voi_ecdf）。

    参数:
        phase6: dict — Phase 6 输出数据
        phase4: dict | None — Phase 4 输出数据（可选）

    返回:
        dict — plot_fig1_exploration_length 的关键字参数
    """
    exploration = phase6.get("exploration", {})

    kwargs: dict[str, Any] = {
        "ecdf_x": exploration.get("ecdf_x", None),
        "sim_ecdf": exploration.get("sim_ecdf", None),
        "data_ecdf": exploration.get("data_ecdf", None),
        "ks_stat": exploration.get("ks_stat", None),
        "ks_pvalue": exploration.get("ks_pvalue", None),
    }

    # VOI agent ECDF 补丁: 从 Phase 4 voi_results 提取步数分布
    if phase4 is not None:
        voi_ecdf = _compute_voi_ecdf_from_phase4(phase4, exploration)
        kwargs["voi_ecdf"] = voi_ecdf

    return kwargs


def _compute_voi_ecdf_from_phase4(phase4: dict, exploration: dict) -> np.ndarray | None:
    """从 Phase 4 的 voi_results 计算 VOI agent 的 ECDF。

    提取每个 VOI 仿真结果的 fixation_seq 长度作为步数分布，
    在 Phase 6 的 ecdf_x 网格上计算 ECDF。

    参数:
        phase4: dict — Phase 4 输出数据
        exploration: dict — Phase 6 的 exploration 结果（含 ecdf_x）

    返回:
        ndarray | None — VOI agent ECDF 值（在 ecdf_x 上），或 None
    """
    raw_results = phase4.get("raw_results", {})
    voi_results = raw_results.get("voi_results", [])

    if not voi_results or "ecdf_x" not in exploration:
        return None

    # 提取步数
    voi_steps = [len(r["fixation_seq"]) for r in voi_results if "fixation_seq" in r]
    if not voi_steps:
        return None

    ecdf_x = exploration["ecdf_x"]
    voi_steps_arr = np.asarray(voi_steps, dtype=np.float64)

    # 计算 ECDF
    sorted_steps = np.sort(voi_steps_arr)
    counts = np.searchsorted(sorted_steps, ecdf_x, side="right")
    voi_ecdf = counts.astype(np.float64) / len(voi_steps_arr)

    return voi_ecdf


def _prepare_fig2_data(phase6: dict) -> dict:
    """准备 F2 数据：注视概率热图。

    参数:
        phase6: dict — Phase 6 输出数据

    返回:
        dict — plot_fig2_fixation_heatmap 的关键字参数
    """
    fixation = phase6.get("fixation", {})
    return {
        "sim_freq_matrix": fixation.get("sim_freq_matrix", None),
        "data_freq_matrix": fixation.get("data_freq_matrix", None),
        "cramers_v": fixation.get("cramers_v", None),
    }


def _prepare_fig3_data(phase6: dict, phase4: dict | None = None) -> dict:
    """准备 F3 数据：路径选择频率柱状图。

    参数:
        phase6: dict — Phase 6 输出数据
        phase4: dict | None — Phase 4 输出数据（可选）

    返回:
        dict — plot_fig3_path_choice_bars 的关键字参数
    """
    path_choice = phase6.get("path_choice", {})

    kwargs: dict[str, Any] = {
        "sim_path_freq": path_choice.get("sim_path_freq", None),
        "data_path_freq": path_choice.get("data_path_freq", None),
        "chi2_stat": path_choice.get("chi2_stat", None),
        "chi2_pvalue": path_choice.get("chi2_pvalue", None),
    }

    # VOI agent 路径频率（从 Phase 4 的 path_accuracy 中提取）
    if phase4 is not None:
        path_accuracy = phase4.get("path_accuracy", {})
        voi_path_dist = path_accuracy.get("voi_path_distribution", None)
        if voi_path_dist is not None:
            # voi_path_distribution 的键可能是 tuple，需要转为频率
            total = sum(voi_path_dist.values()) if voi_path_dist else 0
            if total > 0:
                kwargs["voi_path_freq"] = {k: v / total for k, v in voi_path_dist.items()}
            else:
                kwargs["voi_path_freq"] = voi_path_dist

    return kwargs


def _prepare_fig4_data(phase4: dict) -> dict:
    """准备 F4 数据：Uncertainty 轨迹对比。

    参数:
        phase4: dict — Phase 4 输出数据

    返回:
        dict — plot_fig4_sigma_trajectory 的关键字参数
    """
    uncertainty = phase4.get("uncertainty_trajectories", {})

    return {
        "voi_mean": uncertainty.get("voi_mean", None),
        "voi_sem": uncertainty.get("voi_sem", None),
        "monkey_mean": uncertainty.get("monkey_mean", None),
        "monkey_sem": uncertainty.get("monkey_sem", None),
    }


def _prepare_fig5_data(phase4: dict) -> dict:
    """准备 F5 数据：VOI 衰减曲线。

    从 Phase 4 的 voi_results 提取 voi_seq（每步的 VOI 值序列），
    计算每步 max VOI 的均值。

    参数:
        phase4: dict — Phase 4 输出数据

    返回:
        dict — plot_fig5_voi_decay 的关键字参数
    """
    raw_results = phase4.get("raw_results", {})
    voi_results = raw_results.get("voi_results", [])

    if not voi_results:
        return {"voi_seq_mean": None}

    # 计算每步 max VOI 的均值
    # voi_seq 是 list[ndarray(14,)]，每个元素是 14 个节点的 VOI 值
    # 步数 = len(voi_seq)，其中 voi_seq[0] 是初始状态
    max_steps_across_trials = max(len(r.get("voi_seq", [])) for r in voi_results)

    voi_max_per_step: list[list[float]] = [[] for _ in range(max_steps_across_trials)]
    monkey_voi_per_step: list[list[float]] = [[] for _ in range(max_steps_across_trials)]

    for r in voi_results:
        voi_seq = r.get("voi_seq", [])
        for t, voi_vals in enumerate(voi_seq):
            if t < max_steps_across_trials:
                voi_arr = np.asarray(voi_vals, dtype=np.float64)
                if voi_arr.size > 0:
                    voi_max_per_step[t].append(float(np.max(voi_arr)))

    # 计算均值
    voi_seq_mean = np.array([
        float(np.mean(vals)) if vals else 0.0
        for vals in voi_max_per_step
    ])

    # implicit_cost → cost_per_fixation 标注
    metadata = phase4.get("metadata", {})
    implicit_cost_result = metadata.get("implicit_cost_result", {})
    cost_per_fixation = implicit_cost_result.get("implicit_cost", None)

    return {
        "voi_seq_mean": voi_seq_mean,
        "cost_per_fixation": cost_per_fixation,
    }


def _prepare_fig6_data(phase4: dict, cost_sweep: dict | None = None) -> dict:
    """准备 F6 数据：效率-成本权衡曲线。

    优先从 cost_sweep（Phase 3）获取完整数据，
    否则从 Phase 4 的隐含成本搜索步提取。

    参数:
        phase4: dict — Phase 4 输出数据
        cost_sweep: dict | None — Phase 3 输出数据（可选）

    返回:
        dict — plot_fig6_cost_efficiency 的关键字参数
    """
    if cost_sweep is not None:
        costs = cost_sweep.get("costs", [])
        results_by_cost = cost_sweep.get("results_by_cost", {})

        avg_steps_list = []
        path_accuracy_list = []
        for cost in costs:
            cost_key = str(cost)
            result = results_by_cost.get(cost_key, {})
            avg_steps_list.append(result.get("avg_steps", 0.0))
            path_accuracy_list.append(result.get("path_accuracy", 0.0))

        kwargs: dict[str, Any] = {
            "costs": costs,
            "avg_steps_list": avg_steps_list,
            "path_accuracy_list": path_accuracy_list,
        }
    else:
        # 无 cost sweep 数据，从 Phase 4 的二分搜索历史构造
        metadata = phase4.get("metadata", {})
        implicit_cost_result = metadata.get("implicit_cost_result", {})
        cost_history = implicit_cost_result.get("cost_history", [])
        steps_history = implicit_cost_result.get("steps_history", [])

        # 二分搜索的点太少，不足以画曲线
        # 退化为仅标注 implicit_cost 点
        kwargs = {
            "costs": cost_history if len(cost_history) > 2 else None,
            "avg_steps_list": steps_history if len(steps_history) > 2 else None,
            "path_accuracy_list": None,
        }

    # implicit_cost 和 monkey_avg_steps
    metadata = phase4.get("metadata", {})
    implicit_cost_result = metadata.get("implicit_cost_result", {})
    kwargs["implicit_cost"] = implicit_cost_result.get("implicit_cost", None)

    data_summary = phase4.get("data_summary", {})
    kwargs["monkey_avg_steps"] = data_summary.get("avg_steps_data", None)

    return kwargs


def _prepare_fig7_data(phase4: dict) -> dict:
    """准备 F7 数据：隐含探索成本。

    参数:
        phase4: dict — Phase 4 输出数据

    返回:
        dict — plot_fig7_implicit_cost 的关键字参数
    """
    metadata = phase4.get("metadata", {})
    implicit_cost_result = metadata.get("implicit_cost_result", {})

    # VOI agent 步数分布
    raw_results = phase4.get("raw_results", {})
    voi_results = raw_results.get("voi_results", [])
    voi_steps = np.array([len(r["fixation_seq"]) for r in voi_results]) if voi_results else None

    # 猴子模型步数分布
    monkey_results = raw_results.get("monkey_results", [])
    monkey_steps = np.array([len(r["fixation_seq"]) for r in monkey_results]) if monkey_results else None

    return {
        "implicit_cost": implicit_cost_result.get("implicit_cost", None),
        "cost_history": implicit_cost_result.get("cost_history", None),
        "steps_history": implicit_cost_result.get("steps_history", None),
        "avg_steps_target": implicit_cost_result.get("avg_steps_target", None),
        "voi_steps_dist": voi_steps,
        "monkey_steps_dist": monkey_steps,
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. 图表保存
# ═══════════════════════════════════════════════════════════════════════

def _save_figure(
    fig: Any,
    fig_num: int,
    output_dir: Path,
    fmt: str = "both",
) -> list[Path]:
    """保存图表为 PDF 和/或 PNG。

    文件名格式: fig{N}_{descriptive}.pdf / fig{N}_{descriptive}.png
    DPI=300, bbox_inches='tight'。

    参数:
        fig: Figure — matplotlib Figure 对象
        fig_num: int — 图号 (1-7)
        output_dir: Path — 输出目录
        fmt: str — 输出格式 "pdf"/"png"/"both"

    返回:
        list[Path] — 保存的文件路径列表
    """
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    desc = FIG_DESCRIPTIONS.get(fig_num, f"fig{fig_num}")
    base_name = f"fig{fig_num}_{desc}"

    saved: list[Path] = []

    if fmt in ("pdf", "both"):
        pdf_path = output_dir / f"{base_name}.pdf"
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight", format="pdf")
        saved.append(pdf_path)

    if fmt in ("png", "both"):
        png_path = output_dir / f"{base_name}.png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight", format="png")
        saved.append(png_path)

    plt.close(fig)
    return saved


# ═══════════════════════════════════════════════════════════════════════
# 4. CLI 参数解析
# ═══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器（D-04/D-05）。"""
    parser = argparse.ArgumentParser(
        description="论文级统一绘图脚本: 从 Phase 3/4/6 输出生成 F1-F7",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="outputs",
        help="统一数据目录，自动扫描 Phase 4/6/3 的 joblib 文件（D-04）",
    )
    parser.add_argument(
        "--fit-path",
        type=str,
        default=None,
        help="拟合结果路径（获取参数和 model_spec）",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="真实数据路径（data/*_clean.joblib）",
    )
    parser.add_argument(
        "--comparison-path",
        type=str,
        default=None,
        help="Phase 4 对比结果 joblib（如不指定则从 --results-dir 搜索 comparison_*.joblib）",
    )
    parser.add_argument(
        "--behavior-path",
        type=str,
        default=None,
        help="Phase 6 行为对比结果 joblib（如不指定则从 --results-dir 搜索 *_comparison.joblib）",
    )
    parser.add_argument(
        "--cost-sweep-path",
        type=str,
        default=None,
        help="Phase 3 cost sweep 结果 joblib（如不指定则从 --results-dir 搜索 cost_sweep_*.joblib）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/paper_figures",
        help="图表输出目录，默认 outputs/paper_figures",
    )
    parser.add_argument(
        "--figs",
        type=str,
        default="1,2,3,4,5,6,7",
        help="要生成的图号列表，默认 1,2,3,4,5,6,7",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="both",
        choices=("pdf", "png", "both"),
        help="输出格式 pdf/png/both，默认 both",
    )
    return parser


# ═══════════════════════════════════════════════════════════════════════
# 5. 主流程
# ═══════════════════════════════════════════════════════════════════════

def run_paper_figures(args: argparse.Namespace) -> list[Path]:
    """执行论文级统一绘图主流程。

    流程:
        1. 扫描 --results-dir 或使用显式路径加载数据
        2. 对每个指定图号准备数据并调用绘图函数
        3. 保存图表为 PDF + PNG
        4. 打印汇总

    参数:
        args: argparse.Namespace — CLI 参数

    返回:
        list[Path] — 所有成功保存的文件路径
    """
    import matplotlib.pyplot as plt
    plt.switch_backend("agg")  # 确保非交互后端

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    # ── 1. 加载数据 ──
    print("扫描结果目录...")

    # 显式路径优先
    phase4_path = Path(args.comparison_path) if args.comparison_path else None
    phase6_path = Path(args.behavior_path) if args.behavior_path else None
    cost_sweep_path = Path(args.cost_sweep_path) if args.cost_sweep_path else None

    # 自动扫描
    scanned = _scan_results_dir(results_dir)

    if phase4_path is None and scanned["phase4"]:
        phase4_path = scanned["phase4"][-1]  # 取最新的
        print(f"  自动选择 Phase 4 文件: {phase4_path.name}")

    if phase6_path is None and scanned["phase6"]:
        phase6_path = scanned["phase6"][-1]
        print(f"  自动选择 Phase 6 文件: {phase6_path.name}")

    if cost_sweep_path is None and scanned["phase3"]:
        cost_sweep_path = scanned["phase3"][-1]
        print(f"  自动选择 Phase 3 文件: {cost_sweep_path.name}")

    # 加载数据
    phase4_data: dict = {}
    phase6_data: dict = {}
    cost_sweep_data: dict = {}

    if phase4_path is not None:
        phase4_data = _load_phase4_data(phase4_path)
    else:
        print("  警告: 未找到 Phase 4 数据 — F4/F5/F6/F7 将跳过")

    if phase6_path is not None:
        phase6_data = _load_phase6_data(phase6_path)
    else:
        print("  警告: 未找到 Phase 6 数据 — F1/F2/F3 将跳过")

    if cost_sweep_path is not None:
        cost_sweep_data = _load_cost_sweep_data(cost_sweep_path)
    else:
        print("  警告: 未找到 Phase 3 数据 — F6 可能缺少完整 cost sweep 曲线")

    # ── 2. 生成图表 ──
    fig_nums = [int(f.strip()) for f in args.figs.split(",") if f.strip().isdigit()]
    all_saved: list[Path] = []
    success_figs: list[int] = []
    skipped_figs: list[int] = []

    # 绘图函数调度表
    plot_dispatch: dict[int, tuple[Any, Any]] = {
        1: (plot_fig1_exploration_length, _prepare_fig1_data),
        2: (plot_fig2_fixation_heatmap, _prepare_fig2_data),
        3: (plot_fig3_path_choice_bars, _prepare_fig3_data),
        4: (plot_fig4_sigma_trajectory, _prepare_fig4_data),
        5: (plot_fig5_voi_decay, _prepare_fig5_data),
        6: (plot_fig6_cost_efficiency, _prepare_fig6_data),
        7: (plot_fig7_implicit_cost, _prepare_fig7_data),
    }

    for fig_num in fig_nums:
        print(f"  生成 F{fig_num}...")
        try:
            if fig_num not in plot_dispatch:
                print(f"    跳过: 未知图号 {fig_num}")
                skipped_figs.append(fig_num)
                continue

            plot_func, prepare_func = plot_dispatch[fig_num]

            # 按图号准备数据
            if fig_num in (1, 2, 3):
                # F1/F2/F3 主要依赖 Phase 6，F1/F3 也用 Phase 4
                if fig_num == 1:
                    kwargs = prepare_func(phase6_data, phase4_data if phase4_data else None)
                elif fig_num == 2:
                    kwargs = prepare_func(phase6_data)
                else:  # fig_num == 3
                    kwargs = prepare_func(phase6_data, phase4_data if phase4_data else None)
            elif fig_num in (4, 5):
                # F4/F5 主要依赖 Phase 4
                if not phase4_data:
                    print(f"    跳过 F{fig_num}: 缺少 Phase 4 数据")
                    skipped_figs.append(fig_num)
                    continue
                kwargs = prepare_func(phase4_data)
            elif fig_num == 6:
                # F6 依赖 Phase 4 + Phase 3
                if not phase4_data:
                    print(f"    跳过 F{fig_num}: 缺少 Phase 4 数据")
                    skipped_figs.append(fig_num)
                    continue
                kwargs = prepare_func(phase4_data, cost_sweep_data if cost_sweep_data else None)
            elif fig_num == 7:
                # F7 依赖 Phase 4
                if not phase4_data:
                    print(f"    跳过 F{fig_num}: 缺少 Phase 4 数据")
                    skipped_figs.append(fig_num)
                    continue
                kwargs = prepare_func(phase4_data)
            else:
                skipped_figs.append(fig_num)
                continue

            # 过滤 None 值参数（plot_fig* 函数有默认值处理）
            kwargs = {k: v for k, v in kwargs.items() if v is not None}

            # 调用绘图函数
            fig = plot_func(**kwargs)

            # 保存
            saved = _save_figure(fig, fig_num, output_dir, args.format)
            all_saved.extend(saved)
            success_figs.append(fig_num)

            for p in saved:
                print(f"    保存: {p}")

        except Exception as exc:
            print(f"    警告: F{fig_num} 生成失败 — {exc}")
            skipped_figs.append(fig_num)

    # ── 3. 打印汇总 ──
    print(f"{'=' * 50}")
    print(f"  论文图生成汇总")
    print(f"{'=' * 50}")
    print(f"  成功: {len(success_figs)} 张图 (F{', F'.join(str(n) for n in success_figs) if success_figs else '无'})")
    if skipped_figs:
        print(f"  跳过: {len(skipped_figs)} 张图 (F{', F'.join(str(n) for n in skipped_figs)})")
    print(f"  文件:")
    for p in all_saved:
        print(f"    {p}")
    print(f"{'=' * 50}")

    return all_saved


def main() -> int:
    """脚本入口。"""
    parser = build_parser()
    args = parser.parse_args()
    run_paper_figures(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
