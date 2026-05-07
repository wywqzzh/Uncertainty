# -*- coding: utf-8 -*-
# plotting.py — 论文级可视化绘图辅助函数
#
# 本模块实现 7 个 plot_fig{N} 函数，每个返回 matplotlib.figure.Figure。
# 所有函数遵循统一风格（D-03）：
#   - 入口调用 setup_paper_style()
#   - 参数均有类型标注
#   - 返回 Figure 对象（不 savefig，由脚本层控制保存）
#   - 处理 None/空数组输入（返回标注 "N/A" 的空图）
#
# 图表清单（D-07）：
#   F1: 探索长度分布（直方图 + ECDF）
#   F2: 注视概率热图（仿真 / 数据 / 差异）
#   F3: 路径选择频率柱状图
#   F4: Uncertainty 轨迹对比（σ 均值 ± SEM）
#   F5: VOI 衰减曲线（最优 vs 猴子每步最大 VOI）
#   F6: 效率-成本权衡曲线
#   F7: 隐含探索成本（二分搜索收敛 + 步数分布）

from __future__ import annotations

import numpy as np

import matplotlib
matplotlib.use("agg")  # 非交互后端，防止弹窗
import matplotlib.pyplot as plt
import matplotlib.figure as mfig

from .plot_style import (
    ALPHA_BAR,
    ALPHA_FILL,
    COLOR_DATA,
    COLOR_MODEL,
    COLOR_MODEL_LIGHT,
    COLOR_OPTIMAL,
    COLOR_OPTIMAL_LIGHT,
    DOUBLE_COL_WIDTH,
    SINGLE_COL_WIDTH,
    setup_paper_style,
)


# ═══════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════

def _apply_axis_style(ax: matplotlib.axes.Axes, xlabel: str, ylabel: str) -> None:
    """统一轴样式：设置标签、去除顶部和右侧轴线。

    参数:
        ax: matplotlib.axes.Axes — 目标轴
        xlabel: str — x 轴标签
        ylabel: str — y 轴标签
    """
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _add_stat_annotation(
    ax: matplotlib.axes.Axes,
    text: str,
    x: float = 0.65,
    y: float = 0.15,
) -> None:
    """在轴上添加统计标注框。

    参数:
        ax: matplotlib.axes.Axes — 目标轴
        text: str — 标注文本
        x: float — x 位置（轴坐标 0-1），默认 0.65
        y: float — y 位置（轴坐标 0-1），默认 0.15
    """
    ax.text(
        x, y, text,
        transform=ax.transAxes,
        fontsize=7,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8),
    )


def _empty_figure(label: str = "N/A") -> mfig.Figure:
    """创建标注 N/A 的空图，用于数据缺失时。

    参数:
        label: str — 空图中心显示的文字

    返回:
        Figure — 空白图对象
    """
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.0))
    ax.text(0.5, 0.5, label, transform=ax.transAxes,
            ha="center", va="center", fontsize=12, color="gray")
    ax.set_axis_off()
    return fig


def _is_empty_array(arr: np.ndarray | None) -> bool:
    """判断数组是否为空或 None。

    参数:
        arr: ndarray | None — 待检查数组

    返回:
        bool — True 表示为空/None
    """
    return arr is None or len(arr) == 0


# ═══════════════════════════════════════════════════════════════════════
# F1: 探索长度分布
# ═══════════════════════════════════════════════════════════════════════

def plot_fig1_exploration_length(
    ecdf_x: np.ndarray | None,
    sim_ecdf: np.ndarray | None,
    data_ecdf: np.ndarray | None,
    voi_ecdf: np.ndarray | None = None,
    ks_stat: float | None = None,
    ks_pvalue: float | None = None,
) -> mfig.Figure:
    """F1: 探索长度分布（双栏宽，左子图直方图 + 右子图 ECDF）。

    左子图: 步数直方图（data + model + optimal 三组堆叠）
    右子图: ECDF 对比
    颜色: data=黑实线, model=蓝实线, optimal=红虚线

    参数:
        ecdf_x: ndarray — 共享 x 网格（探索步数）
        sim_ecdf: ndarray — 仿真 ECDF 值
        data_ecdf: ndarray — 真实数据 ECDF 值
        voi_ecdf: ndarray | None — VOI agent ECDF 值（可选）
        ks_stat: float | None — KS 统计量（可选）
        ks_pvalue: float | None — KS p 值（可选）

    返回:
        Figure — 双栏宽图对象
    """
    setup_paper_style()

    # 数据缺失时返回空图
    if _is_empty_array(ecdf_x) or _is_empty_array(sim_ecdf) or _is_empty_array(data_ecdf):
        return _empty_figure("F1: Exploration Length — Data unavailable")

    fig, (ax_hist, ax_ecdf) = plt.subplots(
        1, 2,
        figsize=(DOUBLE_COL_WIDTH, 2.5),
        gridspec_kw={"width_ratios": [1, 1]},
    )

    # ── 左子图: 直方图 ──
    # 用 ecdf_x 差分近似分布（因为原始步数数据不一定传入）
    # 这里用 ECDF 差分画阶梯直方图近似
    if len(ecdf_x) > 1:
        bin_edges = np.arange(int(ecdf_x[0]), int(ecdf_x[-1]) + 2) - 0.5
        # 简单的阶梯线表示分布密度的近似
        # data 分布
        ax_hist.step(ecdf_x, np.diff(np.concatenate([[0], data_ecdf]), prepend=0),
                     where="mid", color=COLOR_DATA, linewidth=1.0, label="Data", alpha=0.8)
        # model 分布
        ax_hist.step(ecdf_x, np.diff(np.concatenate([[0], sim_ecdf]), prepend=0),
                     where="mid", color=COLOR_MODEL, linewidth=1.0, label="Model", alpha=0.8)
        # voi 分布（可选）
        if not _is_empty_array(voi_ecdf):
            ax_hist.step(ecdf_x, np.diff(np.concatenate([[0], voi_ecdf]), prepend=0),
                         where="mid", color=COLOR_OPTIMAL, linewidth=1.0,
                         linestyle="--", label="Optimal", alpha=0.8)

    _apply_axis_style(ax_hist, "Exploration Steps", "Probability Mass")
    ax_hist.legend(loc="upper right", fontsize=6)

    # ── 右子图: ECDF 对比 ──
    ax_ecdf.step(ecdf_x, data_ecdf, where="post",
                 color=COLOR_DATA, linewidth=1.0, label="Data")
    ax_ecdf.step(ecdf_x, sim_ecdf, where="post",
                 color=COLOR_MODEL, linewidth=1.0, label="Model")
    if not _is_empty_array(voi_ecdf):
        ax_ecdf.step(ecdf_x, voi_ecdf, where="post",
                     color=COLOR_OPTIMAL, linewidth=1.0,
                     linestyle="--", label="Optimal")

    ax_ecdf.set_ylim(0, 1.05)
    _apply_axis_style(ax_ecdf, "Exploration Steps", "Cumulative Probability")

    # KS 统计标注
    if ks_stat is not None and ks_pvalue is not None:
        _add_stat_annotation(ax_ecdf, f"KS={ks_stat:.3f}, p={ks_pvalue:.4f}")

    ax_ecdf.legend(loc="upper left", fontsize=6)

    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
# F2: 注视概率热图
# ═══════════════════════════════════════════════════════════════════════

def plot_fig2_fixation_heatmap(
    sim_freq_matrix: np.ndarray | None,
    data_freq_matrix: np.ndarray | None,
    max_steps: int = 20,
    cramers_v: float | None = None,
) -> mfig.Figure:
    """F2: 注视概率分布（14节点 × 步数 热图，三子图横排）。

    子图: 仿真 / 数据 / 差异热图（RdBu_r diverging colormap）

    参数:
        sim_freq_matrix: ndarray(14, max_steps) | None — 仿真注视频率矩阵
        data_freq_matrix: ndarray(14, max_steps) | None — 真实数据注视频率矩阵
        max_steps: int — 截断步数上限，默认 20
        cramers_v: float | None — Cramér's V 效果量（可选）

    返回:
        Figure — 双栏宽图对象
    """
    setup_paper_style()

    if _is_empty_array(sim_freq_matrix) or _is_empty_array(data_freq_matrix):
        return _empty_figure("F2: Fixation Heatmap — Data unavailable")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(DOUBLE_COL_WIDTH, 3.5),
        gridspec_kw={"width_ratios": [1, 1, 1]},
    )

    # 截断到 max_steps 列
    sim_mat = np.asarray(sim_freq_matrix, dtype=np.float64)[:, :max_steps]
    data_mat = np.asarray(data_freq_matrix, dtype=np.float64)[:, :max_steps]

    # 确保 shape 一致: 14 × max_steps
    if sim_mat.shape[0] < 14:
        pad = np.zeros((14 - sim_mat.shape[0], sim_mat.shape[1]))
        sim_mat = np.vstack([sim_mat, pad])
    if data_mat.shape[0] < 14:
        pad = np.zeros((14 - data_mat.shape[0], data_mat.shape[1]))
        data_mat = np.vstack([data_mat, pad])

    vmin, vmax = 0.0, max(float(np.max(sim_mat)), float(np.max(data_mat)), 0.01)

    # 仿真热图
    im0 = axes[0].imshow(sim_mat, aspect="auto", cmap="YlOrRd", vmin=vmin, vmax=vmax)
    axes[0].set_ylabel("Node (1-14)")
    axes[0].set_yticks(range(14))
    axes[0].set_yticklabels([str(i + 1) for i in range(14)], fontsize=6)
    axes[0].set_xlabel("Step")
    axes[0].set_title("Model", fontsize=9)
    plt.colorbar(im0, ax=axes[0], shrink=0.7)

    # 数据热图
    im1 = axes[1].imshow(data_mat, aspect="auto", cmap="YlOrRd", vmin=vmin, vmax=vmax)
    axes[1].set_ylabel("Node (1-14)")
    axes[1].set_yticks(range(14))
    axes[1].set_yticklabels([str(i + 1) for i in range(14)], fontsize=6)
    axes[1].set_xlabel("Step")
    axes[1].set_title("Data", fontsize=9)
    plt.colorbar(im1, ax=axes[1], shrink=0.7)

    # 差异热图 (RdBu_r: 红蓝反转，0 为白)
    diff_mat = sim_mat - data_mat
    abs_max = max(float(np.max(np.abs(diff_mat))), 0.01)
    im2 = axes[2].imshow(diff_mat, aspect="auto", cmap="RdBu_r",
                          vmin=-abs_max, vmax=abs_max)
    axes[2].set_ylabel("Node (1-14)")
    axes[2].set_yticks(range(14))
    axes[2].set_yticklabels([str(i + 1) for i in range(14)], fontsize=6)
    axes[2].set_xlabel("Step")
    axes[2].set_title("Difference (Model - Data)", fontsize=9)
    plt.colorbar(im2, ax=axes[2], shrink=0.7)

    if cramers_v is not None:
        _add_stat_annotation(axes[2], f"Cramér's V={cramers_v:.3f}", x=0.05, y=0.95)

    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
# F3: 路径选择频率柱状图
# ═══════════════════════════════════════════════════════════════════════

def plot_fig3_path_choice_bars(
    sim_path_freq: dict | None,
    data_path_freq: dict | None,
    voi_path_freq: dict | None = None,
    chi2_stat: float | None = None,
    chi2_pvalue: float | None = None,
) -> mfig.Figure:
    """F3: 路径选择频率柱状图（8 路径 × 3 来源并排）。

    单栏宽，8 条路径分 3 组 (data/model/optimal) 并排柱状图。

    参数:
        sim_path_freq: dict[tuple, float] | None — 仿真路径频率
        data_path_freq: dict[tuple, float] | None — 真实数据路径频率
        voi_path_freq: dict[tuple, float] | None — VOI agent 路径频率（可选）
        chi2_stat: float | None — χ² 统计量（可选）
        chi2_pvalue: float | None — χ² p 值（可选）

    返回:
        Figure — 单栏宽图对象
    """
    setup_paper_style()

    if sim_path_freq is None or data_path_freq is None:
        return _empty_figure("F3: Path Choice — Data unavailable")

    # 使用 LEGAL_PATHS 的固定顺序
    from .geometry import LEGAL_PATHS

    n_paths = len(LEGAL_PATHS)
    path_labels = [str(i + 1) for i in range(n_paths)]

    # 按固定顺序提取频率
    sim_freqs = [sim_path_freq.get(path, 0.0) for path in LEGAL_PATHS]
    data_freqs = [data_path_freq.get(path, 0.0) for path in LEGAL_PATHS]

    has_voi = voi_path_freq is not None
    voi_freqs = [voi_path_freq.get(path, 0.0) for path in LEGAL_PATHS] if has_voi else [0.0] * n_paths

    # 柱状图布局
    n_groups = 3 if has_voi else 2
    group_width = 0.8
    bar_width = group_width / n_groups

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.5))

    x_pos = np.arange(n_paths)

    # Data 柱
    ax.bar(x_pos - group_width / 2 + bar_width / 2, data_freqs, bar_width,
           color=COLOR_DATA, alpha=ALPHA_BAR, label="Data")
    # Model 柱
    offset = -group_width / 2 + 3 * bar_width / 2 if has_voi else group_width / 2 - bar_width / 2
    ax.bar(x_pos, sim_freqs, bar_width,
           color=COLOR_MODEL, alpha=ALPHA_BAR, label="Model")
    # Optimal 柱
    if has_voi:
        ax.bar(x_pos + group_width / 2 - bar_width / 2, voi_freqs, bar_width,
               color=COLOR_OPTIMAL, alpha=ALPHA_BAR, label="Optimal")

    _apply_axis_style(ax, "Path", "Selection Frequency")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(path_labels, fontsize=7)

    if chi2_stat is not None and chi2_pvalue is not None:
        _add_stat_annotation(ax, f"χ²={chi2_stat:.2f}, p={chi2_pvalue:.4f}",
                             x=0.05, y=0.95)

    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
# F4: Uncertainty 轨迹对比
# ═══════════════════════════════════════════════════════════════════════

def plot_fig4_sigma_trajectory(
    voi_mean: np.ndarray | None,
    voi_sem: np.ndarray | None,
    monkey_mean: np.ndarray | None,
    monkey_sem: np.ndarray | None,
    data_mean: np.ndarray | None = None,
    data_sem: np.ndarray | None = None,
) -> mfig.Figure:
    """F4: Uncertainty 轨迹对比（σ 均值 ± SEM 线图）。

    单栏宽，三种来源的 mean σ ± fill_between SEM 带。

    参数:
        voi_mean: ndarray | None — VOI agent 每步平均 σ
        voi_sem: ndarray | None — VOI agent SEM
        monkey_mean: ndarray | None — 猴子模型每步平均 σ
        monkey_sem: ndarray | None — 猴子模型 SEM
        data_mean: ndarray | None — 真实数据每步平均 σ（可选）
        data_sem: ndarray | None — 真实数据 SEM（可选）

    返回:
        Figure — 单栏宽图对象
    """
    setup_paper_style()

    if _is_empty_array(voi_mean) and _is_empty_array(monkey_mean):
        return _empty_figure("F4: Sigma Trajectory — Data unavailable")

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.5))

    # VOI agent 轨迹
    if not _is_empty_array(voi_mean):
        steps = np.arange(len(voi_mean))
        ax.plot(steps, voi_mean, color=COLOR_OPTIMAL, linewidth=1.0,
                label="Optimal", linestyle="--")
        if not _is_empty_array(voi_sem):
            ax.fill_between(steps, voi_mean - voi_sem, voi_mean + voi_sem,
                            color=COLOR_OPTIMAL_LIGHT, alpha=ALPHA_FILL)

    # 猴子模型轨迹
    if not _is_empty_array(monkey_mean):
        steps = np.arange(len(monkey_mean))
        ax.plot(steps, monkey_mean, color=COLOR_MODEL, linewidth=1.0,
                label="Model")
        if not _is_empty_array(monkey_sem):
            ax.fill_between(steps, monkey_mean - monkey_sem, monkey_mean + monkey_sem,
                            color=COLOR_MODEL_LIGHT, alpha=ALPHA_FILL)

    # 真实数据轨迹（可选）
    if not _is_empty_array(data_mean):
        steps = np.arange(len(data_mean))
        ax.plot(steps, data_mean, color=COLOR_DATA, linewidth=1.0,
                label="Data")
        if not _is_empty_array(data_sem):
            ax.fill_between(steps, data_mean - data_sem, data_mean + data_sem,
                            color=COLOR_DATA, alpha=ALPHA_FILL * 2)

    _apply_axis_style(ax, "Exploration Step", "Mean σ (14 nodes)")
    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
# F5: VOI 衰减曲线
# ═══════════════════════════════════════════════════════════════════════

def plot_fig5_voi_decay(
    voi_seq_mean: np.ndarray | None = None,
    monkey_voi_mean: np.ndarray | None = None,
    cost_per_fixation: float | None = None,
) -> mfig.Figure:
    """F5: VOI 衰减曲线（每步最大 VOI）。

    单栏宽，optimal=红线, monkey=蓝线。
    竖虚线标注最优停止点（VOI = cost），横虚线标注 cost 水平。

    参数:
        voi_seq_mean: ndarray | None — VOI agent 每步最大 VOI 均值
        monkey_voi_mean: ndarray | None — 猴子模型每步最大 VOI 均值（可选）
        cost_per_fixation: float | None — 隐含探索成本（可选）

    返回:
        Figure — 单栏宽图对象
    """
    setup_paper_style()

    if _is_empty_array(voi_seq_mean):
        return _empty_figure("F5: VOI Decay — Data unavailable")

    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.5))

    steps = np.arange(len(voi_seq_mean))

    # VOI agent 衰减曲线
    ax.plot(steps, voi_seq_mean, color=COLOR_OPTIMAL, linewidth=1.0,
            label="Optimal", linestyle="--")

    # 猴子模型 VOI 衰减（可选）
    if not _is_empty_array(monkey_voi_mean):
        m_steps = np.arange(len(monkey_voi_mean))
        ax.plot(m_steps, monkey_voi_mean, color=COLOR_MODEL, linewidth=1.0,
                label="Model")

    # 横虚线标注 cost_per_fixation 水平
    if cost_per_fixation is not None and cost_per_fixation > 0:
        ax.axhline(y=cost_per_fixation, color="gray", linewidth=0.5,
                   linestyle=":", label=f"Cost = {cost_per_fixation:.3f}")

        # 竖虚线标注最优停止点（VOI 降至 cost 的步数）
        crossing_idx = np.where(voi_seq_mean <= cost_per_fixation)[0]
        if len(crossing_idx) > 0:
            stop_step = int(crossing_idx[0])
            ax.axvline(x=stop_step, color="gray", linewidth=0.5,
                       linestyle=":", alpha=0.6)

    _apply_axis_style(ax, "Exploration Step", "Max VOI")
    ax.legend(loc="upper right", fontsize=6)
    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
# F6: 效率-成本权衡曲线
# ═══════════════════════════════════════════════════════════════════════

def plot_fig6_cost_efficiency(
    costs: np.ndarray | list | None,
    avg_steps_list: np.ndarray | list | None,
    path_accuracy_list: np.ndarray | list | None,
    implicit_cost: float | None = None,
    monkey_avg_steps: float | None = None,
) -> mfig.Figure:
    """F6: 效率-成本权衡曲线（双 y 轴）。

    双栏宽，左 y 轴: avg_steps vs cost, 右 y 轴: accuracy vs cost。
    标注 implicit_cost 位置（竖虚线）和猴子步数（横虚线）。

    参数:
        costs: ndarray/list | None — 成本值列表
        avg_steps_list: ndarray/list | None — 每个成本值对应的平均步数
        path_accuracy_list: ndarray/list | None — 每个成本值对应的路径正确率
        implicit_cost: float | None — 隐含探索成本（可选）
        monkey_avg_steps: float | None — 猴子模型平均步数（可选）

    返回:
        Figure — 双栏宽图对象
    """
    setup_paper_style()

    if costs is None or avg_steps_list is None or path_accuracy_list is None:
        return _empty_figure("F6: Cost Efficiency — Data unavailable")

    costs_arr = np.asarray(costs, dtype=np.float64)
    steps_arr = np.asarray(avg_steps_list, dtype=np.float64)
    acc_arr = np.asarray(path_accuracy_list, dtype=np.float64)

    if len(costs_arr) == 0:
        return _empty_figure("F6: Cost Efficiency — Data unavailable")

    # 使用对数 x 轴（成本跨度大）
    # 排除 cost=0 和 cost=1e6 的极值点（对数轴无法显示 0 和极大值）
    valid_mask = (costs_arr > 0) & (costs_arr < 1e5)

    fig, ax1 = plt.subplots(figsize=(DOUBLE_COL_WIDTH, 2.5))

    # 左 y 轴: avg_steps
    if valid_mask.sum() > 0:
        ax1.plot(costs_arr[valid_mask], steps_arr[valid_mask],
                 color=COLOR_MODEL, linewidth=1.0, marker="o",
                 markersize=3, label="Avg Steps")
    ax1.set_xscale("log")
    _apply_axis_style(ax1, "Cost per Fixation", "Avg Steps")
    ax1.tick_params(axis="y", labelcolor=COLOR_MODEL)

    # 右 y 轴: accuracy
    ax2 = ax1.twinx()
    if valid_mask.sum() > 0:
        ax2.plot(costs_arr[valid_mask], acc_arr[valid_mask],
                 color=COLOR_OPTIMAL, linewidth=1.0, marker="s",
                 markersize=3, linestyle="--", label="Accuracy")
    ax2.set_ylabel("Path Accuracy")
    ax2.tick_params(axis="y", labelcolor=COLOR_OPTIMAL)
    ax2.spines["right"].set_visible(True)

    # implicit_cost 竖虚线
    if implicit_cost is not None and implicit_cost > 0:
        ax1.axvline(x=implicit_cost, color="gray", linewidth=0.5,
                    linestyle=":", label=f"Implicit Cost = {implicit_cost:.3f}")

    # 猴子步数横虚线
    if monkey_avg_steps is not None:
        ax1.axhline(y=monkey_avg_steps, color=COLOR_DATA, linewidth=0.5,
                    linestyle=":", label=f"Monkey Steps = {monkey_avg_steps:.1f}")

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=6)

    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════
# F7: 隐含探索成本
# ═══════════════════════════════════════════════════════════════════════

def plot_fig7_implicit_cost(
    implicit_cost: float | None,
    cost_history: list[float] | np.ndarray | None,
    steps_history: list[float] | np.ndarray | None,
    avg_steps_target: float | None = None,
    voi_steps_dist: np.ndarray | None = None,
    monkey_steps_dist: np.ndarray | None = None,
) -> mfig.Figure:
    """F7: 隐含探索成本（二分搜索收敛 + 步数分布直方图）。

    双栏宽，左子图: 二分搜索收敛过程（cost vs steps，标注目标线）
    右子图: VOI agent (implicit cost) vs 猴子步数分布直方图

    参数:
        implicit_cost: float | None — 最终收敛的隐含探索成本
        cost_history: list[float] | None — 二分搜索每次迭代的 cost 值
        steps_history: list[float] | None — 每次迭代对应的平均步数
        avg_steps_target: float | None — 目标步数（猴子平均步数）
        voi_steps_dist: ndarray | None — VOI agent 步数分布
        monkey_steps_dist: ndarray | None — 猴子模型步数分布

    返回:
        Figure — 双栏宽图对象
    """
    setup_paper_style()

    # 无数据时返回空图
    if cost_history is None or steps_history is None or implicit_cost is None:
        return _empty_figure("F7: Implicit Cost — Data unavailable")

    fig, (ax_conv, ax_dist) = plt.subplots(
        1, 2,
        figsize=(DOUBLE_COL_WIDTH, 2.5),
        gridspec_kw={"width_ratios": [1, 1]},
    )

    # ── 左子图: 二分搜索收敛 ──
    cost_arr = np.asarray(cost_history, dtype=np.float64)
    steps_arr = np.asarray(steps_history, dtype=np.float64)

    if len(cost_arr) > 0:
        ax_conv.plot(cost_arr, steps_arr, color=COLOR_MODEL, linewidth=1.0,
                     marker="o", markersize=4)
        # 最终收敛点
        ax_conv.plot(cost_arr[-1], steps_arr[-1], color=COLOR_OPTIMAL,
                     marker="*", markersize=8)

        # 目标步数横虚线
        if avg_steps_target is not None:
            ax_conv.axhline(y=avg_steps_target, color=COLOR_DATA, linewidth=0.5,
                            linestyle=":", label=f"Target = {avg_steps_target:.1f}")

        # implicit_cost 竖虚线
        ax_conv.axvline(x=implicit_cost, color=COLOR_OPTIMAL, linewidth=0.5,
                        linestyle=":", label=f"Cost = {implicit_cost:.3f}")

    _apply_axis_style(ax_conv, "Cost per Fixation", "Avg Steps")
    ax_conv.legend(loc="upper right", fontsize=6)

    # ── 右子图: 步数分布直方图 ──
    has_voi = not _is_empty_array(voi_steps_dist)
    has_monkey = not _is_empty_array(monkey_steps_dist)

    if has_voi or has_monkey:
        # 确定统一 bin
        all_steps = []
        if has_voi:
            all_steps.extend(voi_steps_dist.ravel())
        if has_monkey:
            all_steps.extend(monkey_steps_dist.ravel())

        if len(all_steps) > 0:
            max_step = int(np.max(all_steps)) + 1
            bins = np.arange(0, max_step + 1) - 0.5

            if has_voi:
                ax_dist.hist(voi_steps_dist.ravel(), bins=bins,
                             color=COLOR_OPTIMAL, alpha=ALPHA_FILL + 0.4,
                             label="Optimal (implicit cost)", density=True)
            if has_monkey:
                ax_dist.hist(monkey_steps_dist.ravel(), bins=bins,
                             color=COLOR_DATA, alpha=ALPHA_FILL + 0.4,
                             label="Monkey", density=True)

            _apply_axis_style(ax_dist, "Exploration Steps", "Density")
            ax_dist.legend(loc="upper right", fontsize=6)

            # 标注 implicit_cost 数值
            if implicit_cost is not None:
                _add_stat_annotation(ax_dist, f"Implicit Cost = {implicit_cost:.3f}",
                                     x=0.05, y=0.95)
        else:
            ax_dist.text(0.5, 0.5, "No distribution data",
                        transform=ax_dist.transAxes, ha="center", va="center",
                        fontsize=10, color="gray")
    else:
        ax_dist.text(0.5, 0.5, "No distribution data",
                    transform=ax_dist.transAxes, ha="center", va="center",
                    fontsize=10, color="gray")

    fig.tight_layout()
    return fig
