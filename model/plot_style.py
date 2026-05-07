# -*- coding: utf-8 -*-
# plot_style.py — 论文级可视化统一风格配置
#
# 本模块定义 Nature/Science 期刊投稿级别的 matplotlib 绘图风格，
# 包括 rcParams、颜色常量、尺寸常量等。所有论文图表必须通过
# setup_paper_style() 初始化后再绘制，确保风格一致。
#
# 规范来源（D-03）：
#   - 字体：Helvetica / Arial（无衬线）
#   - 尺寸：单栏 240pt (3.33in) / 双栏 480pt (6.67in)
#   - DPI：300，输出 PDF + PNG
#   - 颜色方案：数据=黑(#000000)，模型=蓝(#0072B2)，最优=红(#D55E00)
#   - 字体嵌入：TrueType (fonttype=42)

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════════════════
# 1. 统一 rcParams 字典
# ═══════════════════════════════════════════════════════════════════════

PAPER_RCPARAMS: dict = {
    # 字体族
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    # 字号
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    # 线宽
    "lines.linewidth": 1.0,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.3,
    "ytick.minor.width": 0.3,
    # 图形 DPI
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.format": "pdf",
    # 字体嵌入（TrueType，确保 PDF 中的字体为可编辑矢量）
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    # 去除顶部和右侧轴线（期刊风格）
    "axes.spines.top": False,
    "axes.spines.right": False,
    # 刻度朝内（期刊风格）
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    # 图例
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    # 布局
    "figure.autolayout": True,
    "axes.autolimit_mode": "round_numbers",
}


# ═══════════════════════════════════════════════════════════════════════
# 2. 尺寸常量
# ═══════════════════════════════════════════════════════════════════════

# 单栏宽度: 240pt = 240/72 ≈ 3.33 英寸
SINGLE_COL_WIDTH: float = 240.0 / 72.0

# 双栏宽度: 480pt = 480/72 ≈ 6.67 英寸
DOUBLE_COL_WIDTH: float = 480.0 / 72.0


# ═══════════════════════════════════════════════════════════════════════
# 3. 颜色常量（D-03）
# ═══════════════════════════════════════════════════════════════════════

# 三主角: data(黑) / model(蓝) / optimal(红)
COLOR_DATA: str = "#000000"
COLOR_MODEL: str = "#0072B2"
COLOR_OPTIMAL: str = "#D55E00"

# 辅助浅色（用于 fill_between / 透明填充）
COLOR_MODEL_LIGHT: str = "#56B4E9"
COLOR_OPTIMAL_LIGHT: str = "#E69F00"

# 透明度常量
ALPHA_FILL: float = 0.2       # SEM / 置信带半透明填充
ALPHA_BAR: float = 0.8        # 柱状图填充不透明度


# ═══════════════════════════════════════════════════════════════════════
# 4. 风格初始化函数
# ═══════════════════════════════════════════════════════════════════════

def setup_paper_style() -> None:
    """应用论文级 matplotlib 风格配置。

    调用 plt.rcParams.update(PAPER_RCPARAMS) 将全局 rcParams 设为
    Nature/Science 期刊投稿标准。应在所有论文图表绘制前调用。

    注意: 此函数修改全局 matplotlib 状态，称为"风格开关"而非
    纯函数——这是 matplotlib 绘图管道的惯例，无法避免。
    """
    plt.rcParams.update(PAPER_RCPARAMS)
