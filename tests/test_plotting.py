# -*- coding: utf-8 -*-
# test_plotting.py — model/plotting.py 单元测试
#
# 覆盖: 全部 7 个 plot_fig* 函数的正常/空输入、返回类型、轴数量

from __future__ import annotations

import unittest

import matplotlib
matplotlib.use("agg")  # 非交互后端
import matplotlib.pyplot as plt
import matplotlib.figure as mfig
import numpy as np


class TestPlotFig1(unittest.TestCase):
    """F1: 探索长度分布。"""

    def setUp(self) -> None:
        # 构造最小合法 ECDF 数据
        self.ecdf_x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        self.sim_ecdf = np.array([0.1, 0.3, 0.6, 0.85, 1.0])
        self.data_ecdf = np.array([0.15, 0.35, 0.65, 0.9, 1.0])

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig1 应返回 Figure 对象。"""
        from model.plotting import plot_fig1_exploration_length
        fig = plot_fig1_exploration_length(
            ecdf_x=self.ecdf_x,
            sim_ecdf=self.sim_ecdf,
            data_ecdf=self.data_ecdf,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_has_two_axes(self) -> None:
        """F1 应有 2 个子图（直方图 + ECDF）。"""
        from model.plotting import plot_fig1_exploration_length
        fig = plot_fig1_exploration_length(
            ecdf_x=self.ecdf_x,
            sim_ecdf=self.sim_ecdf,
            data_ecdf=self.data_ecdf,
        )
        self.assertEqual(len(fig.axes), 2)

    def test_with_voi_ecdf(self) -> None:
        """带 VOI ECDF 的 F1 应成功。"""
        from model.plotting import plot_fig1_exploration_length
        voi_ecdf = np.array([0.2, 0.5, 0.8, 0.95, 1.0])
        fig = plot_fig1_exploration_length(
            ecdf_x=self.ecdf_x,
            sim_ecdf=self.sim_ecdf,
            data_ecdf=self.data_ecdf,
            voi_ecdf=voi_ecdf,
            ks_stat=0.05,
            ks_pvalue=0.42,
        )
        self.assertIsInstance(fig, mfig.Figure)


class TestPlotFig2(unittest.TestCase):
    """F2: 注视概率热图。"""

    def setUp(self) -> None:
        self.sim_freq = np.random.rand(14, 20).astype(np.float64) * 0.3
        self.data_freq = np.random.rand(14, 20).astype(np.float64) * 0.3

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig2 应返回 Figure 对象。"""
        from model.plotting import plot_fig2_fixation_heatmap
        fig = plot_fig2_fixation_heatmap(
            sim_freq_matrix=self.sim_freq,
            data_freq_matrix=self.data_freq,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_has_three_axes(self) -> None:
        """F2 应有 3 个子图（仿真/数据/差异），考虑 colorbar 额外轴。"""
        from model.plotting import plot_fig2_fixation_heatmap
        fig = plot_fig2_fixation_heatmap(
            sim_freq_matrix=self.sim_freq,
            data_freq_matrix=self.data_freq,
        )
        # 3 个子图 + 3 个 colorbar = 6 个 axes（colorbar 各创建 1 个额外轴）
        # 至少 3 个主要轴
        self.assertGreaterEqual(len(fig.axes), 3)


class TestPlotFig3(unittest.TestCase):
    """F3: 路径选择频率柱状图。"""

    def setUp(self) -> None:
        from model.geometry import LEGAL_PATHS
        self.sim_path_freq = {path: float(np.random.rand()) for path in LEGAL_PATHS}
        self.data_path_freq = {path: float(np.random.rand()) for path in LEGAL_PATHS}

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig3 应返回 Figure 对象。"""
        from model.plotting import plot_fig3_path_choice_bars
        fig = plot_fig3_path_choice_bars(
            sim_path_freq=self.sim_path_freq,
            data_path_freq=self.data_path_freq,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_with_voi_path_freq(self) -> None:
        """带 VOI 路径频率的 F3 应成功。"""
        from model.geometry import LEGAL_PATHS
        from model.plotting import plot_fig3_path_choice_bars
        voi_freq = {path: float(np.random.rand()) for path in LEGAL_PATHS}
        fig = plot_fig3_path_choice_bars(
            sim_path_freq=self.sim_path_freq,
            data_path_freq=self.data_path_freq,
            voi_path_freq=voi_freq,
            chi2_stat=12.5,
            chi2_pvalue=0.13,
        )
        self.assertIsInstance(fig, mfig.Figure)


class TestPlotFig4(unittest.TestCase):
    """F4: Uncertainty 轨迹。"""

    def setUp(self) -> None:
        self.voi_mean = np.array([5.0, 4.0, 3.0, 2.5, 2.0])
        self.voi_sem = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
        self.monkey_mean = np.array([5.0, 4.5, 4.0, 3.5, 3.0])
        self.monkey_sem = np.array([0.6, 0.5, 0.4, 0.3, 0.2])

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig4 应返回 Figure 对象。"""
        from model.plotting import plot_fig4_sigma_trajectory
        fig = plot_fig4_sigma_trajectory(
            voi_mean=self.voi_mean,
            voi_sem=self.voi_sem,
            monkey_mean=self.monkey_mean,
            monkey_sem=self.monkey_sem,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_has_lines_and_fill(self) -> None:
        """F4 应包含线图和 fill_between。"""
        from model.plotting import plot_fig4_sigma_trajectory
        fig = plot_fig4_sigma_trajectory(
            voi_mean=self.voi_mean,
            voi_sem=self.voi_sem,
            monkey_mean=self.monkey_mean,
            monkey_sem=self.monkey_sem,
        )
        ax = fig.axes[0]
        # 应至少有 2 条线（voi + monkey）
        self.assertGreaterEqual(len(ax.get_lines()), 2)

    def test_voi_only(self) -> None:
        """仅 voi 数据时 F4 应成功。"""
        from model.plotting import plot_fig4_sigma_trajectory
        fig = plot_fig4_sigma_trajectory(
            voi_mean=self.voi_mean,
            voi_sem=self.voi_sem,
            monkey_mean=None,
            monkey_sem=None,
        )
        self.assertIsInstance(fig, mfig.Figure)


class TestPlotFig5(unittest.TestCase):
    """F5: VOI 衰减曲线。"""

    def setUp(self) -> None:
        self.voi_seq_mean = np.array([3.0, 2.0, 1.5, 0.8, 0.3, 0.1])

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig5 应返回 Figure 对象。"""
        from model.plotting import plot_fig5_voi_decay
        fig = plot_fig5_voi_decay(voi_seq_mean=self.voi_seq_mean)
        self.assertIsInstance(fig, mfig.Figure)

    def test_with_cost(self) -> None:
        """带 cost 标注的 F5 应成功。"""
        from model.plotting import plot_fig5_voi_decay
        fig = plot_fig5_voi_decay(
            voi_seq_mean=self.voi_seq_mean,
            cost_per_fixation=0.5,
        )
        self.assertIsInstance(fig, mfig.Figure)


class TestPlotFig6(unittest.TestCase):
    """F6: 效率-成本权衡曲线。"""

    def setUp(self) -> None:
        self.costs = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0]
        self.avg_steps = [15.0, 10.0, 6.0, 4.0, 2.5, 1.0]
        self.accuracy = [0.9, 0.85, 0.75, 0.6, 0.4, 0.1]

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig6 应返回 Figure 对象。"""
        from model.plotting import plot_fig6_cost_efficiency
        fig = plot_fig6_cost_efficiency(
            costs=self.costs,
            avg_steps_list=self.avg_steps,
            path_accuracy_list=self.accuracy,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_with_annotations(self) -> None:
        """带 implicit_cost 和 monkey 步数标注的 F6 应成功。"""
        from model.plotting import plot_fig6_cost_efficiency
        fig = plot_fig6_cost_efficiency(
            costs=self.costs,
            avg_steps_list=self.avg_steps,
            path_accuracy_list=self.accuracy,
            implicit_cost=0.15,
            monkey_avg_steps=5.0,
        )
        self.assertIsInstance(fig, mfig.Figure)


class TestPlotFig7(unittest.TestCase):
    """F7: 隐含探索成本。"""

    def setUp(self) -> None:
        self.cost_history = [2.5, 1.25, 0.625, 0.9375, 0.78]
        self.steps_history = [2.0, 5.0, 10.0, 4.0, 5.5]

    def tearDown(self) -> None:
        plt.close("all")

    def test_returns_figure(self) -> None:
        """plot_fig7 应返回 Figure 对象。"""
        from model.plotting import plot_fig7_implicit_cost
        fig = plot_fig7_implicit_cost(
            implicit_cost=0.78,
            cost_history=self.cost_history,
            steps_history=self.steps_history,
            avg_steps_target=5.0,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_with_distributions(self) -> None:
        """带步数分布的 F7 应成功。"""
        from model.plotting import plot_fig7_implicit_cost
        rng = np.random.default_rng(0)
        fig = plot_fig7_implicit_cost(
            implicit_cost=0.78,
            cost_history=self.cost_history,
            steps_history=self.steps_history,
            avg_steps_target=5.0,
            voi_steps_dist=rng.integers(3, 8, size=100),
            monkey_steps_dist=rng.integers(4, 10, size=100),
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_has_two_axes(self) -> None:
        """F7 应有 2 个子图（收敛 + 分布）。"""
        from model.plotting import plot_fig7_implicit_cost
        fig = plot_fig7_implicit_cost(
            implicit_cost=0.78,
            cost_history=self.cost_history,
            steps_history=self.steps_history,
            avg_steps_target=5.0,
        )
        self.assertEqual(len(fig.axes), 2)


class TestEmptyInput(unittest.TestCase):
    """验证所有 plot_fig* 在空/None 输入下不崩溃。"""

    def tearDown(self) -> None:
        plt.close("all")

    def test_fig1_empty(self) -> None:
        """F1 空输入应返回空图（含 N/A 标注）。"""
        from model.plotting import plot_fig1_exploration_length
        fig = plot_fig1_exploration_length(
            ecdf_x=None, sim_ecdf=None, data_ecdf=None,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig2_empty(self) -> None:
        """F2 空输入应返回空图。"""
        from model.plotting import plot_fig2_fixation_heatmap
        fig = plot_fig2_fixation_heatmap(
            sim_freq_matrix=None, data_freq_matrix=None,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig3_empty(self) -> None:
        """F3 空输入应返回空图。"""
        from model.plotting import plot_fig3_path_choice_bars
        fig = plot_fig3_path_choice_bars(
            sim_path_freq=None, data_path_freq=None,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig4_empty(self) -> None:
        """F4 空输入应返回空图。"""
        from model.plotting import plot_fig4_sigma_trajectory
        fig = plot_fig4_sigma_trajectory(
            voi_mean=None, voi_sem=None,
            monkey_mean=None, monkey_sem=None,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig5_empty(self) -> None:
        """F5 空输入应返回空图。"""
        from model.plotting import plot_fig5_voi_decay
        fig = plot_fig5_voi_decay(voi_seq_mean=None)
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig6_empty(self) -> None:
        """F6 空输入应返回空图。"""
        from model.plotting import plot_fig6_cost_efficiency
        fig = plot_fig6_cost_efficiency(
            costs=None, avg_steps_list=None, path_accuracy_list=None,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig7_empty(self) -> None:
        """F7 空输入应返回空图。"""
        from model.plotting import plot_fig7_implicit_cost
        fig = plot_fig7_implicit_cost(
            implicit_cost=None, cost_history=None, steps_history=None,
        )
        self.assertIsInstance(fig, mfig.Figure)

    def test_fig1_empty_arrays(self) -> None:
        """F1 空数组应返回空图。"""
        from model.plotting import plot_fig1_exploration_length
        fig = plot_fig1_exploration_length(
            ecdf_x=np.array([]),
            sim_ecdf=np.array([]),
            data_ecdf=np.array([]),
        )
        self.assertIsInstance(fig, mfig.Figure)


if __name__ == "__main__":
    unittest.main()
