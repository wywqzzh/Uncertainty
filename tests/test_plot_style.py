# -*- coding: utf-8 -*-
# test_plot_style.py — model/plot_style.py 单元测试
#
# 覆盖: PAPER_RCPARAMS 必需键、颜色格式、维度合理性、setup_paper_style 调用

from __future__ import annotations

import unittest

import matplotlib
matplotlib.use("agg")  # 非交互后端
import matplotlib.pyplot as plt


class TestPaperRcParams(unittest.TestCase):
    """验证 PAPER_RCPARAMS 包含期刊风格必需键。"""

    def test_contains_font_family(self) -> None:
        """rcParams 必须包含 font.family 键。"""
        from model.plot_style import PAPER_RCPARAMS
        self.assertIn("font.family", PAPER_RCPARAMS)

    def test_contains_font_size(self) -> None:
        """rcParams 必须包含 font.size 键。"""
        from model.plot_style import PAPER_RCPARAMS
        self.assertIn("font.size", PAPER_RCPARAMS)

    def test_contains_pdf_fonttype(self) -> None:
        """rcParams 必须包含 pdf.fonttype 键，值为 42 (TrueType 嵌入)。"""
        from model.plot_style import PAPER_RCPARAMS
        self.assertIn("pdf.fonttype", PAPER_RCPARAMS)
        self.assertEqual(PAPER_RCPARAMS["pdf.fonttype"], 42)

    def test_contains_savefig_dpi(self) -> None:
        """rcParams 必须包含 savefig.dpi 键，值为 300。"""
        from model.plot_style import PAPER_RCPARAMS
        self.assertIn("savefig.dpi", PAPER_RCPARAMS)
        self.assertEqual(PAPER_RCPARAMS["savefig.dpi"], 300)


class TestColorConstants(unittest.TestCase):
    """验证颜色常量为合法 hex 字符串。"""

    def _assert_valid_hex(self, color: str, name: str) -> None:
        """辅助: 断言颜色为 7 字符 hex (#RRGGBB)。"""
        self.assertTrue(
            color.startswith("#") and len(color) == 7,
            f"{name}={color!r} 不是合法 7 字符 hex 颜色",
        )

    def test_color_data(self) -> None:
        """COLOR_DATA 应为合法 hex 颜色。"""
        from model.plot_style import COLOR_DATA
        self._assert_valid_hex(COLOR_DATA, "COLOR_DATA")

    def test_color_model(self) -> None:
        """COLOR_MODEL 应为合法 hex 颜色。"""
        from model.plot_style import COLOR_MODEL
        self._assert_valid_hex(COLOR_MODEL, "COLOR_MODEL")

    def test_color_optimal(self) -> None:
        """COLOR_OPTIMAL 应为合法 hex 颜色。"""
        from model.plot_style import COLOR_OPTIMAL
        self._assert_valid_hex(COLOR_OPTIMAL, "COLOR_OPTIMAL")


class TestDimensionConstants(unittest.TestCase):
    """验证尺寸常量合理。"""

    def test_single_col_positive(self) -> None:
        """SINGLE_COL_WIDTH 应 > 0。"""
        from model.plot_style import SINGLE_COL_WIDTH
        self.assertGreater(SINGLE_COL_WIDTH, 0.0)

    def test_double_col_greater_than_single(self) -> None:
        """DOUBLE_COL_WIDTH 应 > SINGLE_COL_WIDTH。"""
        from model.plot_style import DOUBLE_COL_WIDTH, SINGLE_COL_WIDTH
        self.assertGreater(DOUBLE_COL_WIDTH, SINGLE_COL_WIDTH)

    def test_approximate_values(self) -> None:
        """尺寸常量应在预期范围（240/72 ≈ 3.33, 480/72 ≈ 6.67）。"""
        from model.plot_style import SINGLE_COL_WIDTH, DOUBLE_COL_WIDTH
        self.assertAlmostEqual(SINGLE_COL_WIDTH, 240.0 / 72.0, places=2)
        self.assertAlmostEqual(DOUBLE_COL_WIDTH, 480.0 / 72.0, places=2)


class TestSetupPaperStyle(unittest.TestCase):
    """验证 setup_paper_style() 正确更新 rcParams。"""

    def tearDown(self) -> None:
        """测试后恢复默认 rcParams。"""
        plt.rcdefaults()
        plt.close("all")

    def test_updates_rc_params(self) -> None:
        """调用后 rcParams 应被更新为 PAPER_RCPARAMS 的值。"""
        from model.plot_style import PAPER_RCPARAMS, setup_paper_style
        setup_paper_style()
        # 抽样检查几个关键值
        self.assertEqual(plt.rcParams["pdf.fonttype"], PAPER_RCPARAMS["pdf.fonttype"])
        self.assertEqual(plt.rcParams["savefig.dpi"], PAPER_RCPARAMS["savefig.dpi"])
        # font.family 返回列表形式，检查 sans-serif 在其中
        self.assertIn("sans-serif", plt.rcParams["font.family"])

    def test_does_not_raise(self) -> None:
        """setup_paper_style() 不应抛出异常。"""
        from model.plot_style import setup_paper_style
        setup_paper_style()  # 无断言，仅验证不崩溃


if __name__ == "__main__":
    unittest.main()
