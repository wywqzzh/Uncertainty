"""从图 4 已保存的统计表生成正文和补充图。"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from scripts.plot.shared.style import PLOT_STYLE, register_fonts

from . import (
    OUTPUT,
    TABLES,
    ad_sibling_comparison,
    b_exploration_regression,
    c_model_sensitivity,
    ef_stage_regression,
)
from .supp import by_level


def render(tables, output):
    ad_sibling_comparison.render(tables, output)
    b_exploration_regression.draw(pd.read_csv(tables / "regression/coefficients.csv"), output)
    c_model_sensitivity.draw(pd.read_csv(tables / "weights/by_level.csv"), output)
    ad_sibling_comparison.render(tables, output, choice=True)
    ef_stage_regression.render(tables, output)
    by_level.render(tables, output)
    ad_sibling_comparison.render(tables, output, choice=True, fine=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=TABLES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    register_fonts()
    with plt.rc_context({**PLOT_STYLE, "svg.hashsalt": "paper-figure4"}):
        render(args.tables, args.output)
