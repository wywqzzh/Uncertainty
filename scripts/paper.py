"""论文分析和绘图共用的路径、条件顺序与冻结表读取约定。"""

import os
from pathlib import Path

import pandas as pd

from uncertainty.paths import ROOT

PAPER_DATA = Path(os.environ.get("UNCERTAINTY_PAPER_DATA", ROOT / "data/paper"))
PAPER_FIGURES = Path(os.environ.get("UNCERTAINTY_PAPER_FIGURES", ROOT / "figures/paper"))
STOP_DATA = Path(
    os.environ.get("UNCERTAINTY_STOP_DATA", ROOT / "data/analysis/stop_without_stop_loss")
)
STOP_FIGURES = Path(
    os.environ.get("UNCERTAINTY_STOP_FIGURES", ROOT / "figures/analysis/stop_without_stop_loss")
)

SUBJECTS = ("Xixi", "Yaya")
CONDITIONS = ("No mask", "1", "0.25", "0.125", "0.0625")


def prediction_table(path):
    """Plotting must never trigger TEST inference or silently load validation results."""
    table = pd.read_csv(path)
    if table.empty or not table.split.eq("test").all():
        raise ValueError(f"Expected frozen test predictions in {path}")
    return table
