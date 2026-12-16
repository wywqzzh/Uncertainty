"""Paired model comparisons inside each Figure 3 axis, aligned to contrast ticks."""

import numpy as np
import pandas as pd

from paper.figure2.measurements import CONDITIONS
from paper.figure2.panels import TEAL
from paper.figure3.paired_comparison import COMPARISON, save_comparison

COLORS = {"top1": TEAL, "top2": "#B44921", "roc_auc": TEAL, "id_auc": "#B44921"}


def paired_results(table):
    tests = pd.read_csv(COMPARISON) if COMPARISON.exists() else save_comparison()
    if "top" in table:
        table = table.assign(metric="top" + table.top.astype(str))
    keys = ["monkey", "metric", "condition"]
    paired = tests.set_index(keys, verify_integrity=True)
    plotted = table.pivot(index=keys, columns="model", values="rate")
    np.testing.assert_allclose(plotted[["full", "history"]].to_numpy(),
                               paired.loc[plotted.index, ["belief", "history"]].to_numpy(),
                               atol=1e-12, rtol=0,
                               err_msg="Recompute with python -m paper.figure3.paired_comparison")
    return paired


def symbol(p):
    if not 0 <= p <= 1:
        raise ValueError(f"Invalid adjusted p value {p}")
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def add_rows(ax, tests, metrics):
    """One colour per metric. Leave nonsignificant comparisons blank."""
    for key, y in zip(metrics, (.951, .899), strict=True):
        pvals = tests.loc[key].loc[list(CONDITIONS), "p_holm"]
        for x, p in zip(ax.get_xticks(), pvals, strict=True):
            mark = symbol(p)
            if mark:
                ax.text(x, y, mark, transform=ax.get_xaxis_transform(), ha="center",
                        va="center", fontsize=7.4, weight="bold", color=COLORS[key],
                        clip_on=True)
