"""Paired model comparisons inside each Figure 3 axis, aligned to contrast ticks."""

import numpy as np

from scripts.figure3.paired_comparison import COMPARISON
from scripts.shared.samples import prediction_table


def paired_results(table):
    tests = prediction_table(COMPARISON)
    if "top" in table:
        table = table.assign(metric="top" + table.top.astype(str))
    keys = ["monkey", "metric", "condition"]
    paired = tests.set_index(keys, verify_integrity=True)
    plotted = table.pivot(index=keys, columns="model", values="rate")
    np.testing.assert_allclose(plotted[["full", "history"]].to_numpy(),
                               paired.loc[plotted.index, ["belief", "history"]].to_numpy(),
                               atol=1e-12, rtol=0,
                               err_msg="Mismatch between frozen test scores and paired tests")
    return paired


def symbol(p):
    if not 0 <= p <= 1:
        raise ValueError(f"Invalid adjusted p value {p}")
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
