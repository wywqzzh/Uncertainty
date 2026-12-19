"""Unpool the two tails of Figure 4d. Keep the original unbinned probit fits."""

import argparse

import numpy as np
import pandas as pd
import torch

from ..phase_comparison import PANELS, grouped
from ..sibling_choice import DATA, proportion
from ..sibling_simulation import render
from ..terminal_choice import collect


def points(events, source):
    rows = []
    for belief, panel in enumerate(PANELS):
        rng = np.random.default_rng(1234)
        data = grouped(events, belief)
        # Use precisely the main plot's rounding rule, without clipping to ±2.
        for (monkey, group, bucket), cell in data.groupby(["monkey", "group", data.gap.round()]):
            rows.append(dict(
                source=source, panel=panel, monkey=monkey, group=group, bucket=int(bucket),
                x=cell.gap.mean(), **proportion(cell, "picked_left", rng),
            ))
    return pd.DataFrame(rows)


def compute():
    real = pd.read_csv(DATA / "phases/events.csv", float_precision="round_trip")
    simulated, _ = collect("cpu")
    fine = pd.concat(
        [points(real[real.phase.eq("Choice")], "monkey"), points(simulated, "simulation")],
        ignore_index=True,
    )
    # Combining the tail cells must recover each original bin on both sides.
    keys = ["source", "panel", "monkey", "group", "bucket"]
    merged = fine.assign(bucket=fine.bucket.clip(-2, 2).astype(float))
    original = pd.read_csv(DATA / "choice/points.csv").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(
        merged.groupby(keys)[["hits", "n"]].sum(), original[["hits", "n"]]
    )
    (DATA / "supp").mkdir(exist_ok=True)
    fine.to_csv(DATA / "supp/d_choice_width1.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Reuse the fine-bin table")
    args = parser.parse_args()
    if not args.plot_only:
        torch.set_num_threads(1)
        compute()
    render(choice=True, fine=True)
