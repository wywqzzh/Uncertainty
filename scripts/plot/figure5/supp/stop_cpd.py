"""Validation reduction in Bernoulli deviance by feature group for the Figure 5 supplement."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.paper import SUBJECTS
from scripts.plot.shared.style import GRID, INK, MONKEYS, PLOT_STYLE, register_fonts

from .. import OUTPUT, TABLES

STEM = "c_stop_cpd"
CSV = TABLES / "supp" / f"{STEM}.csv"
LABELS = {
    "time": "Contrast × step",
    "node": "Current node",
    "complete": "Completed paths",
    "both": "Completed path on each side",
    "revisit": "Revisit",
    "unique": "Distinct nodes visited",
    "max_visits": "Maximum visits",
    "root_revisit": "Level 1 revisit",
    "best": "Highest expected reward",
    "gap": "Top-two reward gap",
    "global_node": "Mean node certainty",
    "policy_node": "Policy-weighted node certainty",
    "max_path": "Most certain path",
    "best_path": "Highest-value path certainty",
    "decision": "Choice certainty",
}


def number(value):
    if abs(value) < 0.0005:
        return "≈0"
    digits = 3 if abs(value) < 0.005 else 2
    return f"{value:.{digits}f}".replace("-", "−")


def draw(table):
    """Aligned forest plots, with numerical intervals for effects close to zero."""
    register_fonts()
    table = table.assign(label=table.term.map(LABELS))
    out = OUTPUT / "supp"
    out.mkdir(parents=True, exist_ok=True)
    sections = [(0, "Search progress and history"), (8, "Path value"), (10, "Certainty")]
    y = np.arange(len(LABELS)) + np.repeat([1, 2, 3], [8, 2, 5])
    with plt.rc_context(PLOT_STYLE):
        fig = plt.figure(figsize=(8.85, 4.88))
        for i, monkey in enumerate(SUBJECTS):
            d = table.loc[table.monkey.eq(monkey)].set_index("term").loc[list(LABELS)]
            color, marker = MONKEYS[monkey]
            left = 0.224 + i * 0.396
            ax = fig.add_axes([left, 0.117, 0.216, 0.799])
            ax.set(xlim=(-0.8, 16.2), ylim=(17.65, -0.6), xticks=[0, 4, 8, 12, 16], yticks=[])
            ax.spines["left"].set_visible(False)
            ax.set_xlabel("Validation CPD (%)", fontsize=7.4)
            ax.tick_params(axis="x", labelsize=6.8)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.axvline(0, lw=0.7, color="#697B8A", zorder=1)
            ax.set_title(monkey, color=color, fontsize=8.7, pad=7)
            ax.text(
                1.70,
                1.028,
                "CPD [95% CI] (%)",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                weight="bold",
            )
            for start, title in sections:
                row = y[start] - 1
                ax.axhspan(
                    row - 0.43,
                    row + 0.43,
                    xmin=-1.00 if i == 0 else -0.10,
                    xmax=1.75,
                    color="#edf2f5",
                    lw=0,
                    clip_on=False,
                    zorder=2,
                )
                if i == 0:
                    ax.text(
                        -0.966,
                        row,
                        title,
                        ha="left",
                        va="center",
                        fontsize=7.2,
                        weight="bold",
                        transform=ax.get_yaxis_transform(),
                    )
            for pos, (key, r) in zip(y, d.iterrows(), strict=True):
                weight = "bold" if key == "policy_node" else "normal"
                if not i:
                    ax.text(
                        -0.048,
                        pos,
                        r.label,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=7,
                        weight=weight,
                    )
                ax.hlines(pos, r.low_pct, r.high_pct, lw=1.15, color=color, zorder=3)
                ax.plot(
                    r.cpd_pct,
                    pos,
                    marker=marker,
                    markersize=3.45 if i == 0 else 3.05,
                    color=color,
                    mew=0,
                    zorder=4,
                )
                ax.text(
                    1.70,
                    pos,
                    f"{number(r.cpd_pct)}  [{number(r.low_pct)}, {number(r.high_pct)}]",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=6.85,
                    color=color if key == "policy_node" else INK,
                    weight=weight,
                )
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{STEM}.{ext}", dpi=320, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    draw(pd.read_csv(CSV))
