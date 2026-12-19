"""Figure 4e,f. Session-clustered contrasts and coefficient densities."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.stats import t

from scripts.figure4.clustered import interval
from scripts.figure4.phase_comparison import SUBJECTS


def leaf_gap(values, left, right):
    """Best leaf reward under each L2 sibling. Leaf pairs have no further successors."""
    if left > 6:
        return 0
    return int(max(values[2 * left : 2 * left + 2])) - int(max(values[2 * right : 2 * right + 2]))


def contrast(params, infl, key, phase):
    change = "change_" + key
    if phase == "Difference":
        return interval(params[change], infl[change])
    if phase == "Choice":
        return interval(params[key] + params[change], infl[key] + infl[change])
    return interval(params[key], infl[key])


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


COLORS = {"Exploration": "#008B83", "Choice": "#7653A1", "Difference": "#586876"}
TERMS = {"gap": "Reward", "less_visited": "Less visited"}
AXES = {
    "gap": ((-0.13, 1.82), [0, 0.5, 1, 1.5]),
    "less_visited": ((-2.09, 1.40), [-2, -1, 0, 1]),
}


def coefficient_curve(row):
    """Student t approximation with the exact CI endpoints in the plotting grid."""
    beta, se, df = row.estimate, row.se, row.sessions - 1
    if not np.isfinite(se) or se <= 0 or df < 1:
        raise ValueError("Invalid cluster uncertainty")
    np.testing.assert_allclose(
        t.interval(0.95, df, loc=beta, scale=se), [row.low, row.high], atol=1e-10
    )
    x = np.unique(np.r_[np.linspace(beta - 5 * se, beta + 5 * se, 801), row.low, beta, row.high])
    return x, t.pdf((x - beta) / se, df) / t.pdf(0, df)


def draw(estimates, panels, *, output, names):
    """Compare exploration and choice in monkey and simulated behavior."""
    columns = [(panel, key, label) for panel in panels for key, label in TERMS.items()]
    joint = len(panels) == 2
    fig, axs = plt.subplots(2, len(columns), figsize=(7.65 if joint else 4.35, 3.8))
    fig.subplots_adjust(
        left=0.128 if joint else 0.215,
        right=0.983,
        bottom=0.149,
        top=0.755,
        wspace=0.16,
        hspace=0.36,
    )
    records = estimates.set_index(["monkey", "panel", "term", "phase"], verify_integrity=True)
    for i, monkey in enumerate(SUBJECTS):
        for j, (panel, key, label) in enumerate(columns):
            ax = axs[i, j]
            bounds, ticks = AXES[key]
            ax.set(xlim=bounds, ylim=(-0.03, 2.22), xticks=ticks, yticks=[])
            ax.spines["left"].set_visible(False)
            ax.axvline(0, ls=(0, (3, 2)), lw=0.6, color="#80929F")
            for y in [0, 1.13]:
                ax.axhline(y, c="#B6C1CB", lw=0.5)
            if not i:
                ax.set_title(label, fontsize=7.4, pad=3)
                if j % 2 == 0:
                    fig.text(
                        ax.get_position().x0 - 0.01,
                        0.846,
                        names[panel][0],
                        va="center",
                        ha="right",
                        fontsize=8.6,
                        weight="bold",
                    )
                    middle = (ax.get_position().x0 + axs[i, j + 1].get_position().x1) / 2
                    title = "Belief" if panel == "Simulation" else panel
                    fig.text(middle, 0.846, title, weight="bold", ha="center", va="center", fontsize=8.5)
            if j == 0:
                for y, caption in [(1.46, "Stages"), (0.33, "Difference")]:
                    ax.text(
                        -0.052,
                        y,
                        caption,
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        fontsize=6.6,
                    )
                ax.text(
                    -0.55,
                    0.5,
                    monkey,
                    transform=ax.transAxes,
                    va="center",
                    ha="center",
                    rotation=90,
                    weight="bold",
                    fontsize=8.2,
                )
            for phase, color in COLORS.items():
                row = records.loc[monkey, panel, key, phase]
                x, profile = coefficient_curve(row)
                baseline = 0 if phase == "Difference" else 1.13
                if row.low < bounds[0] or row.high > bounds[1]:
                    raise ValueError(f"Interval outside axis for {key}")
                height = baseline + 0.82 * profile
                ax.fill_between(
                    x,
                    baseline,
                    height,
                    where=(x >= row.low) & (x <= row.high),
                    fc=color,
                    alpha=0.35,
                    lw=0,
                )
                ax.plot(x, height, c=color, lw=0.93)
                ax.vlines(row.estimate, baseline, baseline + 0.82, colors=color, lw=0.75)
                if phase == "Difference":
                    ax.text(
                        row.estimate,
                        0.87,
                        stars(row.p_holm),
                        ha="center",
                        va="bottom",
                        fontsize=7.4,
                        weight="bold",
                    )
            ax.tick_params(axis="x", labelsize=6.2)
    handles = [
        Patch(
            facecolor=c + "65",
            edgecolor=c,
            lw=0.7,
            label=("Choice − Exploration" if k == "Difference" else k),
        )
        for k, c in COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.549 if joint else 0.5, 0.99),
        ncol=3,
        fontsize=7.1,
        handlelength=1.55,
        columnspacing=2.1 if joint else 1.3,
    )
    fig.text(
        0.556 if joint else 0.535,
        0.026,
        "Softmax coefficient per observed SD  ·  shaded 95% CI",
        ha="center",
        fontsize=7.2,
    )
    stem = "".join(names[key][0] for key in panels) + "_density" if joint else names[panels[0]]
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=260)
    plt.close(fig)
