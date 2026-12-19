"""Standalone validation figures. No model or data loader runs from this entry point."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from scripts.plot.shared.style import CHANCE, GREY, GRID, INK, TEAL, VIOLET

from . import FIGURES, TABLES

MONKEYS = ("Xixi", "Yaya")
MAIN = TABLES / "seed_1234"
STYLES = [(TEAL, "o", "Without STOP loss"), (VIOLET, "s", "With STOP loss")]


def show_interval(ax, x, df, term, color, marker, **kw):
    y = df[term].to_numpy()
    err = np.vstack([y - df[term + "_low"], df[term + "_high"] - y])
    ax.errorbar(
        x, y, yerr=err, fmt=marker, color=color, capsize=2.8, ms=5, lw=1.7, elinewidth=1.1, **kw
    )


def save(fig, stem, title, note, styles=None):
    fig.text(0.02, 0.953, title, ha="left", va="top", size=15, weight="bold")
    fig.text(0.02, 0.027, note, ha="left", va="bottom", size=8.7, color=GREY)
    if styles:
        handles = [
            Line2D([], [], marker=m, color=c, lw=1.7, ls=ls, label=label)
            for (c, m, label), ls in zip(styles, ["-", "--"])
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=2, frameon=False
        )
    FIGURES.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{ext}", dpi=220)
    plt.close(fig)


def axes():
    f, axs = plt.subplots(1, 2, figsize=(10, 4.65))
    f.subplots_adjust(left=0.084, right=0.978, top=0.74, bottom=0.205, wspace=0.22)
    for ax, m in zip(axs, MONKEYS):
        ax.set_title(m, weight="bold", size=12, pad=9)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    return f, axs


def discrimination():
    d = pd.read_csv(MAIN / "ranking.csv", dtype={"condition": str})
    f, axs = axes()
    levels = ["reference", "1", "0.25", "0.125", "0.0625"]
    styles = [(TEAL, "o", "I/D AUC"), (GREY, "s", "ROC-AUC")]
    for ax, m in zip(axs, MONKEYS):
        a = d[(d.monkey == m) & (d.score == "negative_u")].set_index("condition").loc[levels]
        ax.axhline(0.5, ls=":", color=CHANCE)
        for i, (term, (color, marker, _)) in enumerate(zip(["id", "roc"], styles)):
            show_interval(ax, np.arange(5), a, term, color, marker, ls="--" if i else "-")
        ax.set_xticks(range(5), ["No mask", *levels[1:]])
        ax.set(xlim=(-0.37, 4.37), ylim=(0.44, 0.96), xlabel="Contrast")
    axs[0].set_ylabel("AUC")
    save(
        f,
        "a_direct",
        "Can uncertainty alone distinguish stopping from continuing?",
        "Score = −U. I/D AUC compares decisions at the same fixation count. Bars show 95% intervals. The dotted line marks chance.",
        styles,
    )


def improvement():
    d = pd.read_csv(MAIN / "regression.csv")
    f, axs = plt.subplots(1, 2, figsize=(10, 4.25))
    f.subplots_adjust(left=0.257, right=0.975, top=0.746, bottom=0.26, wspace=0.17)
    for ax, m in zip(axs, MONKEYS):
        a = d[d.monkey == m]
        ax.set_title(m, weight="bold", pad=8)
        ax.axvline(0, ls=":", color=GREY)
        for y, (scope, source, base, alt, c) in enumerate(
            [
                ("no_mask", "no_stop", "controls", "dynamic", TEAL),
                ("mask", "joint", "controls", "dynamic", VIOLET),
                ("mask", "no_stop", "static", "both", TEAL),
                ("mask", "no_stop", "controls", "dynamic", TEAL),
            ]
        ):
            r = a[
                (a.scope == scope)
                & (a.source == source)
                & (a.base == base)
                & (a.alternative == alt)
            ].iloc[0]
            ax.plot([r.delta_low975, r.delta_high975], [y, y], color=c, lw=1.8)
            ax.plot(r.delta, y, "s" if c == VIOLET else "o", color=c, ms=6)
            ax.annotate(
                f"{r.delta:+.4f}",
                (r.delta, y),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                size=9,
                color=c,
                weight="bold",
            )
        ax.axhline(0.5, color=GRID, lw=0.8)
        ax.set_yticks(
            range(4),
            (
                ["No mask", "Mask, with STOP loss", "Mask + static control", "Mask"]
                if ax == axs[0]
                else [""] * 4
            ),
        )
        ax.set(ylim=(-0.48, 3.65), xlim=(-0.036, 0.285), xlabel="NLL reduction per trial")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines["left"].set_visible(False)
    save(
        f,
        "b_increment",
        "Does policy-weighted uncertainty improve stop prediction?",
        "Each comparison adds U to a refitted regression. Positive values indicate lower validation loss. Bars show 97.5% paired intervals.",
        STYLES,
    )


def high_value():
    d = pd.read_csv(MAIN / "high_value.csv")
    f, axs = axes()
    for ax, m in zip(axs, MONKEYS):
        for i, (name, (color, marker, _)) in enumerate(zip(["no_stop", "joint"], STYLES)):
            a = d[(d.monkey == m) & (d.source == name) & (d.scope == "own")].sort_values("bin")
            if a.retained.iloc[0]:
                show_interval(ax, range(3), a, "rate", color, marker, ls="--" if i else "-")
        ax.set_xticks(range(3), ["< 0.4", "0.4 to < 0.6", "≥ 0.6"])
        ax.set(xlim=(-0.22, 2.22), ylim=(0, 0.72), xlabel="Policy-weighted node uncertainty")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axs[0].set_ylabel("Observed stop probability")
    save(
        f,
        "c_high_value",
        "Stopping after a high-value path becomes sufficiently certain",
        "Mask only. Each fit defines its own eligible decisions. Rates match contrast, fixation count and value band. Bars show 95% intervals.",
        STYLES,
    )


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "text.color": INK,
            "ytick.color": INK,
            "xtick.color": INK,
            "axes.labelcolor": INK,
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )
    discrimination()
    improvement()
    high_value()
