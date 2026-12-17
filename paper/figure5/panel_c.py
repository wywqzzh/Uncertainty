"""Figure 5c. Frozen STOP sensitivity and refitted partial deviance explained."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import CONDITIONS, INK, PLOT_STYLE, TEAL, VIOLET

from .panels_ab import OUTPUT
from .stop_ablation import CSV, METHODS, STEM, analyze
from .stop_events import SUBJECTS
from .stop_mechanisms import deviance_reduction

STYLES = {
    "policy_node": ("Policy-weighted node certainty", TEAL),
    "time": ("Time", "#CC5811"),
    "max_path": ("Max. path certainty", VIOLET),
}
TITLES = {"frozen": "Fixed weights · mean replacement", "refit": "Refitted STOP · feature removal"}


def label(x, method):
    if method == "refit":
        return "≈0%" if abs(x) < 0.005 else f"{x:.2f}%".replace("-", "−")
    return "≈0" if abs(x) < 0.0005 else f"{x:.3f}".replace("-", "−")


def draw(data):
    """Rows compare monkeys, columns compare ablations, groups compare conditions."""
    out = OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    table = data.set_index(["monkey", "method", "term", "condition"], verify_integrity=True)
    frozen = data.method.eq("frozen")
    expected = np.where(
        frozen,
        data.nll_without - data.nll_full,
        deviance_reduction(data.nll_full, data.nll_without),
    )
    np.testing.assert_allclose(data.estimate, expected, atol=1e-9, rtol=0)
    centers = np.arange(len(CONDITIONS))
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.55, 5.46), sharex="col")
        fig.text(0.009, 0.984, "c", va="top", fontsize=12, weight="bold")
        fig.subplots_adjust(
            left=0.119, right=0.982, top=0.924, bottom=0.104, hspace=0.145, wspace=0.24
        )
        for row, monkey in enumerate(SUBJECTS):
            for col, method in enumerate(METHODS):
                ax = axes[row, col]
                limit, ticks = (
                    (4.3, [0, 1, 2, 3, 4])
                    if method == "frozen"
                    else (50.5, [0, 10, 20, 30, 40, 50])
                )
                ax.set(
                    xlim=(-0.02 * limit, limit),
                    ylim=(4.49, -0.49),
                    xticks=ticks,
                    yticks=centers,
                    yticklabels=CONDITIONS,
                )
                ax.tick_params(axis="y", length=0, labelsize=7.0, pad=5)
                ax.tick_params(axis="x", labelsize=6.9)
                ax.spines["left"].set_position(("data", 0))
                ax.spines["left"].set_color("#728493")
                ax.spines["left"].set_zorder(1)
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#e2e8ec", lw=0.45)
                for y in centers[:-1] + 0.5:
                    ax.axhline(y, color="#e2e8ec", lw=0.45, zorder=0)
                if row == 0:
                    ax.set_title(TITLES[method], fontsize=8.3, pad=7)
                else:
                    xlabel = (
                        "STOP NLL reduction (nats per trial)"
                        if method == "frozen"
                        else "Partial deviance explained (%)"
                    )
                    ax.set_xlabel(xlabel, fontsize=7.4, labelpad=4)
                if col == 0:
                    ax.set_ylabel(monkey, fontsize=9.0, weight="bold", labelpad=7)
                for k, (term, (name, color)) in enumerate(STYLES.items()):
                    d = (
                        table.loc[(monkey, method, term, slice(None)), :]
                        .droplevel(["monkey", "method", "term"])
                        .loc[list(CONDITIONS)]
                    )
                    y = centers + (k - 1) * 0.247
                    ax.barh(y, d.estimate, height=0.204, color=color, label=name, zorder=2)
                    ax.hlines(y, d.low, d.high, lw=0.74, color=INK, zorder=3)
                    for ends in (d.low, d.high):
                        ax.vlines(ends, y - 0.058, y + 0.058, lw=0.68, color=INK, zorder=3)
                    for pos, r in zip(y, d.itertuples(), strict=True):
                        inside = r.high > 0.866 * limit
                        ax.text(
                            0.025 * limit if inside else max(r.high, 0) + 0.019 * limit,
                            pos,
                            label(r.estimate, method),
                            ha="left",
                            va="center",
                            fontsize=5.7,
                            color="white" if inside else color,
                            zorder=4,
                        )
        axes[0, 0].legend(
            loc="upper right",
            fontsize=6.05,
            handlelength=1.2,
            handletextpad=0.5,
            labelspacing=0.27,
            borderaxespad=0.35,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=1,
        )
        for fmt in ("png", "pdf"):
            fig.savefig(out / f"{STEM}.{fmt}", dpi=360, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use saved validation estimates")
    args = parser.parse_args()
    data = pd.read_csv(CSV) if args.plot_only else analyze()
    register_fonts()
    draw(data)


if __name__ == "__main__":
    main()
