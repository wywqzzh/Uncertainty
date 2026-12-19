"""Figure 5 supplements for stopping predicted from frozen gaze and choice features."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from scripts.plot.shared.style import DASH, GREY, GRID, INK, MONKEYS, PLOT_STYLE, register_fonts

from .. import OUTPUT, TABLES
from .stop_cpd import LABELS, number

OUT = OUTPUT / "supp"
DATA = TABLES / "supp"
TRANSFER = "c_stop_without_stop_loss"
POSITION = "c_stop_position"
HIGH = "d_high_value_without_stop_loss"
AUC = ["Contrast", "Contrast and count", "Contrast, count and node"]
GAIN = ["14 controls", "14 controls + count × node", "14 controls + static policy"]
FILES = [TRANSFER, TRANSFER + "_cpd", TRANSFER + "_seeds", POSITION, HIGH]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def forest(fig, cpd):
    y = np.arange(15) + np.repeat([1, 2, 3], [8, 2, 5])
    labels = {
        **LABELS,
        "policy_node": "Policy-weighted node uncertainty",
        "time": "Contrast × fixation count",
        "node": "Current fixation node",
        "best": "Highest expected path value",
        "gap": "Top-two path value gap",
    }
    fig.text(0.011, 0.962, "a", size=11, weight="bold")
    fig.text(0.044, 0.962, "Predictors of stopping", size=9, weight="bold")
    handles = [
        Line2D([], [], ls="", marker=shape, color=color, ms=4, label=monkey)
        for monkey, (color, shape) in MONKEYS.items()
    ]
    handles.append(
        Line2D(
            [], [], ls="", marker="D", ms=3, mfc="white", mec=GREY, label="Joint fit (reference)"
        )
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.998, 0.992),
        frameon=False,
        ncol=3,
        fontsize=7,
        handletextpad=0.25,
        columnspacing=1.2,
    )
    for i, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
        ax = fig.add_axes([0.231 + 0.386 * i, 0.352, 0.207, 0.55])
        ax.set(xlim=(-1, 22), ylim=(17.65, -0.6), xticks=[0, 5, 10, 15, 20], yticks=[])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Validation CPD (%)", fontsize=7.4)
        ax.set_title(monkey, color=color, fontsize=8.8, pad=6)
        ax.tick_params(axis="x", labelsize=6.8)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.axvline(0, lw=0.7, color=GREY)
        ax.text(
            1.79,
            1.02,
            "No STOP loss · CPD [95% CI] (%)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            size=6.5,
            weight="bold",
        )
        for start, title in [
            (0, "Search progress and history"),
            (8, "Path value"),
            (10, "Uncertainty and certainty"),
        ]:
            row = y[start] - 1
            ax.axhspan(
                row - 0.43,
                row + 0.43,
                xmin=-1.07 if not i else -0.04,
                xmax=1.82,
                color="#edf2f5",
                lw=0,
                clip_on=False,
                zorder=2,
            )
            if not i:
                ax.text(
                    -1.035,
                    row,
                    title,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    size=7.2,
                    weight="bold",
                )
        sub = cpd[(cpd.monkey == monkey) & (cpd.fit_seed == 1234)]
        d = sub[sub.source == "no_stop"].set_index("term").loc[list(labels)]
        old = sub[sub.source == "joint"].set_index("term").loc[list(labels)]
        ax.hlines(y - 0.12, d.low_pct, d.high_pct, lw=1.2, color=color, zorder=3)
        ax.plot(
            d.cpd_pct, y - 0.12, marker, ms=3.5 if not i else 3.15, mew=0, color=color, zorder=4
        )
        ax.plot(old.cpd_pct, y + 0.18, "D", ms=2.4, mew=0.65, mec=GREY, mfc="white", zorder=3)
        for pos, (term, r) in zip(y, d.iterrows(), strict=True):
            bold = term in ("policy_node", "node")
            text = dict(
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                weight="bold" if bold else "normal",
            )
            if not i:
                ax.text(-0.045, pos, labels[term], size=6.9, **text)
            ax.text(
                1.79,
                pos,
                f"{number(r.cpd_pct)}  [{number(r.low_pct)}, {number(r.high_pct)}]",
                size=6.8,
                color=color if bold else INK,
                **text,
            )


def evidence(table, cpd):
    fig = plt.figure(figsize=(8.85, 7.05))
    forest(fig, cpd)
    for i, (metric, order, title) in enumerate(
        [("AUC", AUC, "Matched stop–continue pairs"), ("NLL", GAIN, "Gain from adding uncertainty")]
    ):
        left = 0.011 + 0.493 * i
        fig.text(left, 0.246, "bc"[i], size=11, weight="bold")
        fig.text(left + 0.033, 0.246, title, size=8.5, weight="bold")
        ax = fig.add_axes([0.19 + 0.515 * i, 0.075, 0.276, 0.144])
        ax.set(ylim=(2.5, -0.5), yticks=range(3), yticklabels=order)
        ax.tick_params(axis="y", length=0, labelsize=6.85)
        ax.tick_params(axis="x", labelsize=6.6)
        ax.set_xlim((-0.005, 0.103) if i else (0.475, 0.975))
        ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.1] if i else [0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_xlabel("Validation NLL reduction (nats/trial)" if i else "AUC of −U", fontsize=7.3)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", lw=0.55, color=GRID)
        ax.axvline(0 if i else 0.5, lw=0.75, color=GREY, ls=":")
        for j, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
            d = (
                table[(table.metric == metric) & (table.monkey == monkey)]
                .set_index("control")
                .loc[order]
            )
            pos = np.arange(3) + 0.32 * (j - 0.5)
            ax.hlines(pos, d.low, d.high, lw=1.2, color=color)
            ax.plot(d.estimate, pos, marker, ms=3.5 if not j else 3.15, mew=0, color=color)
            for k, (_, r) in enumerate(d.iterrows()):
                ax.text(
                    r.high + (0.003 if i else 0.014),
                    pos[k],
                    f"{r.estimate:.4f}" if i else f"{r.estimate:.3f}",
                    color=color,
                    va="center",
                    size=6.6,
                )
    save(fig, TRANSFER)


def position(table):
    from .without_stop_loss.position import position_figure

    fig = position_figure(table)
    for i, ax in enumerate(fig.axes[:2]):
        ax.set_title(
            ["Distribution of final fixations", "Stop probability after fixation"][i],
            fontsize=12,
            pad=9,
        )
        ax.text(-0.025, 1.04, "ab"[i], transform=ax.transAxes, weight="bold", size=14)
    for ax in fig.axes[:4]:
        for text in ax.texts:
            if text.get_text() in MONKEYS:
                text.set_color(MONKEYS[text.get_text()][0])
    fig.axes[-1].tick_params(labelsize=9)
    save(fig, POSITION)


def high_value(table):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.94))
    fig.subplots_adjust(left=0.1, bottom=0.208, right=0.973, top=0.786, wspace=0.29)
    for i, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
        ax = axes[i]
        ax.set_title(monkey, color=color, fontsize=8.7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set(ylim=(0, 0.85), xlim=(-0.22, 2.22), yticks=np.arange(0, 0.81, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(range(3), ["<0.4", "0.4 to <0.6", "≥0.6"])
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Policy-weighted node uncertainty", size=7.5)
        if not i:
            ax.set_ylabel("Observed stop probability", size=7.5)
        for source in ["no_stop", "joint"]:
            ref = source == "joint"
            d = table[
                (table.monkey == monkey) & (table.source == source) & (table.scope == "shared")
            ].sort_values("bin")
            ax.errorbar(
                d.bin,
                d.rate,
                yerr=[d.rate - d.rate_low, d.rate_high - d.rate],
                color=GREY if ref else color,
                marker="D" if ref else marker,
                ms=3.4 if ref else 4,
                ls=DASH if ref else "-",
                mfc="white" if ref else color,
                lw=1.15,
                mew=0.8,
                capsize=1.7,
                elinewidth=0.8,
            )
    handles = [
        Line2D([], [], color=color, marker=shape, label=f"{monkey}, no STOP loss", ms=4)
        for monkey, (color, shape) in MONKEYS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=GREY,
            ls=DASH,
            marker="D",
            mfc="white",
            ms=3.4,
            label="Joint fit (reference)",
        )
    )
    fig.legend(handles=handles, ncol=3, frameon=False, fontsize=7, loc="upper center")
    save(fig, HIGH)


def main():

    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        tables = [pd.read_csv(DATA / f"{stem}.csv") for stem in FILES]
        evidence(tables[0], tables[1])
        position(tables[3])
        high_value(tables[4])


if __name__ == "__main__":
    main()
