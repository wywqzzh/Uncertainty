"""Compare validation predictions and the independent STOP diagnostics."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from .compare import OUT, MODELS

STYLE = dict(
    original=dict(color="#48586b", marker="o", ls="-", label="Original"),
    value_stop=dict(color="#007d78", marker="s", ls="--", label="+ Best value", mfc="white"),
)
SUBJECTS = ("Xixi", "Yaya")
LABELS = ("No mask", "1", "0.25", "0.125", "0.0625")


def grid(rows, columns, width, height):
    fig, axes = plt.subplots(rows, columns, figsize=(width, height), layout="constrained")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color="#dee6eb")
        ax.tick_params(labelsize=8)
        ax.margins(x=0.09, y=0.14)
    return fig, axes


def validation():
    metrics = [
        ("transition_top1", "Next fixation · Top 1"),
        ("choice_top1", "Path choice · Top 1"),
        ("terminal_stop_top1", "Terminal STOP"),
        ("stopping_time_nll", "Stop-time NLL"),
        ("score", "Combined NLL"),
    ]
    data = pd.read_csv(OUT / "validation.csv")
    fig, axes = grid(2, 5, 13.6, 5.1)
    for i, monkey in enumerate(SUBJECTS):
        axes[i, 0].set_ylabel(monkey, fontweight="bold")
        for j, (key, title) in enumerate(metrics):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, fontsize=10)
            for m in MODELS:
                d = (
                    data[(data.monkey == monkey) & (data.model == m)]
                    .set_index("condition")
                    .loc[list(LABELS)]
                )
                ax.plot(range(5), d[key], ms=4, lw=1.45, **STYLE[m])
            ax.set_xticks(range(5), LABELS, rotation=25, ha="right")
            if j < 3:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.supxlabel("Contrast", fontsize=10)
    fig.savefig(OUT / "validation.png", dpi=200)
    plt.close(fig)


def margins(by_length):
    fig, axes = grid(2, 5, 13.6, 5.3)
    for i, monkey in enumerate(SUBJECTS):
        axes[i, 0].set_ylabel(monkey, fontweight="bold")
        for j, label in enumerate(LABELS):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label if not j else "c = " + label, fontsize=10)
            d = by_length[
                (by_length.monkey == monkey)
                & (by_length.condition == label)
                & (by_length.n >= 50)
                & (by_length["T"] >= 1)
            ]
            ax.axhline(0, color="#bd6a37", lw=0.9, ls=":")
            for m in MODELS:
                part = d[d.model == m].sort_values("T")
                ax.plot(part["T"], part.margin, ms=4, lw=1.45, **STYLE[m])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    limits = np.array([ax.get_ylim() for ax in axes.flat])
    for ax in axes.flat:
        ax.set_ylim(limits[:, 0].min(), limits[:, 1].max() + 0.4)
    axes[0, 1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.supxlabel("Fixations at stopping", fontsize=10)
    fig.supylabel("Mean STOP log odds at stopping", fontsize=10)
    fig.savefig(OUT / "terminal_margin.png", dpi=200)
    plt.close(fig)


def value_effect():
    w = pd.read_csv(OUT / "weights.csv")
    d = pd.read_csv(OUT / "changes.csv")
    table = w[w.model == "value_stop"].merge(
        d, on=["monkey", "dataset", "condition"], validate="one_to_one"
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.15), layout="constrained")
    for ax, (field, title, scale) in zip(
        axes,
        [
            ("eta_V", "Best-value coefficient", 1),
            ("stopping_time_nll", "Stop-time NLL reduction", -1),
            ("terminal_stop_top1", "Terminal STOP change (pp)", 100),
        ],
    ):
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color="#dee6eb")
        ax.axhline(0, color="#88929a", lw=0.7)
        for monkey, color, marker in zip(SUBJECTS, ["#007d78", "#794f91"], ["o", "s"]):
            part = table[table.monkey == monkey].set_index("condition").loc[list(LABELS)]
            ax.plot(
                range(5),
                scale * part[field],
                color=color,
                marker=marker,
                ms=4.5,
                lw=1.6,
                label=monkey,
                mfc="white" if marker == "s" else color,
            )
        ax.set_xticks(range(5), LABELS, rotation=20, ha="right")
        ax.tick_params(labelsize=8)
        ax.margins(x=0.10, y=0.15)
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.supxlabel("Contrast", fontsize=10)
    fig.savefig(OUT / "value_effect.png", dpi=200)
    plt.close(fig)


def stop_parameters():
    """Show signed coefficients for the value-dependent STOP model only."""
    table = pd.read_csv(OUT / "weights.csv").query("model == 'value_stop'")
    specs = [
        ("bias", r"Bias  $b$", (-9, 0.35), [-8, -6, -4, -2, 0]),
        ("eta_N", r"Node certainty  $\eta_N$", (-0.7, 21), [0, 5, 10, 15, 20]),
        ("eta_P", r"Path certainty  $\eta_P$", (-0.07, 2.05), [0, 0.5, 1, 1.5, 2]),
        ("beta", r"Fixation count  $\beta$", (-0.016, 0.42), [0, 0.1, 0.2, 0.3, 0.4]),
        ("eta_V", r"Best path value  $\eta_V$", (-0.06, 1.52), [0, 0.3, 0.6, 0.9, 1.2, 1.5]),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(13.9, 3.22), layout="constrained")
    for ax, (key, title, limits, ticks) in zip(axes, specs):
        ax.set_title(title, fontsize=11, pad=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6ea", lw=0.6)
        ax.axhline(0, color="#84939b", lw=0.7)
        for monkey, color, marker, size, layer in (
            ("Xixi", "#007d78", "o", 4.1, 3),
            ("Yaya", "#794f91", "s", 6.0, 2),
        ):
            part = table[table.monkey == monkey].set_index("condition", verify_integrity=True)
            ax.plot(
                range(5),
                part.loc[list(LABELS), key],
                color=color,
                marker=marker,
                mfc="white" if marker == "s" else color,
                ms=size,
                mew=1.15,
                lw=1.6,
                label=monkey,
                zorder=layer,
            )
        ax.set_xticks(range(5), LABELS, rotation=25, ha="right", rotation_mode="anchor")
        ax.set_yticks(ticks)
        ax.set(xlim=(-0.32, 4.32), ylim=limits)
        ax.tick_params(labelsize=8.5, length=3)
    axes[0].set_ylabel("STOP coefficient", fontsize=10)
    axes[3].legend(loc="upper right", fontsize=9, frameon=False, handlelength=1.7)
    fig.supxlabel("Contrast", fontsize=10)
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"stop_parameters.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    validation()
    if (OUT / "weights.csv").exists():
        stop_parameters()
