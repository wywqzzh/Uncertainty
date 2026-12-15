"""Shared visual encodings and in-axes keys for the paper figures."""

from matplotlib.lines import Line2D

COLORS = {
    "reference": "#777777",
    "c1": "#0072B2",
    "c0.25": "#009E73",
    "c0.125": "#E69F00",
    "c0.0625": "#CC79A7",
}
LABELS = ("No mask", "1", "0.25", "0.125", "0.0625")
CONDITION_NAMES = dict(zip(COLORS, LABELS))
MONKEY_MARKERS = {"Xixi": "o", "Yaya": "s"}
INK = "#222222"
PAPER_MODELS = ("non_ddm_per_condition", "forgetting")
MODEL_NAMES = dict(zip(PAPER_MODELS, ("Non-DDM", "DDM")))
MODEL_LINES = dict(zip(PAPER_MODELS, ("-", "--")))


def legend(ax, handles, loc="best", ncol=1, fontsize=5.2, bbox_to_anchor=None):
    return ax.legend(
        handles=handles,
        loc=loc,
        ncol=ncol,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.92,
        fontsize=fontsize,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.7,
        labelspacing=0.25,
        borderpad=0.3,
        borderaxespad=0.35,
        bbox_to_anchor=bbox_to_anchor,
    )


def condition_handles():
    return [
        Line2D([], [], color=color, lw=1, label=CONDITION_NAMES[condition])
        for condition, color in COLORS.items()
    ]


def model_handles():
    return [
        Line2D(
            [],
            [],
            color=INK,
            lw=0.8,
            ls=MODEL_LINES[model],
            marker="o",
            ms=2.3,
            mfc="white" if model == "forgetting" else INK,
            label=MODEL_NAMES[model],
        )
        for model in PAPER_MODELS
    ]


def monkey_handles():
    return [
        Line2D([], [], color=INK, marker=marker, ls="none", ms=3, label=monkey)
        for monkey, marker in MONKEY_MARKERS.items()
    ]


def monkey_label(ax, monkey):
    ax.text(0, 1.015, monkey, transform=ax.transAxes, va="bottom", fontsize=6.3)
