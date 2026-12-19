"""Observed and simulated downward gaze choices, conditional on entering a direct child."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr

from scripts.plot.shared.style import CHANCE, DASH, PLOT_STYLE, TEAL, register_fonts

from . import OUTPUT as FIG
from . import TABLES as DATA

STYLES = {
    "left_new": ("Left unvisited only", TEAL, "o"),
    "same": ("Same visit status", "#697784", "s"),
    "right_new": ("Right unvisited only", "#CF660C", "^"),
}


PANELS = ("a_visit_history", "b_belief_entropy")
VISITS = ("left_less", "equal", "right_less")


def styles_for(belief):
    styles = STYLES
    if belief:
        styles = {
            "left_high": ("Higher entropy on left", TEAL, "o"),
            "similar": ("Similar entropy", "#697784", "s"),
            "right_high": ("Higher entropy on right", "#CF660C", "^"),
        }
    return styles


def legend_handles(belief):
    return [
        Line2D([], [], color=c, marker=m, lw=1.1, ms=3.6, label=label)
        for label, c, m in styles_for(belief).values()
    ]


def draw_curve_panel(ax, monkey, points, fits, *, belief, show_xlabel=True, fine=False):
    styles = styles_for(belief)
    xlabel = (
        "Expected reward difference (left − right)"
        if belief
        else "Reward difference (left − right)"
    )
    ticks = np.arange(-2, 3)
    labels = (
        ["≤−1.5", "(−1.5,\n−0.5)", "[−0.5,\n0.5]", "(0.5,\n1.5)", "≥1.5"]
        if belief
        else ["≤−2", "−1", "0", "1", "≥2"]
    )
    if fine:
        ticks = np.arange(-5, 6)
        labels = [str(i).replace("-", "−") for i in ticks]
    if show_xlabel:
        ax.set_xlabel(xlabel)
    ax.set(
        xlim=(ticks[0] - 0.42, ticks[-1] + 0.42),
        ylim=(-0.055, 1.055),
        xticks=ticks,
        xticklabels=labels,
        yticks=np.linspace(0, 1, 5),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.axvline(0, color="#D2DCE2", lw=0.55, ls=":")
    ax.axhline(0.5, color=CHANCE, lw=0.55, ls=DASH)
    for group, (_, color, marker) in styles.items():
        d = points[(points.monkey == monkey) & (points.group == group)].sort_values("bucket")
        coef = (
            fits[(fits.monkey == monkey) & (fits.specification == group)].set_index("term").estimate
        )
        # All groups share the bin centres. Map only the display coordinate,
        # preserving the probit prediction at each group's actual mean gap.
        x = np.linspace(d.bucket.min(), d.bucket.max(), 121)
        gap = PchipInterpolator(d.bucket, d.x)(x)
        ax.plot(x, ndtr(coef["const"] + coef["gap"] * gap), lw=1.1, color=color)
        if fine:
            # Draw sparse cells hollow. No point or interval is imputed for empty bins.
            ax.vlines(d.bucket, d.lo, d.hi, lw=0.65, color=color, zorder=3)
            for bound in (d.lo, d.hi):
                ax.hlines(bound, d.bucket - 0.085, d.bucket + 0.085, color=color, lw=0.65)
            for sparse, part in d.groupby(d.n < 20):
                ax.plot(
                    part.bucket,
                    part.rate,
                    marker=marker,
                    ls="none",
                    ms=3.8,
                    mfc="white" if sparse else color,
                    mec=color if sparse else "white",
                    mew=0.85 if sparse else 0.4,
                    zorder=4,
                )
            continue
        ax.errorbar(
            d.bucket,
            d.rate,
            yerr=[d.rate - d.lo, d.hi - d.rate],
            marker=marker,
            linestyle="none",
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.4,
            ms=4.2,
            capsize=1.7,
            elinewidth=0.65,
            zorder=4,
        )


def curve_tables(data, belief, simulated, choice, *, fine=False):
    if not choice:
        folder = data / "simulation" if simulated else data
        prefix = "belief_" if belief else ""
        return (pd.read_csv(folder / f"{prefix}{stem}.csv") for stem in ("points", "probit"))

    def subset(stem):
        path = data / "choice" / f"{stem}.csv"
        if fine and stem == "points":
            path = data / "supp/d_choice_width1.csv"
        df = pd.read_csv(path)
        source = "simulation" if simulated else "monkey"
        return df[(df.panel == PANELS[belief]) & (df.source == source)]

    points, fits = subset("points"), subset("probit")
    if not belief:
        # Share the colors of 4a but keep visit counts distinct from binary visit status.
        keys = dict(zip(VISITS, styles_for(False)))
        points = points.assign(group=points.group.map(keys))
        fits = fits.assign(specification=fits.specification.map(keys))
    return points, fits


def render(data=DATA, output=FIG, *, choice=False, fine=False):
    """Use the same layout for the exploration and final choice comparisons."""
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(236 / 25.4, 102 / 25.4), sharey=True)
        fig.subplots_adjust(
            left=0.076, right=0.988, bottom=0.148, top=0.843, wspace=0.123, hspace=0.18
        )
        for col, (belief, simulated) in enumerate(
            ((False, False), (False, True), (True, False), (True, True))
        ):
            points, fits = curve_tables(data, belief, simulated, choice, fine=fine)
            for row, monkey in enumerate(("Xixi", "Yaya")):
                ax = axes[row, col]
                draw_curve_panel(
                    ax, monkey, points, fits, belief=belief, show_xlabel=False, fine=fine
                )
                ax.tick_params(axis="y", labelsize=6.9)
                if col == 0:
                    ax.set_ylabel("P(choose left)" if choice else "P(fixate left)")
                    ax.text(
                        -0.293,
                        0.5,
                        monkey,
                        rotation=90,
                        ha="center",
                        va="center",
                        weight="bold",
                        transform=ax.transAxes,
                        fontsize=7.5,
                    )
                if row == 0:
                    ax.set_title("Belief" if simulated else "Monkey", fontsize=7.3)
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ax.tick_params(axis="x", labelsize=6.6)
        for start, belief in [(0, False), (2, True)]:
            middle = (axes[0, start].get_position().x0 + axes[0, start + 1].get_position().x1) / 2
            handles = legend_handles(belief)
            if choice and not belief:
                labels = ("Left visited less", "Equal visits", "Right visited less")
                for handle, label in zip(handles, labels):
                    handle.set_label(label)
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(middle, 0.988),
                ncol=3,
                fontsize=7,
                columnspacing=1.45,
            )
            fig.text(
                middle,
                0.025,
                ("Expected reward" if belief else "Reward") + " difference (left − right)",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )
        stem = "d_choice_comparison" if choice else "a_sibling_comparison"
        if fine:
            stem = "d_choice_width1"
            output = output / "supp"
        fig.text(0.012, 0.979, stem[0], weight="bold", va="top", fontsize=10.5)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / f"{stem}.pdf")
        fig.savefig(output / f"{stem}.png", dpi=320)
        plt.close(fig)
