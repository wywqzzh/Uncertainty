"""Shared axis labels and rate curves for Figure 5a–d."""

from scripts.shared.style import SOURCES

CONTRASTS = ("1", "0.25", "0.125", "0.0625")


def trace(ax, x, d, pred):
    label, color, marker = SOURCES["belief_search" if pred else "monkey"]
    y = d.estimate.to_numpy()
    return ax.errorbar(
        x,
        y,
        yerr=[y - d.low.to_numpy(), d.high.to_numpy() - y],
        capsize=1.5,
        color=color,
        marker=marker,
        mfc="white" if pred else color,
        ms=4 if pred else 3,
        lw=1.1,
        elinewidth=0.65,
        mew=0.8,
        ls="--" if pred else "-",
        label=label,
        zorder=2 if pred else 3,
    )
