"""Shared axis labels and rate curves for Figure 5a–d."""

CONTRASTS = ("1", "0.25", "0.125", "0.0625")
LABELS = {
    "seen": ["≤6", "7–8", "9–10", "11–12", "≥13"],
    "best": ["<9.5", "9.5–10.5", "10.5–11.5", "11.5–12.5", "≥12.5"],
}


def trace(ax, x, d, color, pred, label):
    y = d.estimate.to_numpy()
    return ax.errorbar(
        x,
        y,
        yerr=[y - d.low.to_numpy(), d.high.to_numpy() - y],
        capsize=1.5,
        color=color,
        marker="s" if pred else "o",
        mfc="white" if pred else color,
        ms=4 if pred else 3,
        lw=1.1,
        elinewidth=0.65,
        mew=0.8,
        ls="--" if pred else "-",
        label=label,
        zorder=2 if pred else 3,
    )
