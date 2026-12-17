"""Compare all ten validation conditions, with the original STOP variants as references."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from analysis.value_stop.plot import grid, SUBJECTS, LABELS
from .compare import OUT

STYLES = {
    "original": dict(label="Original", color="#3f505c", marker="o", ls="-", ms=5.3),
    "value_stop": dict(
        label="Original + value", color="#018477", marker="s", ls="--", mfc="white", ms=3.2
    ),
    "best_path_stop": dict(label="Path-based STOP", color="#bd5525", marker="^", ls="-", ms=4.6),
}


def plot():
    metrics = [
        ("fixation_top1", "Fixation accuracy"),
        ("choice_top1", "Choice accuracy"),
        ("terminal_stop_top1", "Terminal STOP"),
        ("id_auc", "I/D AUC"),
        ("stopping_time_nll", "Stop-time NLL"),
        ("tv", "Fixation count TV"),
    ]
    data = pd.read_csv(OUT / "validation.csv")
    fig, axes = grid(2, len(metrics), 14.2, 5.4)
    for i, subject in enumerate(SUBJECTS):
        axes[i, 0].set_ylabel(subject, fontweight="bold", fontsize=10)
        for j, (key, label) in enumerate(metrics):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(label, fontsize=10)
            for model, style in STYLES.items():
                d = data[(data.monkey == subject) & (data.model == model)].set_index("condition")
                ax.plot(range(5), d.loc[list(LABELS), key], lw=1.3, **style)
            ax.set_xticks(range(5), LABELS, rotation=30, ha="right")
            if j < 3:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if j == 2:
                ax.set_ylim(0, 1)
    a = axes[0, 1]
    lo, hi = a.get_ylim()
    a.set_ylim(lo, hi + 0.37 * (hi - lo))
    a.legend(loc="upper right", frameon=False, fontsize=7)
    fig.supxlabel("Contrast", fontsize=10)
    fig.savefig(OUT / "validation.png", dpi=210, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
