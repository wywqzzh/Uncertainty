"""Figure 3 · branch coverage."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.figure3 import OUTPUT, TABLES
from scripts.plot.shared.style import MONKEYS, Panel

from ..fg_branch_exploration import plot_pair
from ..layout import canvas, decorate

PLOTS = {
    "f": ("descend", "Node reward", "P(fixate a descendant)", ("grouped_l1", "grouped_l2")),
    "g": ("gaze_share", "Relative reward", "Descendant gaze share", ("relative_l1", "relative_l2")),
    "h": ("branch_coverage", "Contrast", "P(both branches)", ("both_contrast",)),
    "i": ("both_branches", "Fixations at L2–3", "P(both branches)", ("both_length",)),
}


def detail(table, letter):
    _, xlabel, ylabel, metrics = PLOTS[letter]
    height = 98 if letter == "i" else 92
    fig = canvas(183, height)
    panel = Panel(fig, (0, 0, 183, height), letter)
    for j, condition in enumerate(CONDITIONS):
        lengths = (2, 3, 4) if condition == "No mask" else (4, 5, 6, 7)
        ticks = {
            "f": ("1–2", "3–4", "5–6"),
            "g": ("Lower", "Higher"),
            "i": tuple(map(str, lengths)),
        }[letter]
        x = np.arange(len(ticks))
        for i, subject in enumerate(MONKEYS):
            ax = panel.chart(17 + 33.55 * j, 7.5 + (42 if letter == "i" else 39) * i, 30, 33.3)
            decorate(ax, subject if not j else None, -0.46)
            ax.set(xlim=(-0.35, len(x) - 0.65), xticks=x, xticklabels=ticks)
            if letter == "g":
                ax.set(ylim=(0.15, 0.85), yticks=np.arange(2, 9) / 10)
            else:
                ax.set(ylim=(-0.025, 1.035), yticks=np.arange(6) / 5)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if not j:
                ax.set_ylabel(ylabel)
            else:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title("No mask" if not j else f"c = {condition}", fontsize=7)
            part = table[(table.subject == subject) & (table.condition == condition)]
            for level, metric in enumerate(metrics):
                data = part[part.metric == metric].set_index("group").loc[list(ticks)]
                plot_pair(ax, data, level + 1 if letter != "i" else None)
            if letter == "i":
                for k, n in enumerate(data.monkey_n):
                    ax.text(
                        k,
                        -0.182,
                        str(n),
                        ha="center",
                        va="center",
                        color="#526474",
                        fontsize=5.2,
                        transform=ax.get_xaxis_transform(),
                    )
                if not j:
                    ax.text(
                        -0.08,
                        -0.182,
                        "n",
                        ha="right",
                        va="center",
                        color="#526474",
                        fontsize=5.2,
                        transform=ax.transAxes,
                    )
            if (i, j) == {"f": (0, 1), "g": (1, 2), "i": (0, 2)}[letter]:
                ax.legend(
                    loc="lower left" if letter == "f" else "upper left",
                    fontsize=5.1,
                    handlelength=1.55,
                    labelspacing=0.25,
                    borderaxespad=0.18,
                    borderpad=0.23,
                    frameon=True,
                    facecolor="white",
                    edgecolor="none",
                    framealpha=1,
                )
    panel.text(99, height - 3.6, xlabel)
    return fig


def coverage(table):
    fig = canvas(68, 101)
    panel = Panel(fig, (0, 0, 68, 101), "h")
    for i, subject in enumerate(MONKEYS):
        ax = panel.chart(16, 3.5 + 46 * i, 50, 39.8)
        decorate(ax, subject, -0.27)
        ax.set(
            xticks=np.arange(5),
            xticklabels=CONDITIONS,
            xlim=(-0.38, 4.38),
            ylim=(-0.025, 1.035),
            yticks=np.arange(6) / 5,
            ylabel="P(both branches)",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        plot_pair(ax, table[table.subject == subject].set_index("condition").loc[list(CONDITIONS)])
        if i:
            ax.set_xlabel("Contrast")
        else:
            ax.legend(loc="upper left", fontsize=5.4)
    return fig


def supplements():
    (OUTPUT / "supp").mkdir(exist_ok=True)
    for letter, (slug, _, _, _) in PLOTS.items():
        name = f"{letter}_{slug}" + ("_by_contrast" if letter != "h" else "")
        sub = pd.read_csv(TABLES / "supp" / f"{name}.csv", dtype={"condition": str, "group": str})

        fig = coverage(sub) if letter == "h" else detail(sub, letter)
        fig.savefig(OUTPUT / "supp" / f"{name}.png", dpi=450)
        plt.close(fig)


if __name__ == "__main__":
    supplements()
