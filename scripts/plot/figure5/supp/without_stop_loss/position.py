"""Separate a level-1 indicator, depth and node identity in the Mask position CPD."""

import numpy as np
import pandas as pd

from . import TABLES


def position_figure(d):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.ticker import PercentFormatter

    from scripts.plot.shared.style import INK
    from uncertainty.task import make_geometry

    g = make_geometry(1)
    cmap = LinearSegmentedColormap.from_list("rate", ["#f1f7f7", "#9fd8cf", "#15857e", "#004047"])
    norm = Normalize(0, 0.52)
    labels = ["Where did the last fixation land?", "How often did a fixation end the search?"]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.13, top=0.91, hspace=0.08, wspace=0.05)
    for row, monkey in enumerate(["Xixi", "Yaya"]):
        a = d.loc[d.monkey == monkey].set_index("subset")
        for col, key in enumerate(["fraction_of_stops", "stop_rate"]):
            ax = axes[row, col]
            ax.set(xlim=(-3.5, 3.5), ylim=(-1.99, 1.99), aspect="equal")
            ax.axis("off")
            if not row:
                ax.set_title(labels[col], weight="bold", fontsize=12, color=INK, pad=10)
            if not col:
                ax.text(
                    -0.04,
                    0.5,
                    monkey,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    weight="bold",
                    size=13,
                    color=INK,
                )
            xy = g.coordinates
            for j in range(1, 15):
                ax.plot(*xy[[j, (j - 1) // 2]].T, color="#9AAFB6", lw=1.8, zorder=1)
            ax.scatter(0, 0, c="white", s=45, edgecolor=INK, zorder=2)
            for j, (x, y) in enumerate(xy[1:], start=1):
                v = a.loc[f"node_{j}", key]
                ax.add_patch(
                    plt.Circle(
                        (x, y),
                        0.409,
                        facecolor=cmap(norm(v)),
                        edgecolor="#b9cccc",
                        lw=0.5,
                        zorder=2,
                    )
                )
                color = INK if v < 0.28 else "white"
                ax.text(x, y + 0.135, str(j), ha="center", va="center", color=color, fontsize=8)
                ax.text(
                    x,
                    y - 0.10,
                    f"{v:.1%}",
                    ha="center",
                    va="center",
                    color=color,
                    weight="bold",
                    fontsize=9.2,
                )
    cax = fig.add_axes([0.32, 0.071, 0.39, 0.019])
    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=np.arange(0, 0.51, 0.1),
        format=PercentFormatter(1, decimals=0),
    ).outline.set_visible(False)
    return fig


def draw():
    import matplotlib.pyplot as plt

    from . import FIGURES

    fig = position_figure(pd.read_csv(TABLES / "position_rates.csv"))
    FIGURES.mkdir(exist_ok=True, parents=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"e_position.{ext}", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    draw()
