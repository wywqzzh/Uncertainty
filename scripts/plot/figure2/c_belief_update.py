"""Render the model diagram, validation trial and performance plots of Figure 2."""

import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import PercentFormatter

from scripts.plot.shared.style import TEAL

from .a_model_architecture import CERTAINTY, EDGE, FOCUS, tree


def belief_sequence(p, data):
    p.text(6.5, 2.8, "Xixi   ·   c = 0.25", weight="bold", ha="left")
    p.text(31, 2.8, "Observed gaze   " + " → ".join(map(str, data["gaze"][1:])), ha="left", size=6)
    p.ax.add_patch(Circle((103, 2.8), 0.94, ec=FOCUS, fc="none", lw=0.9))
    p.text(105.6, 2.8, "Fixation", ha="left", size=6)
    p.text(139, 2.8, "Node certainty", ha="right", size=6)
    p.text(142.8, 2.8, "0", size=5.7)
    for i in range(100):
        p.ax.add_patch(Rectangle((145 + 0.31 * i, 2), 0.32, 1.6, ec="none", fc=CERTAINTY(i / 99)))
    p.ax.add_patch(Rectangle((145, 2), 31, 1.6, ec=EDGE, fc="none", lw=0.36))
    p.text(178.1, 2.8, "1", size=5.7)
    centres = np.linspace(23, 165, 5)
    for t, (x, fix) in enumerate(zip(centres, data["gaze"], strict=True)):
        if t:
            p.arrow((x - 21, 8.8), (x - 14.7, 8.8), EDGE, lw=0.65)
        title = f"Fixation {t}" if t else "Centre"
        p.text(x, 8.8, title, 6.6, weight="bold")
        tree(p, data["geometry"], (x, 20.1), 4.9, certainty=data["certainty"][t], focus=fix)
        # The small histogram tracks the same leaf throughout, including after the revisit.
        ax = p.chart(x - 11.5, 32.0, 23, 10.4)
        pmf = data["belief"][t, 13]
        ax.bar(np.arange(1, 7), pmf, width=0.74, color=TEAL, linewidth=0)
        ax.set(xlim=(0.5, 6.5), ylim=(0, 1.04), xticks=range(1, 7), yticks=[0, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(labelsize=5.4, pad=1.2, length=1.6)
        if t == 0:
            ax.set_ylabel("P(reward)", fontsize=5.8, labelpad=1)
        else:
            ax.spines["left"].set_visible(False)
            ax.tick_params(left=False, labelleft=False)
    p.text(94, 48.6, "Reward at node 14")
