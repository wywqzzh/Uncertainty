"""Render the model diagram, validation trial and performance plots of Figure 2."""

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

from scripts.plot.shared.style import GREY, INK, TEAL, VIOLET

EDGE = "#93A6B3"
FOCUS = "#AD4160"

CERTAINTY = mpl.colors.LinearSegmentedColormap.from_list(
    "certainty", ["#F3F7F8", "#93D6CE", "#00766F"]
)


def tree(p, geometry, origin, scale, *, focus=None, certainty=None, path=()):
    """Preserve the stimulus coordinates. Node colour encodes certainty only in c."""
    xy = origin + geometry.coordinates * [scale, -scale]
    radius = 1.38 if certainty is not None else 0.74
    edges = dict(
        (child, parent) for route in geometry.paths for parent, child in zip((0, *route), route)
    )
    for child, parent in edges.items():
        highlight = child in path
        p.ax.plot(
            *xy[[parent, child]].T,
            lw=1.65 if highlight else 0.8,
            color=VIOLET if highlight else EDGE,
            zorder=1,
        )
    for j, pos in enumerate(xy):
        r = radius if j else radius * 0.53
        color, border = ("white", GREY) if j else (INK, INK)
        if j and certainty is not None:
            c = np.clip(certainty[j - 1], 0, 1)
            color, border = CERTAINTY(c), TEAL if c > 0.2 else EDGE
        if j in path:
            color = border = VIOLET
        if focus == j:
            p.ax.add_patch(Circle(pos, r + 0.66, ec=FOCUS, fc="white", lw=1, zorder=2))
        p.ax.add_patch(Circle(pos, r, fc=color, ec=border, lw=0.65, zorder=3))
        if certainty is not None and j in (2, 6, 14):
            p.text(
                *pos, str(j), size=5.15, color="white" if c > 0.6 else INK, weight="bold", zorder=4
            )


def architecture(p, example):
    """One loop for continued search and an exit for the conditional path decision."""
    geom = example["geometry"]
    for x, text in [(14, "Observe"), (38, "Bayesian update"), (82, "Choose a path")]:
        p.text(x, 6, text, size=6.8, weight="bold")
    tree(p, geom, (14, 17), 3.05, focus=example["gaze"][2])
    p.arrow((24.6, 17), (29.2, 17))
    # One six-level marginal just before directly looking at node 14.
    for i, mass in enumerate(example["belief"][2, 13]):
        x = 31.5 + i * 2.6
        height = mass * 21
        p.ax.add_patch(Rectangle((x - 1, 22 - height), 2, height, facecolor=TEAL, lw=0))
        p.text(x, 23.8, str(i + 1), 5.1)
    p.ax.plot([30.2, 45.8], [22, 22], lw=0.55, color=INK)
    p.text(38, 26.9, "Reward at node 14", size=5.55, color=GREY)
    p.arrow((46.7, 17), (50.2, 17))
    p.ax.add_patch(
        Polygon([(51, 17), (58.5, 10.5), (66, 17), (58.5, 23.5)], fc="#F2F6F8", ec=GREY, lw=0.75)
    )
    p.text(58.5, 17, "Stop?", size=6.6, weight="bold")
    p.arrow((66.5, 17), (71.8, 17), VIOLET)
    p.text(69, 14.5, "Yes", color=VIOLET, size=6.1)
    tree(p, geom, (82, 17), 3.05, path=tuple(example["chosen"]))
    p.ax.plot([58.5, 58.5, 14, 14], [23.5, 32, 32, 29.5], lw=0.8, color=TEAL)
    p.arrow((14, 29.5), (14, 23.6), TEAL)
    p.text(
        36.3,
        32,
        "Next fixation",
        color=TEAL,
        weight="bold",
        bbox=dict(fc="white", ec="none", pad=2.2),
    )
    p.text(61.2, 27.5, "No", color=TEAL, size=6.1)
