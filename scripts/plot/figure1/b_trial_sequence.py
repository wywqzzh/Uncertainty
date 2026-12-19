"""Draw Figure 1b, the sequence of displays in an illustrative masked trial."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D

from uncertainty.task import make_geometry

from .a_task_structure import (
    RED,
    TREE_CONTRAST,
    draw_gaze,
    label,
    mask,
    node_stimuli,
    save_panel,
    symbol,
)

WIDTH, HEIGHT = 183, 73
PITCH, RISE = 24.1, 5.15
SCREEN_WIDTH, SCREEN_HEIGHT = 31.8, 20.5
SHEAR = 0.38
TIME_COLOR = "#515960"
REWARD = "#087FA9"
CHOICE = (2, 6, 14)
# Screens are events. Hold requirements belong to intervals between them.
FRAMES = (
    ("Fixation", 0, 0),
    ("Free exploration", 6, 0),
    ("Refixation", 0, 0),
    ("Choice onset", 0, 0),
    ("Level 1 choice", CHOICE[0], 0),
    ("Level 2 choice", CHOICE[1], 1),
    ("Level 3 choice", CHOICE[2], 2),
)
INTERVALS = ("200 ms", "Self-paced", "300 ms", "300 ms", "300 ms", "300 ms")


def reward_drop(ax, x, y):
    points = np.array(
        [
            [0, -1.4],
            [-0.43, -0.65],
            [-1.05, -0.1],
            [-1.05, 0.43],
            [-1.05, 1.73],
            [1.05, 1.73],
            [1.05, 0.43],
            [1.05, -0.1],
            [0.43, -0.65],
            [0, -1.4],
        ]
    )
    path = Path(points + [x, y], [Path.MOVETO] + [Path.CURVE4] * 9)
    ax.add_patch(PathPatch(path, fc=REWARD, ec="none", zorder=100))


def layer(fig, order):
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal", zorder=order)
    ax.set_axis_off()
    return ax


def visible_edges(paths, depth):
    """Return parent links for the alternatives remaining after this many choices."""
    links = {}
    for path in paths:
        if tuple(path[:depth]) != CHOICE[:depth]:
            continue
        for level in range(depth, len(path)):
            links[path[level]] = path[level - 1] if level else 0
    return links


def draw_frame(fig, geometry, index, x, y):
    """Render a flat view first, then project its vector artists onto the tilted screen."""
    _, gaze, depth = FRAMES[index]
    view = (
        Affine2D()
        .scale(SCREEN_WIDTH / 90, SCREEN_HEIGHT / 58)
        .skew(0, np.arctan(SHEAR))
        .translate(x, y)
    )
    ax = layer(fig, -index)
    ax.add_patch(Rectangle((0, 0), 90, 58, fc="black", ec="#373D44", lw=0.48, zorder=0))
    locations = [45, 26] + geometry.coordinates * [11.55, -11.55]
    if index:
        edges = visible_edges(geometry.paths, depth)
        for child, parent in edges.items():
            ax.plot(*locations[[parent, child]].T, color=RED, lw=0.6, zorder=1)
        for node, reward, strokes in node_stimuli():
            if node in edges:
                pos = locations[node]
                color = "white" if node == gaze else str(TREE_CONTRAST)
                symbol(ax, pos, reward, 2.72, color, 0.52, "black")
                mask(ax, pos, 2.54, strokes, lw=0.35)
    if index in (0, 2):
        ax.add_patch(Circle(locations[0], 1.28, fc="white", ec="none", zorder=4))
        ax.add_patch(Circle(locations[0], 0.51, fc="black", ec="none", zorder=4))
    draw_gaze(
        ax,
        locations[gaze],
        origin=(45, 49.5),
        scale=1.58,
        gap=4.6 if gaze else 2.2,
        line_width=0.39,
    )
    for artist in (*ax.lines, *ax.patches):
        artist.set_transform(view + ax.transData)


def make_panel():
    geometry = make_geometry(1, layout="bhv")
    assert CHOICE in map(tuple, geometry.paths)
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    ax = layer(fig, 1)
    label(ax, 1.9, 2.45, "b", 11.9, bold=True)
    ticks = []
    for i, (title, _, _) in enumerate(FRAMES):
        x, y = 3 + i * PITCH, 4.3 + (len(FRAMES) - 1 - i) * RISE
        draw_frame(fig, geometry, i, x, y)
        label(ax, x + 11.7, y - 1.9, title, 7.85, bold=True)
        corner = y + SCREEN_HEIGHT + SCREEN_WIDTH * SHEAR
        tick = np.array([x + SCREEN_WIDTH, corner + 1.35])
        ticks.append(tick)
        ax.plot(
            [tick[0]] * 2,
            [tick[1], tick[1] + 0.9],
            color=TIME_COLOR,
            lw=0.55,
            solid_capstyle="butt",
        )

    along = np.array([PITCH, -RISE]) / np.hypot(PITCH, RISE)
    below = np.array([-along[1], along[0]])
    label(ax, ticks[0][0] - 5.1, ticks[0][1], "Time", 7.6, TIME_COLOR)
    ax.annotate(
        "",
        xy=ticks[-1] + 3 * along,
        xytext=ticks[0],
        arrowprops=dict(
            arrowstyle="-|>", lw=0.7, color=TIME_COLOR, mutation_scale=8, shrinkA=0, shrinkB=0
        ),
    )
    for x, y in ticks[-len(CHOICE) :]:
        reward_drop(ax, x, y + 2.95)
    for left, right, timing in zip(ticks[:-1], ticks[1:], INTERVALS, strict=True):
        centre = (left + right) / 2 + 2.85 * below
        ax.text(
            *centre,
            timing,
            ha="center",
            va="center",
            fontsize=7.6,
            rotation=np.degrees(np.arctan2(RISE, PITCH)),
            color="#171717"
        )
    return fig


if __name__ == "__main__":
    save_panel(make_panel, "b_trial_sequence", __doc__)
