"""Draw the reward tree and viewing conditions for Figure 1a in physical units."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path as DrawingPath

from uncertainty.paths import FIGURES
from uncertainty.task import make_geometry

OUTPUT = FIGURES / "paper" / "figure1"
WIDTH, HEIGHT = 89, 65
# Node order 1..14 in the supplied task example. Centre 0 has no reward.
REWARDS = (4, 2, 1, 2, 2, 4, 2, 1, 2, 2, 4, 4, 2, 5)
FIXATED_NODE = 2
TREE_CONTRAST = 0.25
CONTRASTS = (None, 1, 0.25, 0.125, 0.0625)
GAZE = "#B5B5B5"
RED = "#C92626"
INK = "#171717"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "figure1a",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}
# Mask strokes relative to the triangle radius, identical across contrast levels.
MASK = np.array(
    [
        [-1.12, -0.55, -1.02, 0.68],
        [-0.80, -0.16, -0.30, -1.36],
        [0.11, -1.19, 1.14, -0.16],
        [0.11, 0.02, 1.42, 0.23],
        [-0.74, 1.15, 0.78, 0.87],
    ]
)


def label(ax, x, y, s, size=6.5, color=INK, bold=False):
    ax.text(
        x,
        y,
        s,
        ha="center",
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        zorder=5,
    )


def symbol(ax, xy, reward, radius, color, lw, fill="none"):
    """Reward 1..6 corresponds to star, triangle, circle, half-disc, diamond, pentagon."""
    x, y = xy
    style = dict(edgecolor=color, facecolor=fill, lw=lw, joinstyle="miter", zorder=3)
    if reward == 3:
        patch = Circle(xy, radius * 0.92, **style)
    elif reward == 4:
        patch = Wedge((x, y + 0.45 * radius), radius, 180, 360, **style)
    else:
        n = {1: 10, 2: 3, 5: 4, 6: 5}[reward]
        theta = 2 * np.pi * np.arange(n) / n
        r = np.full(n, float(radius))
        if reward == 1:
            r[1::2] *= 0.45
        vertices = np.column_stack((r * np.sin(theta), -r * np.cos(theta)))
        vertices[:, 1] -= (vertices[:, 1].min() + vertices[:, 1].max()) / 2
        patch = Polygon(vertices + xy, closed=True, **style)
    ax.add_patch(patch)


def mask(ax, xy, radius, strokes=MASK, *, lw=0.69):
    for start, end in radius * strokes.reshape(-1, 2, 2) + xy:
        ax.plot(*np.stack((start, end)).T, color="white", lw=lw, solid_capstyle="butt", zorder=4)


def draw_gaze(ax, target, *, origin=(46.25, 38.8), scale=1.0, gap=4.6, line_width=0.5):
    """Two small outline eyes with dashed sight lines to the fixated symbol."""
    shape = np.array(
        [
            [-2, 0],
            [-0.82, -1.45],
            [0.82, -1.45],
            [2, 0],
            [0.82, 1.45],
            [-0.82, 1.45],
            [-2, 0],
            [0, 0],
        ]
    )
    codes = [DrawingPath.MOVETO] + [DrawingPath.CURVE4] * 6 + [DrawingPath.CLOSEPOLY]
    for offset in (-2.85, 2.85):
        eye = np.array(origin) + [offset * scale, 0]
        direction = (target - eye) / np.linalg.norm(target - eye)
        outline = DrawingPath(eye + scale * shape, codes)
        ax.add_patch(PathPatch(outline, fc="none", ec=GAZE, lw=line_width * 1.12, joinstyle="round"))
        iris = eye + 0.28 * scale * direction
        ax.add_patch(Circle(iris, 0.52 * scale, fc=GAZE, ec="none"))
        ax.add_patch(Circle(iris, 0.28 * scale, fc="black", ec="none"))
        start = eye + 2.25 * scale * direction
        end = target - gap * direction
        ax.plot(*np.stack((start, end)).T, color=GAZE, lw=line_width, linestyle=(0, (3.5, 3)))


def node_stimuli():
    """Generate the same masks for every view of this example tree."""
    rng = np.random.default_rng(1234)
    for node, reward in enumerate(REWARDS, 1):
        # Node 2 uses the legend's mask. Fixation changes only the symbol luminance.
        strokes = MASK
        if node != 2:
            angle = rng.uniform(0, 2 * np.pi)
            rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            strokes = MASK.reshape(-1, 2) @ rot + rng.uniform(-0.16, 0.16, (10, 2))
        yield node, reward, strokes


def draw_tree(ax, geometry):
    centre = np.array([46.25, 23.6])
    locations = centre + np.array([11.55, -11.55]) * geometry.coordinates
    ax.add_patch(Rectangle((4, 0.7), 84.5, 45.8, color="black", lw=0))
    parents = {child: parent for path in geometry.paths for parent, child in zip((0, *path), path)}
    for node, parent in parents.items():
        start, end = locations[[parent, node]]
        ax.plot(
            *np.stack((start, end)).T,
            color=RED,
            lw=1.3,
            solid_capstyle="round",
            zorder=2,
        )
    ax.add_patch(Circle(centre, 0.92, fc="white", ec="none", zorder=4))
    ax.add_patch(Circle(centre, 0.29, fc="black", ec="none", zorder=4))
    for node, reward, strokes in node_stimuli():
        pos = locations[node]
        luminance = "white" if node == FIXATED_NODE else str(TREE_CONTRAST)
        symbol(ax, pos, reward, 2.67, luminance, 1.13, "black")
        mask(ax, pos, 2.54, strokes, lw=0.82)
    draw_gaze(ax, locations[FIXATED_NODE])


def draw_keys(ax):
    label(ax, 23.0, 50.1, "Reward size", 8, bold=True)
    label(ax, 66.5, 50.1, "Contrast level", 8, bold=True)
    ax.add_patch(Rectangle((4, 51.8), 38, 8.2, color="black", lw=0))
    for value, x in enumerate(np.linspace(7.5, 38.5, 6), 1):
        symbol(ax, (x, 55.9), value, 1.99, "white", 0.86)
        label(ax, x, 62.12, str(value), 7.4)
    ax.add_patch(Rectangle((44.5, 51.8), 44, 8.2, color="black", lw=0))
    for x, c in zip(np.linspace(49.1, 83.9, 5), CONTRASTS):
        symbol(ax, (x, 55.9), 2, 2.12, "white" if c is None else str(c), 0.85)
        if c is not None:
            mask(ax, (x, 55.9), 2.12)
        label(ax, x, 62.12, "No mask" if c is None else f"{c:g}", 7.2)


def make_panel():
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.set_axis_off()
    label(ax, 1.9, 2.45, "a", 11.9, bold=True)
    draw_tree(ax, make_geometry(1, layout="bhv"))
    draw_keys(ax)
    return fig


def save_panel(make_figure, stem, description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    register_fonts()
    with mpl.rc_context(STYLE):
        fig = make_figure()
        for fmt in ("pdf", "svg", "png"):
            fig.savefig(args.output_dir / f"{stem}.{fmt}", dpi=600)
        plt.close(fig)


def register_fonts():
    # A headless Matplotlib cache may predate the system font installation.
    if not any(f.name == "Arial" for f in font_manager.fontManager.ttflist):
        for font in font_manager.findSystemFonts():
            if Path(font).name in {"Arial.ttf", "Arial_Bold.ttf"}:
                font_manager.fontManager.addfont(font)


def main():
    save_panel(make_panel, "a_task_structure", __doc__)


if __name__ == "__main__":
    main()
