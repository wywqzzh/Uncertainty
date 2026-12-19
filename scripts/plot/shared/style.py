"""Shared visual encodings for the paper figures."""

from pathlib import Path

from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

MONKEYS = {"Xixi": ("#0072B2", "o"), "Yaya": ("#CF5818", "s")}
INK = "#192733"
GREY = "#536576"
GRID = "#E2E8EB"
CHANCE = "#737C85"
DASH = (0, (3, 2))
TEAL = "#007A76"
VIOLET = "#654E99"
MONKEY = "#181C20"

# Marker and colour identify the source even when line style encodes reward rank.
SOURCES = {"monkey": ("Monkey", MONKEY, "o"), "belief_search": ("Belief", TEAL, "s")}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "figure1a",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def register_fonts():
    # A headless Matplotlib cache may predate the system font installation.
    if not any(f.name == "Arial" for f in font_manager.fontManager.ttflist):
        for font in font_manager.findSystemFonts():
            if Path(font).name in {"Arial.ttf", "Arial_Bold.ttf"}:
                font_manager.fontManager.addfont(font)


PLOT_STYLE = {
    **STYLE,
    "svg.hashsalt": "paper-figure2",
    "font.size": 6.4,
    "axes.labelsize": 6.4,
    "axes.titlesize": 7,
    "xtick.labelsize": 5.8,
    "ytick.labelsize": 5.8,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.6,
    "axes.titleweight": "bold",
    "axes.titlepad": 3.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 2,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.labelpad": 2.4,
    "legend.frameon": False,
    "legend.borderaxespad": 0.1,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.25,
    "lines.solid_capstyle": "round",
}


class Panel:
    """Place the same artwork on a single-panel or full-figure page, in mm from top left."""

    def __init__(self, fig, bounds, letter):
        self.fig = fig
        self.x, self.y, self.w, self.h = bounds
        self.ax = self.chart(0, 0, self.w, self.h)
        self.ax.set(xlim=(0, self.w), ylim=(self.h, 0))
        self.ax.set_axis_off()
        self.text(1.1, 2.8, letter, size=8, weight="bold", ha="left")

    def chart(self, x, y, w, h):
        width, height = self.fig.get_size_inches() * 25.4
        return self.fig.add_axes(
            [(self.x + x) / width, 1 - (self.y + y + h) / height, w / width, h / height]
        )

    def text(self, x, y, text, size=6.4, color=INK, weight="normal", ha="center", **kw):
        self.ax.text(
            x, y, text, ha=ha, va="center", fontsize=size, color=color, weight=weight, **kw
        )

    def arrow(self, start, end, color=GREY, lw=0.8):
        self.ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=0,
                mutation_scale=6,
                linewidth=lw,
                color=color,
            )
        )


AUC_STYLES = (("roc_auc", "ROC-AUC", "-"), ("id_auc", "I/D AUC", "--"))
