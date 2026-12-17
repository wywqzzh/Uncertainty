"""Figure 4c. Signed effects of a candidate's own and downstream inputs on sibling log odds."""

from itertools import combinations_with_replacement

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.panels import GREY, INK, PLOT_STYLE, Panel
from paper.figure4.sibling_choice import FIG, DATA
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

LEVELS = tuple(combinations_with_replacement((1, 2, 3), 2))
GROUPS = {"c1": "Contrast = 1", "low": "Low contrasts"}
PATHS = make_geometry(1, layout="bhv").paths
OUT = DATA / "weights"


def contrasts(weight):
    """Each distinct (candidate, input node) contributes once, even on shared paths."""
    if weight.shape != (14, 43):
        raise ValueError("Expected a 14 × 43 fixation readout")
    rows = []
    for target, source in LEVELS:
        for node, feature in np.unique(PATHS[:, [target - 1, source - 1]], axis=0):
            j, k = node - 1, feature - 1
            sibling = j ^ 1
            for block, col in (("value", k), ("entropy", k + 14)):
                rows.append(
                    dict(
                        block=block,
                        target=target,
                        source=source,
                        node=node,
                        sibling=sibling + 1,
                        feature_node=feature,
                        relative_weight=weight[j, col] - weight[sibling, col],
                    )
                )
    return pd.DataFrame(rows)


def collect():
    parts = []
    for job in jobs(15):
        if job.group not in GROUPS:
            continue
        model, fit = load_job(job, root=FITS)
        w = model.gaze.weight.detach().cpu().numpy()
        parts.append(
            contrasts(w).assign(
                monkey=job.monkey.capitalize(), fit=job.group, state_sha256=fit["state_sha256"]
            )
        )
    detail = pd.concat(parts, ignore_index=True)
    keys = ["monkey", "fit", "block", "target", "source"]
    # The task is a balanced tree. Give each branch equal weight within a sibling pair.
    sides = detail.groupby(keys + ["node", "sibling"], as_index=False).relative_weight.mean()
    sides["parent"] = (sides.node - 1) // 2
    pairs = sides.groupby(keys + ["parent"], as_index=False).relative_weight.mean()
    summary = pairs.groupby(keys, as_index=False).agg(
        weight=("relative_weight", "mean"),
        n_pairs=("parent", "size"),
        positive_pairs=("relative_weight", lambda x: (x > 0).sum()),
    )
    return detail, pairs, summary


# Reverse both axes so the source (self or descendant) is on or below the diagonal.
LAYER_ORDER = (3, 2, 1)
WEIGHT_LIMIT = 8
WEIGHT_NORM = Normalize(-WEIGHT_LIMIT, WEIGHT_LIMIT)
# Symmetric stops give small cross-level effects enough contrast on the shared scale.
WEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "relative_weight",
    [
        (0.0, "#093776"),
        (0.25, "#347AB5"),
        (0.425, "#A5CDEB"),
        (0.5, "#FFFFFF"),
        (0.575, "#F2AFB1"),
        (0.75, "#CA3B4E"),
        (1.0, "#810624"),
    ],
    N=2049,
)
BLOCKS = {"value": "Value weight", "entropy": "Entropy weight"}


def level_matrix(part):
    """Rows are fixation targets and columns are inputs. Empty cells are not zeros."""
    table = part.pivot(index="target", columns="source", values="weight")
    matrix = table.reindex(index=LAYER_ORDER, columns=LAYER_ORDER).to_numpy()
    if len(part) != len(LEVELS) or not np.array_equal(np.isfinite(matrix), np.tri(3, dtype=bool)):
        raise ValueError("Expected one weight for each of the six self/descendant pairs")
    if np.nanmax(np.abs(matrix)) > WEIGHT_LIMIT:
        raise ValueError("Relative weight outside the shared colour scale")
    return matrix


def draw_matrix(ax, matrix):
    labels = [f"L{i}" for i in LAYER_ORDER]
    ax.set(xlim=(-0.5, 2.5), ylim=(2.5, -0.5), xticks=range(3), yticks=range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=1.6, labelsize=5.8)
    for row, col in zip(*np.tril_indices(3)):
        value = matrix[row, col]
        color = WEIGHT_CMAP(WEIGHT_NORM(value))
        ax.add_patch(
            Rectangle(
                (col - 0.49, row - 0.49),
                0.98,
                0.98,
                facecolor=color,
                edgecolor="#D6DFE6" if abs(value) < 0.15 else "none",
                lw=0.3,
            )
        )
        label = f"{value:.3f}" if 0 < abs(value) < 0.005 else f"{value:.2f}"
        ax.text(
            col,
            row,
            label.replace("-", "−"),
            ha="center",
            va="center",
            color="white" if abs(value) >= 3.5 else INK,
            weight="bold",
            fontsize=5.85,
        )


def matrix_figure(summary, blocks):
    """Draw the two 2 × 2 grids together or export one grid at the same scale."""
    combined = len(blocks) == 2
    width, height = (139, 77) if combined else (81, 70)
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    panel = Panel(fig, (0, 0, width, height), "c" if combined else "")
    top = 14 if combined else 7
    for index, block in enumerate(blocks):
        left = 16 + 57 * index
        if combined:
            panel.text(left + 24.5, 3.8, BLOCKS[block], size=8.1, weight="bold")
        for col, (fit, title) in enumerate(GROUPS.items()):
            x = left + col * 27
            panel.text(x + 11, top - 3.2, title, size=6.55, weight="bold")
            for row, monkey in enumerate(MONKEYS):
                y = top + row * 27.6
                ax = panel.chart(x, y, 22, 22)
                part = summary[
                    (summary.block == block) & (summary.monkey == monkey) & (summary.fit == fit)
                ]
                draw_matrix(ax, level_matrix(part))
                if not index and not col:
                    panel.text(3, y + 11, monkey, size=7.6, weight="bold", rotation=90)
                    ax.set_ylabel("Target level", fontsize=6.4, labelpad=2, color=GREY)
    panel.text((width - 1) / 2, height - 3, "Source level (self or descendant)", size=6.8)
    scale = ScalarMappable(norm=WEIGHT_NORM, cmap=WEIGHT_CMAP)
    bar = fig.colorbar(
        scale,
        cax=panel.chart(width - 12, top + 2.8, 2.3, 44),
        ticks=np.arange(-WEIGHT_LIMIT, WEIGHT_LIMIT + 1, 2),
    )
    bar.set_label("Relative weight" if combined else BLOCKS[blocks[0]], fontsize=6.8, weight="bold")
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=5.5, pad=1.7, length=1.8)
    bar.ax.axhline(0, color=GREY, lw=0.45)
    return fig


def draw(summary, output=FIG):
    register_fonts()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        for name, blocks in (
            ("c_sibling_weights", tuple(BLOCKS)),
            ("c_value_weights", ("value",)),
            ("c_entropy_weights", ("entropy",)),
        ):
            fig = matrix_figure(summary, blocks)
            fig.savefig(output / f"{name}.pdf", dpi=400)
            fig.savefig(output / f"{name}.png", dpi=480)
            plt.close(fig)


def main():
    detail, pairs, summary = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("by_node", detail), ("by_pair", pairs), ("by_level", summary)):
        table.to_csv(OUT / f"{name}.csv", index=False)
    draw(summary)


if __name__ == "__main__":
    main()
