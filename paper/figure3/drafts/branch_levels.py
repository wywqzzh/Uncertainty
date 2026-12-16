"""Figure 3 drafts. Compare local descent with subtree allocation at both depths.

PYTHONPATH=src:. python -m paper.figure3.drafts.branch_levels
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.panels import PLOT_STYLE, Panel
from paper.figure3.drafts.branch_search import MASK, LENGTHS, get_blocks, counts, summarize
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.panels_dg import SOURCES, canvas, decorate
from uncertainty.task import make_geometry

NAME = "fi_branch_levels"
GEOM = make_geometry(1)
REWARDS = tuple(str(r) for r in range(1, 7))
MEASURES = {
    "descend_l1": REWARDS, "descend_l2": REWARDS,
    "share_l1": REWARDS, "share_l2": REWARDS,
    "left_child": REWARDS, "right_child": REWARDS,
    "relative_l1": ("Lower", "Higher"), "relative_l2": ("Lower", "Higher"),
}


def level_counts(gaze, lengths, rewards, paths):
    """Trial sufficient statistics, including every draw of each paired task."""
    np.testing.assert_array_equal(paths, GEOM.paths)
    n = len(rewards)
    values = np.asarray(rewards, dtype=int)
    valid = np.arange(gaze.shape[-1]) < lengths[..., None]
    if np.any(valid & ((gaze < 1) | (gaze > 14))):
        raise ValueError("Invalid fixation")
    metrics = {key: np.zeros((n, len(labels), 2)) for key, labels in MEASURES.items()}
    cur, nxt = gaze[..., :-1], gaze[..., 1:]
    # Only transitions out of the current fixation. A run contributes one exit.
    a, b, t = np.nonzero(valid[..., 1:] & (cur <= 6) & (cur != nxt))
    node, target = cur[a, b, t], nxt[a, b, t]
    desc = GEOM.descendants[node, target]
    left = np.zeros_like(desc)
    children = (node > 2) & desc
    left_of_pair = np.zeros(15, dtype=bool)
    for parent in range(3, 7):
        pair = np.flatnonzero(GEOM.descendants[parent])
        left_of_pair[pair[np.argmin(GEOM.coordinates[pair, 0])]] = True
    left[children] = left_of_pair[target[children]]
    for key, use, hit in (
        ("descend_l1", node <= 2, desc),
        ("descend_l2", node > 2, desc),
        ("left_child", children, left),
    ):
        index = (b[use], values[b[use], node[use]-1]-1)
        np.add.at(metrics[key][..., 0], index, hit[use])
        np.add.at(metrics[key][..., 1], index, 1)
    metrics["right_child"][..., 1] = metrics["left_child"][..., 1]
    metrics["right_child"][..., 0] = metrics["left_child"][..., 1] - metrics["left_child"][..., 0]

    # Include revisits after departure. Descendant shares do not require a parent visit.
    valid[..., 1:] &= cur != nxt
    a, b, t = np.nonzero(valid & (gaze > 2))
    target = gaze[a, b, t]
    visits = np.zeros((*lengths.shape, 7), dtype=int)
    for parent in range(1, 7):
        use = GEOM.descendants[parent, target]
        np.add.at(visits[..., parent], (a[use], b[use]), 1)
    for level, pairs in ((1, ((1, 2),)), (2, ((3, 4), (5, 6)))):
        for x, y in pairs:
            total = visits[..., x] + visits[..., y]
            eligible = (total > 0).sum(0)
            for j, sibling in ((x, y), (y, x)):
                share = np.divide(visits[..., j], total, out=np.zeros_like(total, dtype=float),
                                  where=total > 0)
                terms = np.column_stack([share.sum(0), eligible])
                metrics[f"share_l{level}"][np.arange(n), values[:, j-1]-1] += terms
                delta = values[:, j-1] - values[:, sibling-1]
                metrics[f"relative_l{level}"][np.flatnonzero(delta), (delta[delta != 0] > 0).astype(int)] += terms[delta != 0]
    return (*counts(gaze, lengths, rewards, paths), *metrics.values())


def collect():
    rows = []
    rng = np.random.default_rng(1234)
    for subject in MONKEYS:
        blocks = get_blocks(subject, level_counts)
        old = list(summarize(subject, blocks, rng))
        rows.extend(row for row in old if row["metric"].startswith("both_"))
        labels = np.unique(np.concatenate([block[0] for block in blocks]))
        draws = np.random.default_rng(1234).multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=10000)
        weights = np.vstack([np.ones(len(labels)), draws])
        for field, (metric, ticks) in enumerate(MEASURES.items(), 5):
            cells = np.zeros((len(labels), 2, len(ticks), 2))
            for block in blocks:
                np.add.at(cells, np.searchsorted(labels, block[0]), block[field])
            sums = np.einsum("bi,i...->b...", weights, cells, optimize=True)
            rates = sums[..., 0] / sums[..., 1]
            for k, tick in enumerate(ticks):
                row = dict(subject=subject, metric=metric, group=tick, sessions=len(labels))
                for j, source in enumerate((*SOURCES, "observed_minus_model")):
                    if source in SOURCES:
                        row[source+"_n"] = int(sums[0, j, k, 1])
                        result = rates[:, j, k]
                    else:
                        result = rates[:, 0, k] - rates[:, 1, k]
                    row[source] = result[0]
                    row[source+"_low"], row[source+"_high"] = np.quantile(result[1:], [.025, .975])
                rows.append(row)
    return pd.DataFrame(rows)


MAIN = (
    ("descend_l1", "L1 reward", "P(descend to L2 or L3)"),
    ("descend_l2", "L2 reward", "P(descend to L3)"),
    ("both_contrast", "Contrast", "P(both branches)"),
    ("share_l1", "L1 reward", "Gaze share (L2–3)"),
    ("share_l2", "L2 reward", "Gaze share (L3)"),
    ("both_length", "Fixations at L2–3", "P(both branches)"),
)
EXTRA = (
    ("relative_l1", "L1 reward", "Gaze share (L2–3)"),
    ("relative_l2", "L2 reward", "Gaze share (L3)"),
    ("left_child", "L2 reward", "P(left child | descent)"),
    ("right_child", "L2 reward", "P(right child | descent)"),
)


def render(table, extra=False):
    fig = canvas(128 if extra else 183, 103)
    cols = 2 if extra else 3
    for idx, (metric, xlabel, ylabel) in enumerate(EXTRA if extra else MAIN):
        row, col = divmod(idx, cols)
        width = 64 if extra else 61
        letter = "" if extra else ("f", "", "h", "g", "", "i")[idx]
        panel = Panel(fig, (width*col, 52*row, width, 51), letter)
        ax = panel.chart(12, 3.4, width-15, 36.6)
        decorate(ax, None, None)
        ticks = {**MEASURES, "both_contrast": MASK, "both_length": tuple(map(str, LENGTHS))}[metric]
        x = np.arange(len(ticks))
        ax.set(xticks=x, xticklabels=ticks, xlabel=xlabel, ylabel=ylabel, xlim=(-.35, x[-1]+.35))
        if metric.startswith("both"):
            ax.set(ylim=(0, 1.035), yticks=np.arange(6)/5)
        elif metric.startswith("descend"):
            ax.set(ylim=(.3, 1.025), yticks=np.arange(3, 11)/10)
        else:
            ax.set(ylim=(.2, .8), yticks=np.arange(2, 9)/10)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for subject, (color, _) in MONKEYS.items():
            data = table[(table.subject == subject) & (table.metric == metric)].set_index("group").loc[list(ticks)]
            for src, (name, _, marker) in SOURCES.items():
                y = data[src].to_numpy()
                real = src == "monkey"
                ax.errorbar(x, y, yerr=[y-data[src+"_low"], data[src+"_high"]-y],
                            color=color, marker=marker, ls="-" if real else "--",
                            mfc=color if real else "white", ms=3.15, lw=.95,
                            capsize=1.3, elinewidth=.62, mew=.65, label=f"{subject} · {name}")
        if metric == "both_contrast":
            ax.legend(loc="center", bbox_to_anchor=(.5, .65), fontsize=5.45, handlelength=1.9)
        if metric == "relative_l2":
            ax.legend(loc="upper center", ncol=2, fontsize=5.1, handlelength=1.4, columnspacing=1)
    return fig


if __name__ == "__main__":
    table = collect()
    (TABLES / "drafts").mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"drafts/{NAME}.csv", index=False)
    register_fonts()
    (OUTPUT / "drafts").mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        for extra, suffix in ((False, ""), (True, "_child_side")):
            fig = render(table, extra)
            for fmt in ("png", "pdf", "svg"):
                fig.savefig(OUTPUT / f"drafts/{NAME}{suffix}.{fmt}", dpi=450)
            plt.close(fig)
