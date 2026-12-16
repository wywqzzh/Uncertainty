"""Figure 4c. Signed effects of a candidate's own and downstream inputs on sibling log odds."""

from itertools import combinations_with_replacement

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.panels import PLOT_STYLE
from paper.figure4.sibling_choice import FIG, DATA
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FITS
from uncertainty.task import make_geometry

LEVELS = tuple(combinations_with_replacement((1, 2, 3), 2))
GROUPS = {"no_mask": "No mask", "c1": "Contrast = 1", "low": "Low contrasts"}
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


def draw(summary, output=FIG):
    register_fonts()
    y = np.array([5.5, 4.5, 3.5, 2.25, 1.25, 0.0])
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(177 / 25.4, 106 / 25.4), sharex="row", sharey=True)
        fig.subplots_adjust(
            left=0.115, right=0.98, top=0.93, bottom=0.102, wspace=0.125, hspace=0.39
        )
        for row, (block, label, limits, ticks) in enumerate(
            [
                ("value", "Value weight", (-0.18, 3.05), np.arange(0, 3.1, 0.5)),
                ("entropy", "Entropy weight", (-1.52, 8.23), [-1, 0, 2, 4, 6, 8]),
            ]
        ):
            for col, (fit, title) in enumerate(GROUPS.items()):
                ax = axes[row, col]
                if row == 0:
                    ax.set_title(title, fontsize=7.3)
                if col == 1:
                    ax.set_xlabel(label, fontsize=7.2)
                ax.set(
                    xlim=limits,
                    ylim=(-0.53, 6.05),
                    xticks=ticks,
                    yticks=y,
                    yticklabels=[f"L{a} ← L{b}" for a, b in LEVELS],
                )
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
                ax.tick_params(axis="y", length=0, labelsize=6.7, pad=4)
                ax.spines["left"].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#E2EAED", lw=0.42)
                ax.axvline(0, color="#627583", ls=(0, (3, 2)), lw=0.75)
                for sep in (2.875, 0.625):
                    ax.axhline(sep, color="#CEDAE0", lw=0.5)
                part = summary[(summary.fit == fit) & (summary.block == block)]
                for (monkey, (color, marker)), offset in zip(MONKEYS.items(), (0.16, -0.16)):
                    series = part[part.monkey == monkey].set_index(["target", "source"])
                    values = series.loc[list(LEVELS), "weight"].to_numpy()
                    if not np.isfinite(values).all() or not np.all(
                        (values > limits[0]) & (values < limits[1])
                    ):
                        raise ValueError(f"Check plotting range for {block} {fit} {monkey}")
                    ax.hlines(y + offset, 0, values, color=color, lw=0.85, alpha=0.62)
                    ax.plot(
                        values,
                        y + offset,
                        ls="none",
                        marker=marker,
                        color=color,
                        ms=4.15 if marker == "o" else 3.75,
                        mew=0,
                        label=monkey,
                    )
                if (row, col) == (0, 2):
                    ax.legend(
                        loc="upper right",
                        fontsize=6.5,
                        handlelength=1,
                        borderaxespad=0.3,
                        labelspacing=0.45,
                    )
        fig.text(
            0.014, axes[0, 0].get_position().y1 + 0.036, "c", weight="bold", va="top", fontsize=9
        )
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "c_sibling_weights.png", dpi=360)
        plt.close(fig)


def main():
    detail, pairs, summary = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("by_node", detail), ("by_pair", pairs), ("by_level", summary)):
        table.to_csv(OUT / f"{name}.csv", index=False)
    draw(summary)


if __name__ == "__main__":
    main()
