"""Fifteen drop-one-group CPDs for frozen gaze-choice and original joint features."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.figure5.stop_events import DATA, check_predictions
from scripts.figure5.supp.stop_cpd import CSV, LABELS, estimates, number
from scripts.shared.style import INK, GRID, TEAL, VIOLET
from . import TABLES, FIGURES
from .analyze import aligned

OUT = TABLES / "cpd_15.csv"


def compute():
    joint = pd.read_pickle(DATA / "risk_sets.pkl.gz")
    check_predictions(joint)
    saved = pd.read_csv(CSV).set_index(["monkey", "term"])
    blocks = []
    for seed in (1234, 1235, 1236):
        path = TABLES / f"seed_{seed}"
        events = pd.read_pickle(path / "events.pkl.gz")
        mask = events.loc[events.group.ne("no_mask")]
        assert len(mask) == len(joint)
        d = aligned(joint, mask)
        np.testing.assert_allclose(d.policy_node, 1 - d.uncertainty)
        reg = (
            pd.read_csv(path / "regression.csv")
            .query("scope=='mask' & base=='controls' & alternative=='dynamic' & source=='no_stop'")
            .set_index("monkey")
        )
        for monkey in ("Xixi", "Yaya"):
            for source, frame in [("no_stop", d), ("joint", joint)]:
                if source == "joint" and seed != 1234:
                    continue
                table = pd.DataFrame(
                    estimates(frame.loc[frame.monkey.eq(monkey)], repeats=5000, seed=1234)
                )
                assert len(table) == len(LABELS) == 15
                table = table.rename(columns={"seed": "bootstrap_seed"})
                table["rank"] = table.cpd_pct.rank(method="min", ascending=False).astype(int)
                if source == "joint":
                    fields = ["cpd_pct", "low_pct", "high_pct", "nll_full", "nll_without"]
                    np.testing.assert_allclose(
                        table[fields], saved.loc[monkey].loc[table.term, fields], atol=1e-9
                    )
                else:
                    policy = table.set_index("term").loc["policy_node"]
                    np.testing.assert_allclose(
                        [policy.cpd_pct, policy.nll_full, policy.nll_without],
                        reg.loc[monkey, ["cpd", "nll_alt", "nll_base"]].to_numpy(float),
                        atol=1e-9,
                    )
                blocks.append(table.assign(monkey=monkey, source=source, fit_seed=seed))
                print(
                    seed,
                    monkey,
                    source,
                    table.nlargest(4, "cpd_pct")[["term", "cpd_pct"]].round(3).values.tolist(),
                    flush=True,
                )
    result = pd.concat(blocks, ignore_index=True)
    result.to_csv(OUT, index=False)
    return result


def draw(table, compare):
    main = table.loc[table.fit_seed.eq(1234)]
    labels = dict(LABELS)
    labels["policy_node"] = "Policy-weighted node uncertainty"
    labels["node"] = "Current fixation node"
    labels["time"] = "Contrast × fixation count"
    labels["best"] = "Highest expected path value"
    labels["gap"] = "Top-two path value gap"
    styles = [("no_stop", TEAL, "o", "Without STOP loss")]
    if compare:
        styles.append(("joint", VIOLET, "s", "With STOP loss"))
    ymax = main.high_pct.max()
    limit = max(22, np.ceil(ymax))
    y = np.arange(len(labels)) + np.repeat([1, 2, 3], [8, 2, 5])
    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "pdf.fonttype": 42,
        }
    ):
        fig = plt.figure(figsize=(13, 7.45))
        fig.text(
            0.022,
            0.955,
            "What predicts stopping across the four mask conditions?",
            size=16,
            weight="bold",
        )
        for i, monkey in enumerate(["Xixi", "Yaya"]):
            left = 0.244 + 0.381 * i
            ax = fig.add_axes([left, 0.116, 0.197, 0.752])
            ax.set(
                xlim=(-0.95, limit),
                ylim=(17.64, -0.6),
                xticks=np.arange(0, limit, 5),
                yticks=[],
                xlabel="Validation CPD (%)",
            )
            ax.set_title(monkey, weight="bold", pad=8)
            ax.grid(axis="x", color=GRID, lw=0.65)
            ax.axvline(0, color="#778996", lw=0.85)
            for start, name in [
                (0, "Search progress and history"),
                (8, "Path value"),
                (10, "Uncertainty and certainty"),
            ]:
                row = y[start] - 1
                ax.axhspan(
                    row - 0.43,
                    row + 0.43,
                    xmin=-1.135 if not i else -0.065,
                    xmax=1.88,
                    facecolor="#EDF2F5",
                    lw=0,
                    clip_on=False,
                    zorder=2,
                )
                if not i:
                    ax.text(
                        -1.105,
                        row,
                        name,
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        weight="bold",
                    )
            if not i:
                for pos, (term, label) in zip(y, labels.items()):
                    ax.text(
                        -0.04,
                        pos,
                        label,
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        size=9.2,
                        weight="bold" if term in ("policy_node", "node") else "normal",
                    )
            for j, (source, color, marker, legend) in enumerate(styles):
                d = (
                    main.loc[(main.monkey == monkey) & (main.source == source)]
                    .set_index("term")
                    .loc[list(labels)]
                )
                pos = y + (0.145 if j else -0.145) if compare else y
                ax.hlines(pos, d.low_pct, d.high_pct, lw=1.6, color=color, zorder=3)
                ax.plot(
                    d.cpd_pct,
                    pos,
                    marker,
                    ms=4.8 if not j else 4,
                    color=color,
                    label=legend,
                    zorder=4,
                )
                tx = 1.31 + 0.39 * j if compare else 1.855
                align = "center" if compare else "right"
                ax.text(
                    tx,
                    1.018,
                    ("No STOP" if not j else "Joint") if compare else "CPD [95% CI] (%)",
                    ha=align,
                    transform=ax.transAxes,
                    color=color,
                    size=9,
                    weight="bold",
                )
                for row, (term, r) in zip(y, d.iterrows()):
                    text = number(r.cpd_pct)
                    if not compare:
                        text += f"  [{number(r.low_pct)}, {number(r.high_pct)}]"
                    ax.text(
                        tx,
                        row,
                        text,
                        transform=ax.get_yaxis_transform(),
                        ha=align,
                        va="center",
                        color=color,
                        weight="bold" if term in ("policy_node", "node") else "normal",
                        size=9.1,
                    )
        if compare:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper right",
                bbox_to_anchor=(0.99, 0.993),
                ncol=2,
                frameon=False,
                handletextpad=0.25,
                columnspacing=1,
            )
        else:
            fig.text(
                0.985, 0.957, "Without STOP loss", ha="right", color=TEAL, weight="bold", size=12
            )
        fig.text(
            0.023,
            0.017,
            "Each point shows the loss reduction from one predictor group, conditional on the other 14. Bars show 95% session bootstrap intervals.",
            size=9,
        )
        FIGURES.mkdir(exist_ok=True, parents=True)
        stem = "d_cpd_comparison" if compare else "d_cpd"
        for ext in ("png", "pdf"):
            fig.savefig(FIGURES / f"{stem}.{ext}", dpi=190)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    result = pd.read_csv(OUT) if parser.parse_args().plot_only else compute()
    draw(result, False)
    draw(result, True)
