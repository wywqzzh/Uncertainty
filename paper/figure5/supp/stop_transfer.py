"""Figure 5 supplements for stopping predicted from frozen gaze and choice features."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from analysis.stop_without_stop_loss import TABLES as EXP
from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import PLOT_STYLE
from paper.style import DASH, GREY, GRID, INK, MONKEYS
from uncertainty.task import make_geometry
from ..panels_ab import OUTPUT, TABLES
from .stop_cpd import LABELS, number

OUT = OUTPUT / "supp"
DATA = TABLES / "supp"
TRANSFER = "c_stop_without_stop_loss"
POSITION = "c_stop_position"
HIGH = "d_high_value_without_stop_loss"
AUC = ["Contrast", "Contrast and count", "Contrast, count and node"]
GAIN = ["14 controls", "14 controls + count × node", "14 controls + static policy"]
FILES = [TRANSFER, TRANSFER + "_cpd", TRANSFER + "_seeds", POSITION, HIGH]


def one(frame):
    if len(frame) != 1:
        raise ValueError(f"Expected a single estimate, found {len(frame)}")
    return frame.iloc[0]


def collect():
    """Read cached estimates only. Never fit a model or open the test split."""
    main = EXP / "seed_1234"
    cpd = pd.read_csv(EXP / "cpd_15.csv")
    ranks = pd.read_csv(main / "ranking.csv").query("score=='negative_u' & condition=='mask'")
    matched = pd.read_csv(EXP / "matched_time_node.csv").query("seed==1234")
    reg = pd.read_csv(main / "regression.csv").query("scope=='mask' & source=='no_stop'")
    interaction = pd.read_csv(EXP / "time_node_regression.csv").query(
        "base=='all_step_node' & alternative=='all_step_node_u'"
    )
    rates = pd.read_csv(EXP / "position_rates.csv")
    high = pd.read_csv(main / "high_value.csv")
    seeds = pd.read_csv(EXP / "robustness.csv").merge(
        pd.read_csv(EXP / "matched_time_node.csv")[
            ["monkey", "seed", "auc", "auc_low", "auc_high", "pairs"]
        ],
        on=["monkey", "seed"],
        validate="one_to_one",
    )
    records = []
    for monkey in MONKEYS:
        r = one(ranks[ranks.monkey == monkey])
        m = one(matched[matched.monkey == monkey])
        f = reg[reg.monkey == monkey]
        full = one(f.query("base=='controls' & alternative=='dynamic'"))
        extra = one(interaction[interaction.monkey == monkey])
        static = one(f.query("base=='static' & alternative=='both'"))
        c = cpd[cpd.monkey == monkey]
        for _, part in c.groupby(["source", "fit_seed"]):
            if set(part.term) != set(LABELS) or len(part) != 15:
                raise ValueError("Missing CPD group")
        p = one(c.query("term=='policy_node' & source=='no_stop' & fit_seed==1234"))
        np.testing.assert_allclose(p.cpd_pct, full.cpd, atol=1e-9)
        nodes = rates[(rates.monkey == monkey) & rates.subset.str.startswith("node_")]
        np.testing.assert_equal([nodes.decisions.sum(), nodes.stops.sum()], [m.decisions, m.trials])
        np.testing.assert_allclose(nodes.fraction_of_stops.sum(), 1)
        common = high[(high.monkey == monkey) & high.scope.eq("shared")]
        if (
            len(common) != 6
            or common.retained.nunique() != 1
            or not common.groupby("source").decisions.sum().eq(common.retained.iloc[0]).all()
        ):
            raise ValueError("Expected two fits on the same eligible decisions")
        for label, row, key in zip(AUC, [r, r, m], ["roc", "id", "auc"]):
            records.append(
                dict(
                    monkey=monkey,
                    metric="AUC",
                    control=label,
                    estimate=row[key],
                    low=row[key + "_low"],
                    high=row[key + "_high"],
                    pairs=row["pairs" if key == "auc" else key + "_pairs"],
                    trials=m.trials,
                    decisions=m.decisions,
                )
            )
        for label, row in zip(GAIN, [full, extra, static]):
            records.append(
                dict(
                    monkey=monkey,
                    metric="NLL",
                    control=label,
                    estimate=row.delta,
                    low=row.delta_low,
                    high=row.delta_high,
                    trials=row.trials,
                    decisions=row.decisions,
                    nll_without=row.nll_base,
                    nll_with=row.nll_alt,
                    beta_u=row.beta_u,
                )
            )
    DATA.mkdir(parents=True, exist_ok=True)
    for name, table in zip(FILES, [pd.DataFrame(records), cpd, seeds, rates, high], strict=True):
        table.to_csv(DATA / f"{name}.csv", index=False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def forest(fig, cpd):
    y = np.arange(15) + np.repeat([1, 2, 3], [8, 2, 5])
    labels = {
        **LABELS,
        "policy_node": "Policy-weighted node uncertainty",
        "time": "Contrast × fixation count",
        "node": "Current fixation node",
        "best": "Highest expected path value",
        "gap": "Top-two path value gap",
    }
    fig.text(0.011, 0.962, "a", size=11, weight="bold")
    fig.text(0.044, 0.962, "Predictors of stopping", size=9, weight="bold")
    handles = [
        Line2D([], [], ls="", marker=shape, color=color, ms=4, label=monkey)
        for monkey, (color, shape) in MONKEYS.items()
    ]
    handles.append(
        Line2D(
            [], [], ls="", marker="D", ms=3, mfc="white", mec=GREY, label="Joint fit (reference)"
        )
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.998, 0.992),
        frameon=False,
        ncol=3,
        fontsize=7,
        handletextpad=0.25,
        columnspacing=1.2,
    )
    for i, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
        ax = fig.add_axes([0.231 + 0.386 * i, 0.352, 0.207, 0.55])
        ax.set(xlim=(-1, 22), ylim=(17.65, -0.6), xticks=[0, 5, 10, 15, 20], yticks=[])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Validation CPD (%)", fontsize=7.4)
        ax.set_title(monkey, color=color, fontsize=8.8, pad=6)
        ax.tick_params(axis="x", labelsize=6.8)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.axvline(0, lw=0.7, color=GREY)
        ax.text(
            1.79,
            1.02,
            "No STOP loss · CPD [95% CI] (%)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            size=6.5,
            weight="bold",
        )
        for start, title in [
            (0, "Search progress and history"),
            (8, "Path value"),
            (10, "Uncertainty and certainty"),
        ]:
            row = y[start] - 1
            ax.axhspan(
                row - 0.43,
                row + 0.43,
                xmin=-1.07 if not i else -0.04,
                xmax=1.82,
                color="#edf2f5",
                lw=0,
                clip_on=False,
                zorder=2,
            )
            if not i:
                ax.text(
                    -1.035,
                    row,
                    title,
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    size=7.2,
                    weight="bold",
                )
        sub = cpd[(cpd.monkey == monkey) & (cpd.fit_seed == 1234)]
        d = sub[sub.source == "no_stop"].set_index("term").loc[list(labels)]
        old = sub[sub.source == "joint"].set_index("term").loc[list(labels)]
        ax.hlines(y - 0.12, d.low_pct, d.high_pct, lw=1.2, color=color, zorder=3)
        ax.plot(
            d.cpd_pct, y - 0.12, marker, ms=3.5 if not i else 3.15, mew=0, color=color, zorder=4
        )
        ax.plot(old.cpd_pct, y + 0.18, "D", ms=2.4, mew=0.65, mec=GREY, mfc="white", zorder=3)
        for pos, (term, r) in zip(y, d.iterrows(), strict=True):
            bold = term in ("policy_node", "node")
            text = dict(
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                weight="bold" if bold else "normal",
            )
            if not i:
                ax.text(-0.045, pos, labels[term], size=6.9, **text)
            ax.text(
                1.79,
                pos,
                f"{number(r.cpd_pct)}  [{number(r.low_pct)}, {number(r.high_pct)}]",
                size=6.8,
                color=color if bold else INK,
                **text,
            )


def evidence(table, cpd):
    fig = plt.figure(figsize=(8.85, 7.05))
    forest(fig, cpd)
    for i, (metric, order, title) in enumerate(
        [("AUC", AUC, "Matched stop–continue pairs"), ("NLL", GAIN, "Gain from adding uncertainty")]
    ):
        left = 0.011 + 0.493 * i
        fig.text(left, 0.246, "bc"[i], size=11, weight="bold")
        fig.text(left + 0.033, 0.246, title, size=8.5, weight="bold")
        ax = fig.add_axes([0.19 + 0.515 * i, 0.075, 0.276, 0.144])
        ax.set(ylim=(2.5, -0.5), yticks=range(3), yticklabels=order)
        ax.tick_params(axis="y", length=0, labelsize=6.85)
        ax.tick_params(axis="x", labelsize=6.6)
        ax.set_xlim((-0.005, 0.103) if i else (0.475, 0.975))
        ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08, 0.1] if i else [0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_xlabel("Validation NLL reduction (nats/trial)" if i else "AUC of −U", fontsize=7.3)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", lw=0.55, color=GRID)
        ax.axvline(0 if i else 0.5, lw=0.75, color=GREY, ls=":")
        for j, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
            d = (
                table[(table.metric == metric) & (table.monkey == monkey)]
                .set_index("control")
                .loc[order]
            )
            pos = np.arange(3) + 0.32 * (j - 0.5)
            ax.hlines(pos, d.low, d.high, lw=1.2, color=color)
            ax.plot(d.estimate, pos, marker, ms=3.5 if not j else 3.15, mew=0, color=color)
            for k, (_, r) in enumerate(d.iterrows()):
                ax.text(
                    r.high + (0.003 if i else 0.014),
                    pos[k],
                    f"{r.estimate:.4f}" if i else f"{r.estimate:.3f}",
                    color=color,
                    va="center",
                    size=6.6,
                )
    save(fig, TRANSFER)


def position(table):
    from analysis.stop_without_stop_loss.position import position_figure

    fig = position_figure(table)
    for i, ax in enumerate(fig.axes[:2]):
        ax.set_title(
            ["Distribution of final fixations", "Stop probability after fixation"][i],
            fontsize=12,
            pad=9,
        )
        ax.text(-0.025, 1.04, "ab"[i], transform=ax.transAxes, weight="bold", size=14)
    for ax in fig.axes[:4]:
        for text in ax.texts:
            if text.get_text() in MONKEYS:
                text.set_color(MONKEYS[text.get_text()][0])
    fig.axes[-1].tick_params(labelsize=9)
    save(fig, POSITION)


def high_value(table):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.94))
    fig.subplots_adjust(left=0.1, bottom=0.208, right=0.973, top=0.786, wspace=0.29)
    for i, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
        ax = axes[i]
        ax.set_title(monkey, color=color, fontsize=8.7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set(ylim=(0, 0.85), xlim=(-0.22, 2.22), yticks=np.arange(0, 0.81, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(range(3), ["<0.4", "0.4 to <0.6", "≥0.6"])
        ax.tick_params(labelsize=7)
        ax.set_xlabel("Policy-weighted node uncertainty", size=7.5)
        if not i:
            ax.set_ylabel("Observed stop probability", size=7.5)
        for source in ["no_stop", "joint"]:
            ref = source == "joint"
            d = table[
                (table.monkey == monkey) & (table.source == source) & (table.scope == "shared")
            ].sort_values("bin")
            ax.errorbar(
                d.bin,
                d.rate,
                yerr=[d.rate - d.rate_low, d.rate_high - d.rate],
                color=GREY if ref else color,
                marker="D" if ref else marker,
                ms=3.4 if ref else 4,
                ls=DASH if ref else "-",
                mfc="white" if ref else color,
                lw=1.15,
                mew=0.8,
                capsize=1.7,
                elinewidth=0.8,
            )
    handles = [
        Line2D([], [], color=color, marker=shape, label=f"{monkey}, no STOP loss", ms=4)
        for monkey, (color, shape) in MONKEYS.items()
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=GREY,
            ls=DASH,
            marker="D",
            mfc="white",
            ms=3.4,
            label="Joint fit (reference)",
        )
    )
    fig.legend(handles=handles, ncol=3, frameon=False, fontsize=7, loc="upper center")
    save(fig, HIGH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot-only", action="store_true", help="Use the published supplement tables"
    )
    if not parser.parse_args().plot_only:
        collect()
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        tables = [pd.read_csv(DATA / f"{stem}.csv") for stem in FILES]
        evidence(tables[0], tables[1])
        position(tables[3])
        high_value(tables[4])


if __name__ == "__main__":
    main()
