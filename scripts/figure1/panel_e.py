"""Figure 1e. Compare local reward congruence at the first two choices."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.shared.bootstrap import remaining_conditions
from scripts.shared.samples import CONDITIONS
from scripts.shared.style import CHANCE, DASH, GRID, MONKEYS, STYLE, TEAL, VIOLET, register_fonts
from uncertainty.data.datasets import DATASET_PATHS, SUBJECTS, frozen_split, group_datasets
from uncertainty.task import make_geometry

from .panel_a import OUTPUT
from .panels_cd import N_BOOT, TABLES

STEM = "e_branch_levels"
LAYER_STYLES = ((1, TEAL, "o"), (2, VIOLET, "^"))
GROUPS = ("Congruent", "Incongruent")


def observations(dataset, layer=1):
    split = frozen_split(dataset)
    trials = (
        joblib.load(DATASET_PATHS[dataset])
        .set_index("trial_uid")
        .loc[split["train"] + split["validation"] + split["test"]]
    )
    paths = make_geometry(1).paths - 1
    values = np.stack(trials.node_values)
    if layer == 2:
        chosen = np.stack(trials.chosen_path) - 1
        return second_branch(values, chosen, paths, trials.session_id.astype(str).to_numpy())
    scores = values[:, paths].sum(axis=2)
    immediate = values[:, np.unique(paths[:, 0])]
    if (immediate[:, 0] == immediate[:, 1]).any() or (
        (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) != 1
    ).any():
        raise ValueError(f"Ambiguous first branch or tied optimal paths in {dataset}")
    best = paths[scores.argmax(axis=1), 0]
    higher = np.unique(paths[:, 0])[immediate.argmax(axis=1)]
    chosen = np.stack(trials.chosen_path)[:, 0] - 1
    return pd.DataFrame(
        dict(
            session=trials.session_id.astype(str).to_numpy(),
            group=np.where(best == higher, *GROUPS),
            correct=chosen == best,
        )
    )


def second_branch(values, chosen, paths, sessions):
    """Evaluate the two remaining branches under the monkey's actual first choice."""
    rewards = np.empty((len(values), 2))
    best = np.empty_like(rewards)
    selected = np.empty(len(values), dtype=int)
    for root in np.unique(paths[:, 0]):
        rows = chosen[:, 0] == root
        subtree = paths[paths[:, 0] == root]
        nodes = np.unique(subtree[:, 1])
        selected[rows] = chosen[rows, 1] == nodes[1]
        for k, node in enumerate(nodes):
            children = subtree[subtree[:, 1] == node, 2]
            rewards[rows, k] = values[rows, node]
            best[rows, k] = values[rows, node] + values[rows][:, children].max(axis=1)
    dr = rewards[:, 1] - rewards[:, 0]
    dv = best[:, 1] - best[:, 0]
    group = np.select(
        [dv == 0, dr == 0, dr * dv > 0],
        ["Value tie", "Immediate tie", GROUPS[0]],
        default=GROUPS[1],
    )
    return pd.DataFrame(dict(session=sessions, group=group, correct=selected == (dv > 0)))


def summarise(seed, layer=1):
    """Use the same sampled days for both groups and all Mask contrasts."""
    rng = np.random.default_rng(seed)
    rows = []
    for monkey in MONKEYS:
        datasets = group_datasets(SUBJECTS[monkey.lower()])
        draws = None
        for condition, dataset in zip(CONDITIONS, datasets, strict=True):
            if monkey == "Xixi" and condition == CONDITIONS[1]:
                rng = remaining_conditions(str(layer), seed)
            obs = observations(dataset, layer)
            days = sorted(obs.session.unique())
            if condition in CONDITIONS[:2]:
                block_days = days
                if len(days) > 1:
                    draws = rng.integers(len(days), size=(N_BOOT, len(days)))
            if days != block_days:
                raise ValueError(f"Unpaired Mask recording days in {dataset}")
            for group in GROUPS if layer == 1 else (*GROUPS, "Immediate tie"):
                subset = obs.loc[obs.group == group]
                n = len(subset)
                correct = int(subset.correct.sum())
                if len(days) == 1:
                    # For a binary outcome the within-group trial bootstrap is binomial.
                    rates = rng.binomial(n, correct / n, N_BOOT) / n
                else:
                    daily = subset.groupby("session").correct.agg(["sum", "size"])
                    totals = daily.reindex(days, fill_value=0).to_numpy()[draws].sum(axis=1)
                    rates = totals[:, 0] / totals[:, 1]
                low, high = np.quantile(rates, [0.025, 0.975])
                rows.append(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        group=group,
                        trials=n,
                        correct=correct,
                        rate=correct / n,
                        low=low,
                        high=high,
                        sessions=len(days),
                        unit="trial" if len(days) == 1 else "session",
                        bootstrap=N_BOOT,
                        seed=seed,
                    )
                )
            if layer == 2:
                rows.append(
                    dict(
                        monkey=monkey,
                        condition=condition,
                        group="Value tie",
                        trials=int((obs.group == "Value tie").sum()),
                        sessions=len(days),
                    )
                )
    return pd.DataFrame(rows)


def make_panel(summary):
    width, height = 183, 71
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    x = np.arange(len(CONDITIONS))
    for i, monkey in enumerate(MONKEYS):
        ax = fig.add_axes([(13 + 94 * i) / width, 10 / height, 74 / width, 55 / height])
        if i == 0:
            ax.text(
                -0.125, 1.025, "e", transform=ax.transAxes, va="bottom", fontsize=8, weight="bold"
            )
        ax.set_title(monkey, fontsize=7.5, weight="bold", pad=2)
        for layer, ink, symbol in LAYER_STYLES:
            for j, group in enumerate(GROUPS):
                points = (
                    summary.loc[
                        (summary.monkey == monkey)
                        & (summary.layer == layer)
                        & (summary.group == group)
                    ]
                    .set_index("condition")
                    .loc[list(CONDITIONS)]
                )
                y = points.rate.to_numpy()
                ax.errorbar(
                    x,
                    y,
                    yerr=[y - points.low.to_numpy(), points.high.to_numpy() - y],
                    fmt="none",
                    color=ink,
                    elinewidth=0.72,
                    capsize=2.25,
                    capthick=0.65,
                    zorder=2,
                )
                ax.plot(
                    x,
                    y,
                    color=ink,
                    ls="--" if j else "-",
                    lw=1.05,
                    marker=symbol,
                    ms=3.1 if layer == 1 else 3.6,
                    mfc="white" if j else ink,
                    mec=ink if j else "white",
                    mew=0.7 if j else 0.32,
                    label=f"L{layer}  {group}",
                    zorder=3,
                )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.45)
        ax.axhline(0.5, color=CHANCE, ls=DASH, lw=0.75, label="Chance", zorder=1)
        ax.set(
            xticks=x,
            xticklabels=CONDITIONS,
            xlim=(-0.53, 4.48),
            xlabel="Contrast",
            ylim=(0.24, 1.04),
            yticks=np.arange(0.3, 1.01, 0.1),
            ylabel="Optimal branch choice",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=2.5, width=0.65, pad=2)
        handles, labels = ax.get_legend_handles_labels()
        order = [0, 1, 4, 2, 3]
        ax.legend(
            [handles[k] for k in order],
            [labels[k] for k in order],
            loc="lower left",
            ncol=2,
            frameon=False,
            handlelength=2.25,
            handletextpad=0.45,
            columnspacing=1.6,
            labelspacing=0.35,
            borderaxespad=0.45,
        )
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    table = pd.concat(
        [summarise(args.seed, layer).assign(layer=layer) for layer in (1, 2)], ignore_index=True
    )
    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table_dir / f"{STEM}.csv", index=False)
    register_fonts()
    with mpl.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 7, "axes.linewidth": 0.65}):
        fig = make_panel(table)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(args.output_dir / f"{STEM}.{ext}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
