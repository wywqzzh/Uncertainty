"""Summarise observed choices and exploratory fixations for Figure 1c,d."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from scripts.shared.bootstrap import remaining_conditions
from scripts.shared.samples import CONDITIONS
from scripts.shared.style import CHANCE, DASH, GRID, MONKEYS, STYLE, register_fonts
from uncertainty.data.datasets import DATASET_PATHS, SUBJECTS, frozen_split, group_datasets
from uncertainty.paths import ROOT
from uncertainty.task import make_geometry

from .panel_a import OUTPUT

TABLES = ROOT / "data" / "paper" / "figure1"
METRICS = ("optimal", "top2", "fixations")
N_BOOT = 10000


def observations(monkey):
    paths = make_geometry(1).paths - 1
    parts = []
    for condition, name in zip(CONDITIONS, group_datasets(SUBJECTS[monkey.lower()]), strict=True):
        split = frozen_split(name)
        ids = split["train"] + split["validation"] + split["test"]
        frame = joblib.load(DATASET_PATHS[name]).set_index("trial_uid").loc[ids]
        values = np.stack(frame.node_values)
        scores = values[:, paths].sum(axis=2)
        chosen = np.take_along_axis(values, np.stack(frame.chosen_path) - 1, axis=1).sum(axis=1)
        best = scores.max(axis=1)
        second = np.partition(scores, -2, axis=1)[:, -2]
        parts.append(
            pd.DataFrame(
                dict(
                    monkey=monkey,
                    condition=condition,
                    session=frame.session_id.astype(str).to_numpy(),
                    optimal=(chosen == best).astype(int),
                    top2=(chosen >= second).astype(int),
                    top2_chance=(scores >= second[:, None]).mean(axis=1),
                    fixations=frame.fixation_seq.map(len).to_numpy(),
                    chance=(scores == best[:, None]).mean(axis=1),
                )
            )
        )
    return pd.concat(parts, ignore_index=True)


def summarise(seed=1234):
    """Trial-weighted means and percentile intervals from resampled recording days."""
    rng = np.random.default_rng(seed)
    results, sessions = [], []
    for monkey in MONKEYS:
        data = observations(monkey)
        for conditions in (CONDITIONS[:1], CONDITIONS[1:]):
            if monkey == "Xixi" and conditions[0] == CONDITIONS[1]:
                rng = remaining_conditions("cd", seed)
            block = data.loc[data.condition.isin(conditions)]
            days = sorted(block.session.unique())
            # Use the same resampled days for all masked conditions and outcomes.
            if len(days) > 1:
                draws = rng.integers(len(days), size=(N_BOOT, len(days)))
            for condition in conditions:
                trials = block.loc[block.condition == condition]
                grouped = trials.groupby("session")
                totals = grouped[list(METRICS)].sum().reindex(days)
                totals["n"] = grouped.size()
                if totals.isna().any().any():
                    raise ValueError(f"Unpaired recording days for {monkey} {condition}")
                daily = totals[list(METRICS)].div(totals.n, axis=0)
                sessions.append(
                    daily.assign(monkey=monkey, condition=condition, n=totals.n).reset_index()
                )
                if len(days) > 1:
                    sample = totals.to_numpy()[draws].sum(axis=1)
                    means = sample[:, :-1] / sample[:, -1:]
                    unit = "session"
                else:
                    # Fallback for data without distinct recording days.
                    obs = trials[list(METRICS)].to_numpy()
                    means = np.empty((N_BOOT, len(METRICS)))
                    for i in range(0, N_BOOT, 200):
                        chunk = means[i : i + 200]
                        idx = rng.integers(len(obs), size=(len(chunk), len(obs)))
                        chunk[:] = obs[idx].mean(axis=1)
                    unit = "trial"
                row = dict(
                    monkey=monkey,
                    condition=condition,
                    trials=len(trials),
                    sessions=len(days),
                    unit=unit,
                    chance=trials.chance.mean(),
                    optimal_trials=trials.optimal.sum(),
                    top2_trials=trials.top2.sum(),
                    top2_chance=trials.top2_chance.mean(),
                    fixation_total=trials.fixations.sum(),
                    bootstrap=N_BOOT,
                    seed=seed,
                )
                for i, key in enumerate(METRICS):
                    row[key] = trials[key].mean()
                    row[key + "_low"], row[key + "_high"] = np.quantile(means[:, i], [0.025, 0.975])
                results.append(row)
    return pd.DataFrame(results), pd.concat(sessions, ignore_index=True)


def choice_panel(summary):
    """Compare each monkey to its own tie-aware random choice rates."""
    fig = plt.figure(figsize=(183 / 25.4, 58 / 25.4))
    x = np.arange(len(CONDITIONS))
    for i, (monkey, (color, marker)) in enumerate(MONKEYS.items()):
        ax = fig.add_axes([(13 + 88 * i) / 183, 10 / 58, 79 / 183, 42 / 58])
        group = summary.loc[summary.monkey == monkey].set_index("condition").loc[list(CONDITIONS)]
        ax.set_title(monkey, fontsize=7.5, weight="bold", pad=2)
        if i == 0:
            ax.set_ylabel("Choice rate")
            ax.text(
                -0.129, 1.025, "c", transform=ax.transAxes, fontsize=8, weight="bold", va="bottom"
            )
        for key, label, top2 in (("optimal", "Optimal", False), ("top2", "Top 2 by reward", True)):
            y = group[key].to_numpy()
            ax.plot(
                x,
                y,
                color=color,
                lw=1.05,
                ls="--" if top2 else "-",
                marker=marker,
                mfc="white" if top2 else color,
                mec=color if top2 else "white",
                ms=3,
                mew=0.75 if top2 else 0.32,
                label=label,
                zorder=3,
            )
            ax.errorbar(
                x,
                y,
                yerr=[y - group[key + "_low"].to_numpy(), group[key + "_high"].to_numpy() - y],
                fmt="none",
                color="#253442",
                elinewidth=0.9,
                capsize=2.55,
                capthick=0.65,
                zorder=2,
            )
        # All trials have a unique best path. Tied runners-up vary by condition.
        (chance,) = group.chance.unique()
        ax.axhline(chance, color=CHANCE, lw=0.7, label="Chance (optimal)", zorder=1)
        top2_rates = group.top2_chance.to_numpy()
        ax.plot(
            np.r_[-0.5, x, x[-1] + 0.5],
            np.r_[top2_rates[0], top2_rates, top2_rates[-1]],
            color=CHANCE,
            lw=0.7,
            ls=DASH,
            label="Chance (top 2)",
            zorder=1,
        )
        ax.set(
            xticks=x,
            xticklabels=CONDITIONS,
            xlim=(-0.5, x[-1] + 0.5),
            ylim=(0, 1),
            yticks=np.arange(0, 1.01, 0.2),
            xlabel="Contrast",
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.45)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=2.5, pad=2, width=0.65)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 0.133),
            fontsize=6.1,
            borderaxespad=.25,
            borderpad=.23,
            frameon=False,
            ncol=2,
            handlelength=1.8,
            handletextpad=0.4,
            columnspacing=.85,
            labelspacing=0.32,
        )
    return fig


def fixation_panel(summary):
    fig = plt.figure(figsize=(89 / 25.4, 57 / 25.4))
    ax = fig.add_axes([13 / 89, 10 / 57, 74 / 89, 42 / 57])
    ax.text(
        -0.125,
        1.025,
        "d",
        transform=ax.transAxes,
        weight="bold",
        fontsize=8,
        ha="left",
        va="bottom",
    )
    x = np.arange(len(CONDITIONS))
    ax.set(ylim=(0, 14), yticks=np.arange(0, 15, 2), ylabel="Fixations per trial")
    for monkey, (color, marker) in MONKEYS.items():
        group = summary.loc[summary.monkey == monkey].set_index("condition").loc[list(CONDITIONS)]
        y = group["fixations"].to_numpy()
        low, high = group["fixations_low"].to_numpy(), group["fixations_high"].to_numpy()
        ax.plot(x, y, color=color, lw=1.05, ls="-", zorder=2)
        ax.errorbar(
            x,
            y,
            yerr=[y - low, high - y],
            fmt="none",
            color="#253442",
            elinewidth=0.9,
            capsize=2.55,
            capthick=0.65,
            zorder=3,
        )
        ax.plot(
            x,
            y,
            ls="none",
            marker=marker,
            ms=3.0,
            color=color,
            mew=0.32,
            mfc=color,
            mec="white",
            zorder=4,
        )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.set(xticks=x, xticklabels=CONDITIONS, xlim=(-0.53, 4.48), xlabel="Contrast")
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.65, pad=2)
    handles = [
        Line2D(
            [],
            [],
            ls="-",
            lw=1.05,
            marker=marker,
            ms=3.5,
            color=color,
            markeredgewidth=0.75,
            label=name,
        )
        for name, (color, marker) in MONKEYS.items()
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        ncol=1,
        handlelength=1,
        handletextpad=0.35,
        labelspacing=0.3,
        borderaxespad=0.35,
    )
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    summary, sessions = summarise(args.seed)
    args.table_dir.mkdir(exist_ok=True, parents=True)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    summary.to_csv(args.table_dir / "cd_behavior_summary.csv", index=False)
    sessions.to_csv(args.table_dir / "cd_session_means.csv", index=False)
    register_fonts()
    with mpl.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 7, "axes.linewidth": 0.65}):
        for stem, render in (
            ("c_optimal_choice", choice_panel),
            ("d_fixation_count", fixation_panel),
        ):
            fig = render(summary)
            for ext in ("png", "svg", "pdf"):
                fig.savefig(args.output_dir / f"{stem}.{ext}", dpi=600)
            plt.close(fig)


if __name__ == "__main__":
    main()
