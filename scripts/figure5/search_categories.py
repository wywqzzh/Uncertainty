"""Figure 5e,f. Exclusive search categories and their conditional random-gaze baselines."""

import argparse

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter
from scipy.stats import t as student

from scripts.shared.style import (
    CHANCE,
    DASH,
    GREY,
    GRID,
    INK,
    MONKEYS,
    PLOT_STYLE,
    TEAL,
    VIOLET,
    register_fonts,
)
from uncertainty.data.datasets import DATASET_PATHS

from .competitive_path import top_two
from .first_high_path import collect as first_events
from .first_high_path import next_recorded
from .panels_ab import OUTPUT, TABLES
from .shared_followup import LABELS, PATH_LABELS, classify, random_gaze, with_choice

STEMS = ("e_search_composition", "f_search_vs_chance")
SUMMARY = "ef_search_categories.csv"
EVENTS = "ef_search_events.csv"
COLORS = (VIOLET, TEAL, "#F4C469", "#CBD6DF")
XS = np.arange(len(MONKEYS))


def collect():
    """Align the first qualifying prefix with unmerged gaze records and classify the next look."""
    events = first_events()
    rows = []
    for dataset, group in events.groupby("dataset"):
        path = DATASET_PATHS[dataset].with_name(dataset.removesuffix("_dedup") + ".joblib")
        trials = joblib.load(path).set_index("trial_uid").loc[group.trial]
        np.testing.assert_array_equal(trials.session_id.astype(str), group.session.astype(str))
        for e, tr in zip(group.itertuples(), trials.itertuples(), strict=True):
            seq = tr.fixation_seq
            t, nxt = next_recorded(seq, e.step, e.current, e.following)
            if np.isnan(nxt):
                continue
            alternatives = top_two(e.choice_probs, e.target)
            first, further, revised = classify(e.target, alternatives, seq, t)
            target = f"P{e.target + 1}"
            choice = PATH_LABELS[tuple(tr.chosen_path)]
            category = with_choice(further, revised, target, choice)
            # The random first draw can land on Shared even if the recorded one did not.
            stop_after_next = t + 1 == len(seq)
            chance_c, chance_a = random_gaze(
                e.target,
                alternatives,
                stop_after_next=stop_after_next,
                chose_target=choice == target,
            )
            rows.append(
                dict(
                    monkey=e.monkey,
                    condition=e.condition,
                    dataset=dataset,
                    session=e.session,
                    trial=e.trial,
                    step=e.step,
                    recorded_step=t,
                    target=target,
                    value=e.value,
                    entropy=e.entropy,
                    competitor="|".join(f"P{p+1}" for p in alternatives),
                    p_choice_target=e.choice_probs[e.target],
                    p_choice_top1=e.choice_probs[alternatives[0]],
                    p_choice_top2=e.choice_probs[alternatives[1]],
                    current=e.current,
                    next_node=int(nxt),
                    original=first,
                    followup=further,
                    further_node=seq[t + 1] if first == "Shared" and t + 1 < len(seq) else None,
                    stop_choice=choice if further == "Stop" else None,
                    category=category,
                    stop_after_next=stop_after_next,
                    chose_target=choice == target,
                    chance_confirmation=chance_c,
                    chance_alternative=chance_a,
                )
            )
    return pd.DataFrame(rows)


def session_interval(values, sessions):
    """Mean and 95% cluster-robust interval with session-level t reference."""
    ix, levels = pd.factorize(sessions)
    g = len(levels)
    estimate = values.mean()
    scores = np.bincount(ix, weights=(values - estimate) / len(values))
    se = np.linalg.norm(scores) * np.sqrt(g / (g - 1))
    width = student.ppf(0.975, g - 1) * se
    return estimate, estimate - width, estimate + width


def summarize(data):
    """Use the same resolved category counts in both panels."""
    rows = []
    for name, d in data.groupby("monkey"):
        base = dict(monkey=name, trials=len(d), sessions=d.session.nunique())
        for category in LABELS:
            y = d.category.eq(category).astype(float)
            counts = dict(**base, category=category, hits=int(y.sum()), rate=y.mean())
            rows.append(dict(**counts, panel="e"))
            if category not in ("Confirmation", "Alternative"):
                continue
            baseline = d[f"chance_{category.lower()}"]
            row = dict(**counts, panel="f", chance=baseline.mean())
            for key, values in (("rate", y), ("difference", y - baseline)):
                row[key], row[key + "_low"], row[key + "_high"] = session_interval(
                    values, d.session
                )
            rows.append(row)
    table = pd.DataFrame(rows).sort_values(["monkey", "panel"], ignore_index=True)
    np.testing.assert_allclose(table[table.panel == "e"].groupby("monkey").rate.sum(), 1)
    return table


def axes_style(ax, table):
    n = table.groupby("monkey").trials.first()
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.8)
    ax.grid(axis="y", lw=0.45, color=GRID)
    ax.set(xticks=XS, xticklabels=[f"{name}\n(n = {n[name]})" for name in MONKEYS])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def export(fig, stem):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=400, facecolor="white")
    plt.close(fig)


def composition(table):
    fig, ax = plt.subplots(figsize=(2.45, 3.0))
    fig.subplots_adjust(left=0.218, right=0.975, top=0.84, bottom=0.15)
    fig.text(0.018, 0.982, "e", fontsize=8.9, weight="bold", va="top")
    axes_style(ax, table)
    ax.set(xlim=(-0.55, 1.55), ylim=(0, 1), yticks=np.arange(6) / 5, ylabel="Share of trials")
    bottom = np.zeros(len(MONKEYS))
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        values = (
            table[table.category == label].set_index("monkey").loc[list(MONKEYS), "rate"].to_numpy()
        )
        ax.bar(XS, values, width=0.70, bottom=bottom, color=color, label=label, zorder=2)
        for x, y in zip(XS, bottom + values / 2, strict=True):
            ax.text(
                x,
                y,
                f"{values[x]:.1%}",
                color="white" if i < 2 else INK,
                ha="center",
                va="center",
                weight="bold",
                fontsize=6.65,
            )
        bottom += values
        if i < 3:
            ax.hlines(bottom, XS - 0.35, XS + 0.35, color="white", linewidth=0.55, zorder=3)
    handles, labels = ax.get_legend_handles_labels()
    order = (0, 2, 1, 3)  # Place Confirmation and Alternative in the first row.
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.35,
        labelspacing=0.55,
        fontsize=6.65,
    )
    export(fig, STEMS[0])


def comparison(table):
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.85), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.905, bottom=0.16, wspace=0.10)
    fig.text(0.008, 0.982, "f", fontsize=10.3, weight="bold", va="top")
    axes[0].set_ylabel("Share of trials")
    for ax, label, color in zip(axes, LABELS[:2], COLORS[:2], strict=True):
        axes_style(ax, table)
        d = table[table.category == label].set_index("monkey").loc[list(MONKEYS)]
        ax.set(xlim=(-0.44, 1.64), ylim=(0, 0.602), yticks=np.arange(7) / 10, title=label)
        ax.bar(XS, d.rate, width=0.49, color=color, zorder=2)
        ax.errorbar(
            XS,
            d.rate,
            yerr=[d.rate - d.rate_low, d.rate_high - d.rate],
            fmt="none",
            color=INK,
            capsize=2.5,
            elinewidth=0.9,
            capthick=0.9,
            zorder=5,
        )
        for x, row in zip(XS, d.itertuples(), strict=True):
            ax.text(
                x,
                min(0.028, row.rate_low / 2),
                f"{row.rate:.1%}",
                ha="center",
                va="center",
                weight="bold",
                color="white",
                fontsize=6.95,
            )
            ends = [x - 0.31, x + 0.31]
            ax.plot(ends, [row.chance] * 2, lw=2.3, color="white", zorder=3)
            ax.plot(
                ends,
                [row.chance] * 2,
                color=CHANCE,
                ls=DASH,
                lw=1.05,
                zorder=4,
                label="Random gaze" if x == 0 else None,
            )
            ax.text(
                x + 0.33,
                row.chance,
                f"{row.chance:.1%}",
                ha="left",
                va="center",
                color=GREY,
                fontsize=6.65,
            )
        ax.legend(loc="upper left", bbox_to_anchor=(0, 0.98), fontsize=6.75, handlelength=2.6, borderaxespad=0.35)
    export(fig, STEMS[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use the saved e,f statistics")
    args = parser.parse_args()
    if args.plot_only:
        table = pd.read_csv(TABLES / SUMMARY)
    else:
        torch.set_num_threads(1)
        data = collect()
        table = summarize(data)
        TABLES.mkdir(parents=True, exist_ok=True)
        data.to_csv(TABLES / EVENTS, index=False)
        table.to_csv(TABLES / SUMMARY, index=False)
    print(table.round(4).to_string(index=False))
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        composition(table[table.panel == "e"])
        comparison(table[table.panel == "f"])


if __name__ == "__main__":
    main()
