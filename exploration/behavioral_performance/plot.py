"""Render the behavioral analyses from their saved tables."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.paper.figure1.analyze import CONDITIONS, GROUPS
from scripts.paper.figure1.plot import set_style
from scripts.paper.style import COLORS, CONDITION_NAMES, INK, MONKEY_MARKERS, legend, monkey_handles


HERE = Path(__file__).resolve().parent
TABLE_DIR = HERE / "tables"
FIGURE_DIR = HERE / "figures"
PAPER_WIDTH = 183 / 25.4
POINTS = np.arange(len(CONDITIONS))
PERCENT_AXIS = dict(ylim=(-3, 103), yticks=[0, 50, 100])
DEPTH_COLORS = ("#0072B2", "#009E73", "#D55E00")
SIGN_COLORS = {"above": ("#0072B2", "Above chance"),
               "below": ("#D55E00", "Below chance"),
               "none": ("#777777", "n.s.")}
HISTORIES = {"a_only": ("A only", "#0072B2", -.14),
             "b_only": ("B only", "#D55E00", .14),
             "both": ("Both", "#7B3294", 0.)}
TARGET_GROUPS = {"first_visit": ("First visit", "#0072B2", "-"),
                 "revisit": ("Revisit", "#D55E00", "--")}
REWARD_COLORS = {6: "#2D91B0", 5: "#429F9A", 4: "#78AB77",
                 3: "#B8A019", 2: "#EB8809", 1: "#D6392B"}


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=450)
    plt.close(fig)


def facet_grid(xlabel, ylabel, sections=1):
    set_style()
    monkeys = tuple(GROUPS) * sections
    fig, axes = plt.subplots(len(monkeys), len(CONDITIONS), figsize=(PAPER_WIDTH, 78 * sections / 25.4),
                             sharex=True, sharey=True, layout="constrained")
    for row, monkey in enumerate(monkeys):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(CONDITION_NAMES[condition], color=COLORS[condition], pad=4)
            if col == 0:
                ax.set_ylabel(monkey)
    fig.supxlabel(xlabel, fontsize=6.5)
    fig.supylabel(ylabel, fontsize=6.5)
    return fig, axes


def facet_rows(table, axes):
    for row, monkey in enumerate(GROUPS):
        for col, condition in enumerate(CONDITIONS):
            part = table.loc[table.monkey.eq(monkey) & table.condition.eq(condition)]
            yield axes[row, col], part, monkey, condition


def points(ax, x, y, lower, upper, color=INK, marker="o", linestyle="none"):
    ax.plot(x, y, color=color, marker=marker, ls=linestyle, ms=2.8, lw=.8)
    ax.vlines(x, lower, upper, color=color, lw=.65)


def panel_letter(ax, letter):
    ax.text(0, 1.055, letter, transform=ax.transAxes, fontsize=8, weight="bold", va="bottom")


def condition_axis(ax):
    ax.set(xticks=POINTS, xticklabels=[CONDITION_NAMES[c] for c in CONDITIONS],
           xlim=(-.4, len(CONDITIONS) - .6))
    ax.spines[["top", "right"]].set_visible(False)


def plot_performance(table, weights, directory):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(PAPER_WIDTH, 108 / 25.4), sharex="col", layout="constrained")
    for ax, metric, label, letter in zip(axes[0], ("optimal", "reward"),
                                         ("Optimal paths (%)", "Reward / maximum (%)"), "ab"):
        condition_axis(ax)
        panel_letter(ax, letter)
        ax.set_ylabel(label)
        if metric == "reward":
            bottom = 5 * np.floor(20 * table.reward_lower.min())
            ax.set(ylim=(bottom, 101), yticks=np.arange(bottom, 101, 5))
        else:
            ax.set(ylim=(0, 103), yticks=[0, 25, 50, 75, 100])
        for offset, (monkey, marker) in zip((-.09, .09), MONKEY_MARKERS.items()):
            part = table.loc[table.monkey.eq(monkey)].set_index("condition")
            for x, condition in zip(POINTS, CONDITIONS):
                entry = part.loc[condition]
                points(ax, x + offset, 100 * entry[f"{metric}_rate"],
                       100 * entry[f"{metric}_lower"], 100 * entry[f"{metric}_upper"],
                       COLORS[condition], marker)
    legend(axes[0, 0], monkey_handles(), loc="lower right", ncol=2)
    draw_weights(weights, axes[1])
    fig.supxlabel("Contrast", fontsize=6.5)
    save(fig, directory, "01_performance_and_reward_weights")


def draw_weights(table, axes):
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    for ax, monkey, letter in zip(axes, GROUPS, "cd"):
        condition_axis(ax)
        panel_letter(ax, letter)
        ax.set(title=monkey, ylim=(min(0, table.lower.min()), table.upper.max() * 1.17))
        for depth, (color, offset) in enumerate(zip(DEPTH_COLORS, (-.17, 0, .17)), start=1):
            part = table.loc[table.monkey.eq(monkey) & table.depth.eq(depth)]
            part = part.set_index("condition").loc[list(CONDITIONS)]
            points(ax, POINTS + offset, part.coefficient, part.lower, part.upper,
                   color, MONKEY_MARKERS[monkey])
    handles = [Line2D([], [], color=color, marker="o", ls="none", ms=2.8, label=f"Depth {depth}")
               for depth, color in enumerate(DEPTH_COLORS, start=1)]
    legend(axes[0], handles, loc="upper right", ncol=3)
    axes[0].set_ylabel("Reward coefficient")


def plot_transitions(table, directory):
    set_style()
    fig, axes = plt.subplots(4, len(CONDITIONS), figsize=(PAPER_WIDTH, 144 / 25.4),
                             sharex=True, sharey="row", layout="constrained")
    order = table.transition_type.unique()
    x_max = max(51, 100 * table.upper.max() + 3)
    groups = [(monkey, directions) for monkey in GROUPS for directions in (("above",), ("below", "none"))]
    for row, (monkey, directions) in enumerate(groups):
        subset = table.loc[table.monkey.eq(monkey) & table.significance_direction.isin(directions)]
        visible_types = set(subset.transition_type)
        types = [kind for kind in order if kind in visible_types]
        positions = {kind: i for i, kind in enumerate(types)}
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            part = subset.loc[subset.condition.eq(condition)]
            ax.hlines(part.transition_type.map(positions), 100 * part.lower, 100 * part.upper,
                      color=".45", lw=.65)
            for direction in directions:
                entries = part.loc[part.significance_direction.eq(direction)]
                ax.plot(100 * entries.observed, entries.transition_type.map(positions),
                        color=SIGN_COLORS[direction][0], marker=MONKEY_MARKERS[monkey], ls="none", ms=2.8)
            ax.set(xlim=(-2, x_max), xticks=[0, 25, 50], ylim=(len(types) - .44, -.56),
                   yticks=np.arange(len(types)), yticklabels=[kind.replace("_", " ").capitalize() for kind in types])
            ax.tick_params(axis="y", length=0)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if row == 0:
                ax.set_title(CONDITION_NAMES[condition], color=COLORS[condition], pad=4)
            if col == 0:
                ax.set_ylabel(monkey, labelpad=5)
                panel_letter(ax, "abcd"[row])
    handles = [Line2D([], [], marker="o", ls="none", color=color, ms=2.8, label=label)
               for color, label in SIGN_COLORS.values()]
    legend(axes[1, -1], handles, loc="upper right")
    fig.supxlabel("Transitions (%)", fontsize=6.5)
    save(fig, directory, "02_fixation_transitions")


def child_axes(ax):
    ax.axhline(50, color=".72", lw=.6, ls="--")
    ax.axvline(0, color=".86", lw=.55)


def plot_history(table, directory):
    fig, axes = facet_grid("Prior fixations (A − B)", "Look at child A (%)", sections=2)
    for row, panel, letter in ((0, "4B", "a"), (2, "4C", "b")):
        panel_letter(axes[row, 0], letter)
        series = HISTORIES if panel == "4C" else {"all": ("All", INK, 0.)}
        rows = table.loc[table.panel.eq(panel) & table.plotted]
        for ax, part, monkey, _ in facet_rows(rows, axes[row:row + 2]):
            child_axes(ax)
            for history, (_, color, offset) in series.items():
                values = part.loc[part.history.eq(history)]
                points(ax, values.difference + offset, 100 * values.proportion,
                       100 * values.lower, 100 * values.upper, color, MONKEY_MARKERS[monkey])
            ax.set(xlim=(-4.55, 4.55), xticks=[-4, -2, 0, 2, 4], **PERCENT_AXIS)
    handles = [Line2D([], [], color=color, marker="o", ls="none", ms=2.8, label=label)
               for label, color, _ in HISTORIES.values()]
    legend(axes[2, 0], handles, loc="upper right").set_title("Previously fixated", prop={"size": 5.2})
    save(fig, directory, "03_child_fixation_history")


def plot_depth_shares(table, directory):
    fig, axes = facet_grid("Target depth", "Share of switches (%)")
    for ax, part, monkey, _ in facet_rows(table, axes):
        for group, (_, color, linestyle) in TARGET_GROUPS.items():
            values = part.loc[part.history.eq(group)].sort_values("depth")
            points(ax, values.depth, 100 * values.proportion, 100 * values.lower, 100 * values.upper,
                   color, MONKEY_MARKERS[monkey], linestyle)
        ax.set(xlim=(.75, 3.25), xticks=[1, 2, 3], **PERCENT_AXIS)
    handles = [Line2D([], [], color=color, ls=linestyle, label=label)
               for label, color, linestyle in TARGET_GROUPS.values()]
    legend(axes[0, 1], handles, loc="upper right")
    save(fig, directory / "supplementary", "S01_switching_target_depth")


def plot_fixation_choice(table, directory, depth=0):
    label = f"Depth {depth} · On chosen path (%)" if depth else "On chosen path (%)"
    fig, axes = facet_grid("Exploration fixations", label)
    for ax, part, monkey, _ in facet_rows(table.loc[table.depth.eq(depth) & table.plotted], axes):
        for reward, color in REWARD_COLORS.items():
            values = part.loc[part.reward.eq(reward)].sort_values("fixation_count")
            x = values.fixation_count + (reward - 3.5) * .055
            points(ax, x, 100 * values.proportion, 100 * values.lower, 100 * values.upper,
                   color, MONKEY_MARKERS[monkey], "-")
        ax.set(xlim=(-.30, 3.30), xticks=range(4), **PERCENT_AXIS)
    handles = [Line2D([], [], color=color, marker="o", ms=2.8, label=str(reward))
               for reward, color in REWARD_COLORS.items()]
    legend(axes[0, 0], handles, loc="lower right", ncol=3).set_title("Node reward", prop={"size": 5.2})
    if depth:
        save(fig, directory / "supplementary", f"S{depth + 1:02d}_fixations_and_choice_depth_{depth}")
    else:
        save(fig, directory, "04_fixations_and_choice")


def plot_fixation_counts(trials, summary, tests, child_summary, directory, *, seed=1234):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(PAPER_WIDTH, 112 / 25.4),
                             sharey=True, layout="constrained")
    rng = np.random.default_rng(seed)
    condition_index = {c: i for i, c in enumerate(CONDITIONS)}
    child_points = POINTS + len(CONDITIONS) + .75
    condition_labels = ["No\nmask" if c == "reference" else CONDITION_NAMES[c] for c in CONDITIONS]
    y_max = 0
    for col, monkey in enumerate(GROUPS):
        data = trials.loc[trials.monkey.eq(monkey)]
        groups = {c: data.loc[data.condition.eq(c)].sort_values("trial_uid") for c in CONDITIONS}
        samples = {c: group.iloc[rng.choice(len(group), min(len(group), 120), replace=False)]
                   for c, group in groups.items()}
        jitter = {c: rng.uniform([-.24, -.20], [.24, .20], size=(len(sample), 2))
                  for c, sample in samples.items()}
        child_panel = child_summary.loc[child_summary.monkey.eq(monkey)].set_index("condition")
        child_rates = 100 * child_panel.loc[list(CONDITIONS), "proportion"].to_numpy()
        for row, (count_type, label) in enumerate((
            ("deduplicated", "Deduplicated"),
            ("before_deduplication", "Before deduplication"),
        )):
            ax = axes[row, col]
            ax.set(xticks=np.r_[POINTS, child_points], xticklabels=condition_labels * 2,
                   xlim=(-.54, child_points[-1] + .54))
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="x", labelsize=5.5)
            ax.tick_params(axis="y", labelleft=True)
            ax.axvline((POINTS[-1] + child_points[0]) / 2, color=".87", lw=.55)
            panel_letter(ax, "abcd"[2 * row + col])
            if row == 0:
                ax.set_title(monkey, fontsize=8)
            ax.set_ylabel(f"{label}\nFixations per trial" if col == 0 else "Fixations per trial")
            ax.set_axisbelow(True)
            child_ax = ax.twinx()
            child_ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100],
                         ylabel="Higher-reward child (%)")
            child_ax.spines[["top", "left", "bottom"]].set_visible(False)
            child_ax.hlines(50, child_points[0] - .40, child_points[-1] + .40,
                            color=".44", lw=.65, ls="--", zorder=3)
            for x, condition, rate in zip(child_points, CONDITIONS, child_rates):
                color = COLORS[condition]
                child_ax.bar(x, rate, width=.67, color=color, alpha=.46, linewidth=0)
                child_ax.hlines(rate, x - .335, x + .335, color=color, lw=1)
                child_ax.text(x, rate + 1.45, f"{rate:.1f}", ha="center", va="bottom", fontsize=5)

            panel = summary.loc[summary.monkey.eq(monkey) & summary.count_type.eq(count_type)]
            panel = panel.set_index("condition").loc[list(CONDITIONS)]
            shown_top = 0
            for x, condition in enumerate(CONDITIONS):
                color = COLORS[condition]
                mean = panel.at[condition, "mean"]
                ax.bar(x, mean, width=.58, color=color, alpha=.27, linewidth=0)
                values = samples[condition][count_type].to_numpy()
                dx, dy = jitter[condition].T
                y = values + np.where(values == 0, np.abs(dy), dy)
                shown_top = max(shown_top, mean, float(y.max()))
                ax.scatter(x + dx, y, s=2,
                           marker=MONKEY_MARKERS[monkey], color=color, alpha=.44,
                           linewidths=0)
                ax.hlines(mean, x - .29, x + .29, color=color, lw=1.15, zorder=4)
                ax.text(x, mean + .35, f"{mean:.2f}", ha="center", va="bottom", fontsize=5,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.22), zorder=5)

            brackets = tests.loc[
                tests.monkey.eq(monkey) & tests.count_type.eq(count_type)
                & tests.condition_b.map(condition_index).eq(tests.condition_a.map(condition_index) + 1)
                & tests.stars.fillna("").ne("")
            ]
            height = shown_top + 1.45
            for a, b, stars in brackets[["condition_a", "condition_b", "stars"]].itertuples(index=False):
                left, right = condition_index[a] + .10, condition_index[b] - .10
                ax.plot([left, left, right, right], [height - .55, height, height, height - .55],
                        color=INK, lw=.55)
                ax.text((left + right) / 2, height + .05, stars, ha="center", va="bottom", fontsize=7)
            y_max = max(y_max, shown_top if brackets.empty else height)

    axes[0, 0].set_ylim(0, y_max + 2.2)
    axes[0, 0].set_yticks(np.arange(0, y_max + 1, 5))
    fig.supxlabel("Contrast", fontsize=6.5)
    save(fig, directory, "05_fixation_count_by_contrast")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=TABLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args()
    directory = args.output_dir

    def read(name):
        return pd.read_csv(args.tables_dir / f"{name}.csv")

    plot_performance(read("performance"), read("reward_weights"), directory)
    plot_transitions(read("fixation_transitions"), directory)
    plot_history(read("child_fixation_points"), directory)
    plot_depth_shares(read("switching_target_depth"), directory)
    choice = read("fixations_and_choice")
    for depth in sorted(choice.depth.unique()):
        plot_fixation_choice(choice, directory, depth)
    fixation_count_tables = ("fixation_count_trials", "fixation_count_summary",
                             "fixation_count_tests", "higher_reward_child")
    if all((args.tables_dir / f"{name}.csv").exists() for name in fixation_count_tables):
        plot_fixation_counts(*(read(name) for name in fixation_count_tables), directory)


if __name__ == "__main__":
    main()
