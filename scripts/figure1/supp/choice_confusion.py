"""Plot choice patterns conditional on the optimal path, including ties in denominators."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.shared.style import MONKEYS, STYLE, register_fonts
from uncertainty.data.datasets import SUBJECTS, group_datasets

from ..panel_a import OUTPUT
from ..panels_cd import CONDITIONS
from .path_patterns import TABLE_DIR, trial_patterns

ROWS = ("ccc", "cic", "icc", "iic")
COLS = ROWS + tuple(code[:2] + "i" for code in ROWS)
GROUPS = {
    "No tie": COLS,
    "Tie at level 2": ("ctc", "itc", "cti", "iti"),
    "Tie at level 3": ("cct", "cit", "ict", "iit"),
    "Both ties": ("ctt", "itt"),
}
ALL_COLS = sum(GROUPS.values(), ())
FIG_DIR = OUTPUT / "supp" / "choice_confusion"


def summarise():
    parts = []
    details = []
    for monkey in MONKEYS:
        datasets = group_datasets(SUBJECTS[monkey.lower()])
        for condition, dataset in zip(CONDITIONS, datasets, strict=True):
            codes, optimal, chosen = trial_patterns(dataset)
            if set(optimal) != set(ROWS) or not np.isin(codes, ALL_COLS).all():
                raise ValueError(f"Unexpected path patterns in {dataset}")
            pairs = pd.DataFrame(dict(optimal=optimal, chosen=chosen))
            parts.append(pairs.assign(monkey=monkey, condition=condition))
            for row in ROWS:
                subset = optimal == row
                options, choices = codes[subset], chosen[subset]
                for group, labels in GROUPS.items():
                    for code in labels:
                        # Several paths in one tree can share a code when siblings tie.
                        available = int((options == code).any(axis=1).sum())
                        n = int((choices == code).sum())
                        details.append(
                            dict(
                                monkey=monkey,
                                condition=condition,
                                optimal=row,
                                chosen=code,
                                tie_group=group,
                                n=n,
                                row_trials=len(choices),
                                available_trials=available,
                                fraction=n / len(choices),
                            )
                        )
    data = pd.concat(parts, ignore_index=True)
    tables = []
    for keys in (["monkey", "condition"], ["monkey"], []):
        counts = (
            data.groupby(keys + ["optimal", "chosen"]).size().rename("n").reset_index()
        )
        counts["row_trials"] = counts.groupby(keys + ["optimal"]).n.transform("sum")
        counts["fraction"] = counts.n / counts.row_trials
        for key in ("monkey", "condition"):
            if key not in keys:
                counts[key] = "All"
        tables.append(counts)
    return pd.concat(tables, ignore_index=True), pd.DataFrame(details)


def probability_map():
    # Retain contrast among low-frequency errors on the same scale as correct choices.
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "rates",
        [
            (0, "#f6faff"),
            (0.1, "#c8e2f3"),
            (0.35, "#6aaed6"),
            (0.6, "#2166a0"),
            (1, "#082f60"),
        ],
    )
    cmap.set_bad("#efefef")
    return cmap


def plot(table, subjects, output):
    width, height = (183 if len(subjects) == 2 else 89), 66
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    for k, monkey in enumerate(subjects):
        summary = table.loc[table.monkey.eq(monkey) & table.condition.eq("All")]
        matrix = summary.pivot(
            index="optimal", columns="chosen", values="fraction"
        ).loc[list(ROWS)]
        ties = matrix.filter(regex="t").sum(axis=1)
        values = matrix.reindex(columns=COLS).fillna(0).to_numpy()
        np.testing.assert_allclose(values.sum(axis=1) + ties, 1)
        ax = fig.add_axes([(13 + 94 * k) / width, 24 / height, 64 / width, 32 / height])
        im = ax.imshow(values, cmap=probability_map(), vmin=0, vmax=1, interpolation="nearest")
        ax.set(
            xticks=range(8),
            xticklabels=[code.upper() for code in COLS],
            yticks=range(4),
            yticklabels=[code.upper() for code in ROWS],
            xlabel="Chosen path type",
            ylabel="Optimal path type",
        )
        ax.tick_params(length=0, pad=2)
        ax.spines[:].set_visible(False)
        for x in np.arange(0.5, 7, 1):
            ax.axvline(x, color="white", lw=0.65)
        for y in np.arange(0.5, 3, 1):
            ax.axhline(y, color="white", lw=0.65)
        ax.axvline(3.5, color="#647687", lw=0.6)
        for (i, j), value in np.ndenumerate(values):
            label = "<0.1" if 0 < value < 0.0005 else f"{100*value:.1f}"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                weight="bold" if i == j else "normal",
                color="white" if value >= 0.5 else "#122739",
            )
        title = "Both monkeys" if monkey == "All" else monkey
        ax.set_title(
            f"{title}  (n = {summary.n.sum():,})", fontsize=7.5, pad=5, weight="bold"
        )
        for i, share in enumerate(ties):
            ax.text(8.27, i, f"{share:.1%}", ha="center", va="center", color="#495965")
        ax.text(8.27, -0.89, "Ties", ha="center", va="center", color="#495965")
    bar_width = 60 if len(subjects) == 1 else 88
    cax = fig.add_axes(
        [0.5 - bar_width / (2 * width), 8.7 / height, bar_width / width, 2.3 / height]
    )
    bar = fig.colorbar(
        im,
        cax=cax,
        orientation="horizontal",
        ticks=np.linspace(0, 1, 6),
        format=mpl.ticker.PercentFormatter(1, decimals=0),
    )
    bar.ax.tick_params(length=1.6, width=0.5, pad=1)
    bar.outline.set_visible(False)
    bar.set_label("Choice probability", labelpad=1)
    fig.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(fig)


def plot_condition(data, condition):
    """Compare monkeys with identical code order, colour scale and row denominators."""
    width, height = 183, 116
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    title = condition if condition == "No mask" else f"c = {condition}"
    fig.text(
        0.5, 111 / height, title, weight="bold", fontsize=9, ha="center", va="center"
    )
    for k, monkey in enumerate(MONKEYS):
        sub = data.loc[(data.monkey == monkey) & (data.condition == condition)]
        matrix = sub.pivot(
            index="optimal", columns="chosen", values=["fraction", "available_trials"]
        ).loc[list(ROWS)]
        rates = matrix["fraction"][list(ALL_COLS)].to_numpy()
        absent = matrix["available_trials"][list(ALL_COLS)].to_numpy() == 0
        np.testing.assert_allclose(rates.sum(axis=1), 1)
        ax = fig.add_axes(
            [16 / width, (68 - 46 * k) / height, 162 / width, 27 / height]
        )
        im = ax.imshow(
            np.ma.array(rates, mask=absent),
            cmap=probability_map(),
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set(
            xticks=range(len(ALL_COLS)),
            xticklabels=[code.upper() for code in ALL_COLS],
            yticks=range(4),
            yticklabels=[code.upper() for code in ROWS],
            ylabel="Optimal path type",
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=2, labelsize=7)
        ax.vlines(np.arange(0.5, 17), -0.5, 3.5, color="white", lw=0.65)
        ax.hlines(np.arange(0.5, 3), -0.5, 17.5, color="white", lw=0.65)
        ax.axvline(3.5, color="#9caebe", lw=0.45)
        color, marker = MONKEYS[monkey]
        ax.plot(-0.41, -1.9, marker=marker, color=color, ms=3.5, clip_on=False)
        ax.text(
            -0.12,
            -1.9,
            f"{monkey}  (n = {sub.n.sum():,})",
            weight="bold",
            ha="left",
            va="center",
            fontsize=7.5,
        )
        start = 0
        for group, codes in GROUPS.items():
            end = start + len(codes)
            if start:
                ax.axvline(start - 0.5, color="#687b8b", lw=0.75)
            ax.plot(
                [start - 0.43, end - 0.57],
                [-0.68, -0.68],
                clip_on=False,
                lw=0.65,
                color="#657887",
            )
            ax.text(
                (start + end - 1) / 2,
                -1.04,
                group,
                ha="center",
                va="center",
                color="#233c50",
            )
            start = end
        for (i, j), rate in np.ndenumerate(rates):
            if absent[i, j]:
                ax.text(j, i, "—", color="#88919a", ha="center", va="center")
                continue
            label = (
                "0" if rate == 0 else ("<0.1" if rate < 0.001 else f"{100*rate:.1f}")
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                weight="bold" if i == j else "normal",
                color="white" if rate >= 0.5 else "#122739",
            )
        ax.set(xlim=(-0.5, len(ALL_COLS) - 0.5), ylim=(len(ROWS) - 0.5, -0.5))
    ax.set_xlabel("Chosen path type", labelpad=2)
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([16 / width, 7.4 / height, 69 / width, 2.1 / height]),
        orientation="horizontal",
        ticks=np.linspace(0, 1, 6),
        format=mpl.ticker.PercentFormatter(1, decimals=0),
    )
    bar.ax.tick_params(length=1.5, width=0.5, pad=1)
    bar.outline.set_visible(False)
    fig.text(
        92 / width, 8.3 / height, "Choice probability", va="center", weight="bold"
    )
    fig.text(
        130 / width,
        8.3 / height,
        "—  Unavailable     0  Never chosen",
        va="center",
        color="#364956",
    )
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    args = parser.parse_args()
    table, details = summarise()
    args.table_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.table_dir / "choice_confusion.csv", index=False)
    details.to_csv(args.table_dir / "choice_confusion_by_contrast.csv", index=False)
    register_fonts()
    with mpl.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 7}):
        plot(table, tuple(MONKEYS), args.output_dir / "choice_confusion")
        plot(table, ("All",), args.output_dir / "choice_confusion_pooled")
        for condition in CONDITIONS:
            fig = plot_condition(details, condition)
            tag = "no_mask" if condition == "No mask" else f"c{condition}"
            fig.savefig(args.output_dir / f"choice_confusion_{tag}.png", dpi=600)
            plt.close(fig)


if __name__ == "__main__":
    main()
