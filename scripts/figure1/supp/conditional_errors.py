"""Supplement to Figure 1. Conditional errors at successive choices along the optimal path."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from scripts.shared.samples import CONDITIONS
from scripts.shared.style import MONKEYS, STYLE, register_fonts
from uncertainty.data.datasets import SUBJECTS, group_datasets

from ..panel_a import OUTPUT
from ..panels_cd import TABLES
from .path_patterns import trial_patterns

STEM = "conditional_error_by_choice_level"
PATTERNS = ("CCC", "CIC", "ICC", "IIC")
LEVELS = (1, 2, 3)
SCALE = mpl.colors.Normalize(0, 0.6)


def conditional_counts(pattern, choices):
    """Each optimal fork has distinct sibling rewards, so C/I identifies its child.

    Once a choice diverges, later letters (including ties) are irrelevant.
    """
    remaining = list(choices)
    for depth, target in enumerate(pattern):
        eligible = len(remaining)
        remaining = [s for s in remaining if s[depth] == target]
        errors = eligible - len(remaining)
        yield dict(
            level=depth + 1,
            eligible=eligible,
            errors=errors,
            error_rate=errors / eligible if eligible else np.nan,
        )


def summarise():
    rows = []
    for monkey in MONKEYS:
        datasets = group_datasets(SUBJECTS[monkey.lower()])
        for condition, dataset in zip(CONDITIONS, datasets, strict=True):
            _, optimal, chosen = trial_patterns(dataset)
            optimal, chosen = np.char.upper(optimal), np.char.upper(chosen)
            if not np.isin(optimal, PATTERNS).all():
                raise ValueError(f"Unexpected optimal path type in {dataset}")
            for pattern in PATTERNS:
                choices = chosen[optimal == pattern]
                for counts in conditional_counts(pattern, choices):
                    rows.append(
                        dict(
                            monkey=monkey,
                            condition=condition,
                            optimal=pattern,
                            trials=len(choices),
                            **counts,
                        )
                    )
    table = pd.DataFrame(rows)
    if table.error_rate.max() > SCALE.vmax:
        raise ValueError("Increase the shared colour scale to cover all error rates.")
    return table


def draw_matrix(ax, group, show_rows=True):
    rates = group.pivot(index="optimal", columns="level", values="error_rate")
    values = rates.loc[list(PATTERNS), list(LEVELS)].to_numpy()
    im = ax.pcolormesh(
        np.arange(4) - 0.5,
        np.arange(5) - 0.5,
        values,
        cmap="Blues",
        norm=SCALE,
        edgecolors="white",
        linewidth=0.6,
    )
    ax.invert_yaxis()
    ax.set_xticks(range(3), ["L1", "L2", "L3"])
    ax.set_yticks(range(4), PATTERNS)
    ax.tick_params(length=0, pad=1.8, labelleft=show_rows)
    ax.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(values):
        if np.isnan(value):
            label = "—"
        elif 0 < value < 0.001:
            label = "<0.1"
        else:
            label = f"{100 * value:.1f}"
        ax.text(
            j,
            i,
            label,
            ha="center",
            va="center",
            color="white" if SCALE(value) >= 0.67 else "#07182b",
        )
    return im


def draw(table, output):
    width, height = 183, 65
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))

    def axes(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    for i, monkey in enumerate(MONKEYS):
        for j, condition in enumerate(CONDITIONS):
            group = table.loc[(table.monkey == monkey) & (table.condition == condition)]
            ax = axes(15 + 31 * j, 35 - 30 * i, 28.5, 23)
            im = draw_matrix(ax, group, show_rows=(j == 0))
            if i == 0:
                title = "No mask" if condition == "No mask" else f"c = {condition}"
                ax.set_title(title, fontsize=7, weight="bold", pad=4)
            if j == 0:
                ax.set_ylabel(
                    monkey, color=MONKEYS[monkey][0], weight="bold", fontsize=7.5, labelpad=4
                )
    bar = fig.colorbar(
        im,
        cax=axes(170, 10, 2, 43),
        ticks=np.linspace(0, SCALE.vmax, 7),
        format=PercentFormatter(1, decimals=0),
    )
    bar.ax.tick_params(length=1.4, width=0.5, pad=1, labelsize=6.2)
    bar.outline.set_visible(False)
    bar.set_label("Conditional error rate (%)", labelpad=2, fontsize=6.5)
    fig.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "supp")
    parser.add_argument("--table-dir", type=Path, default=TABLES / "supp")
    args = parser.parse_args()
    table = summarise()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    args.table_dir.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.table_dir / f"{STEM}.csv", index=False)
    register_fonts()
    with mpl.rc_context({**STYLE, "font.size": 6.5, "axes.labelsize": 7}):
        draw(table, args.output_dir / STEM)


if __name__ == "__main__":
    main()
