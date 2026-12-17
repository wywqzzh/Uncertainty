"""Figure 4b. Exploration coefficients from contrast-specific fits of Figure 4e."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper.figure1.panel_a import register_fonts
from paper.figure1.panels_cd import MONKEYS
from paper.figure2.panels import INK, PLOT_STYLE
from paper.figure4.clustered import interval
from paper.figure4.sibling_choice import DATA, FIG
from paper.figure4.sibling_weights import GROUPS
from paper.figure4.stage_behavior import collect, fit_stages, observed_scale

OUTPUT = DATA / "regression"
TERMS = {
    "gap": "Reward",
    "less_visited": "Less visited",
    "downstream": "Downstream reward",
}


def grouped_coefficients(observed):
    records = []
    for monkey, data in observed.groupby("monkey"):
        if set(data.fit) != set(GROUPS) or not data.source.eq("Monkey").all():
            raise ValueError("Expected only observed c=1 and low-contrast data")
        mean, sd = observed_scale(data)
        for group, frame in data.groupby("fit"):
            params, influence = fit_stages(frame, mean, sd)
            for term in TERMS:
                records.append(
                    dict(
                        monkey=monkey,
                        fit=group,
                        term=term,
                        events=frame.phase.eq("Exploration").sum(),
                        unit_sd=sd[term],
                        **interval(params[term], influence[term]),
                    )
                )
    return pd.DataFrame(records)


def compute():
    observed = collect(observed_only=True)
    counts = observed.groupby(["monkey", "dataset", "phase"]).picked_left.agg(
        n="size", hits="sum"
    )
    reference = pd.read_csv(DATA / "softmax/counts.csv").query("source == 'Monkey'")
    pd.testing.assert_frame_equal(
        counts.reset_index(), reference.drop(columns="source").reset_index(drop=True)
    )
    result = grouped_coefficients(observed)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT / "coefficients.csv", index=False)


def draw(results, output=FIG):
    data = results.set_index(
        ["monkey", "term", "fit"], verify_integrity=True
    ).sort_index()
    scales = {
        "gap": ((0, 1.88), [0, 0.5, 1, 1.5]),
        "less_visited": ((0, 2.5), [0, 1, 2]),
        "downstream": ((-0.05, 0.425), [0, 0.1, 0.2, 0.3]),
    }
    register_fonts()
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(139 / 25.4, 77 / 25.4), sharex="col")
        fig.subplots_adjust(
            left=0.20, right=0.982, bottom=0.174, top=0.815, wspace=0.17, hspace=0.28
        )
        fig.text(0.014, 0.965, "b", weight="bold", fontsize=9, va="center")
        y = np.arange(len(GROUPS))[::-1]
        for i, (monkey, (color, _)) in enumerate(MONKEYS.items()):
            for j, (term, title) in enumerate(TERMS.items()):
                ax = axes[i, j]
                rows = data.loc[(monkey, term)].loc[list(GROUPS)]
                limits, ticks = scales[term]
                ax.set(xlim=limits, xticks=ticks, ylim=(-0.5, 1.5), yticks=y)
                ax.set_yticklabels(list(GROUPS.values()) if not j else [], fontsize=6.7)
                ax.tick_params(axis="y", length=0, pad=4)
                ax.tick_params(axis="x", labelsize=6.1, bottom=bool(i))
                ax.spines[["left", "bottom"]].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#DFE7EB", linewidth=0.45)
                ax.axvline(0, color=INK, lw=0.65, clip_on=False)
                ax.barh(y, rows.estimate, height=0.48, color=color)
                ax.errorbar(
                    rows.estimate,
                    y,
                    xerr=[rows.estimate - rows.low, rows.high - rows.estimate],
                    fmt="none",
                    color=INK,
                    elinewidth=0.85,
                    capsize=2.1,
                    capthick=0.85,
                )
                for pos, row in zip(y, rows.itertuples(), strict=True):
                    label = (
                        f"{row.estimate:.3f}"
                        if term == "downstream"
                        else f"{row.estimate:.2f}"
                    )
                    ax.text(
                        row.high + 0.033 * np.ptp(limits),
                        pos,
                        label,
                        va="center",
                        fontsize=6.4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
                    )
                if not i:
                    ax.set_title(title, fontsize=7.6, pad=8)
                if not j:
                    fig.text(
                        0.024,
                        np.mean(ax.get_position().intervaly),
                        monkey,
                        rotation=90,
                        va="center",
                        ha="center",
                        weight="bold",
                        fontsize=7.6,
                    )
        fig.text(
            0.59,
            0.039,
            "Coefficient per observed SD",
            va="center",
            ha="center",
            fontsize=7,
        )
        for ext in ("png", "pdf"):
            fig.savefig(output / f"b_behavior_softmax.{ext}", dpi=420)
        plt.close(fig)


def render():
    draw(pd.read_csv(OUTPUT / "coefficients.csv"))


if __name__ == "__main__":
    compute()
    render()
