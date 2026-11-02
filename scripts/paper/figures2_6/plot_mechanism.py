"""Figure 6: model interpretation, with the conditioning limitations explicit."""

import numpy as np
from matplotlib.lines import Line2D
from scripts.paper.figures2_6.plot_common import (
    GROUPS,
    CONDITIONS,
    COLORS,
    LABELS,
    MODEL_COLORS,
    MODEL_NAMES,
    table,
    grid,
    clean,
    band,
    error,
    render,
)


def observation_functions(fig, rect):
    data = table(6, "observation")
    axes = grid(fig, rect, 1, 4, left=0.05, gap_x=0.08, bottom=0.23, top=0.12)
    for j, monkey in enumerate(GROUPS):
        ax = axes[0, j]
        for condition in CONDITIONS:
            for model in ("no_forgetting", "forgetting"):
                part = data.loc[
                    (data.monkey == monkey) & (data.condition == condition) & (data.model == model)
                ]
                ax.plot(
                    part.distance,
                    part.q,
                    color=COLORS[condition],
                    ls="--" if model == "forgetting" else "-",
                    lw=0.7,
                )
        ax.set_title(f"{monkey} · q(d)", fontsize=6)
        ax.set_xlabel("Task distance")
        ax.set_ylim(0, 1.05)
        if j == 0:
            ax.set_ylabel("Correct-value probability")
        ax = axes[0, j + 2]
        for k, model in enumerate(("no_forgetting", "forgetting")):
            part = (
                data.loc[(data.monkey == monkey) & (data.model == model)]
                .groupby("condition")
                .gamma.first()
                .reindex(CONDITIONS)
            )
            ax.plot(
                np.arange(5) + (k - 0.5) * 0.09,
                part,
                color=MODEL_COLORS[model],
                marker="o" if k == 0 else "s",
                ms=2.3,
                lw=0.7,
                ls="-" if k == 0 else "--",
            )
        ax.set_title(f"{monkey} · γ", fontsize=6)
        ax.set_xticks(range(5), LABELS, rotation=45, ha="right")
        if j == 0:
            ax.set_ylabel("Peripheral decay")


def drift_speeds(fig, rect):
    data = table(6, "speed")
    axes = grid(fig, rect, 2, 4, left=0.05, gap_x=0.08, bottom=0.15, top=0.10, gap_y=0.32)
    for r, model in enumerate(("no_forgetting", "forgetting")):
        for j, (monkey, signal) in enumerate(
            (m, s) for m in GROUPS for s in ("chosen_drift", "other_drift")
        ):
            ax = axes[r, j]
            for c, condition in enumerate(CONDITIONS):
                for s, source in enumerate(("Inferred", "Simulated")):
                    row = data.loc[
                        (data.monkey == monkey)
                        & (data.model == model)
                        & (data.condition == condition)
                        & (data.signal == signal)
                        & (data.source == source)
                    ].iloc[0]
                    error(ax, c + (s - 0.5) * 0.22, row, COLORS[condition], "o" if s == 0 else "x")
            ax.axhline(0, color="#AAAAAA", ls=":", lw=0.5)
            ax.set_title(
                f"{monkey} · {'chosen' if signal=='chosen_drift' else 'other paths'}", fontsize=5.8
            )
            ax.set_xticks(range(5), LABELS, rotation=45, ha="right", fontsize=5)
            if j == 0:
                ax.set_ylabel(("DDM" if r == 0 else "Forgetting") + "\nMean drift", fontsize=5.7)


def evidence_examples(fig, rect):
    data = table(6, "trajectories")
    axes = grid(fig, rect, 1, 4, left=0.05, gap_x=0.075, bottom=0.32, top=0.14)
    for j, (monkey, source) in enumerate((m, s) for m in GROUPS for s in ("Inferred", "Simulated")):
        ax = axes[0, j]
        for model in ("no_forgetting", "forgetting"):
            part = data.loc[
                (data.monkey == monkey) & (data.model == model) & (data.source == source)
            ].sort_values("time")
            for signal in ("chosen", "other"):
                ax.plot(
                    part.time,
                    part[signal],
                    color=MODEL_COLORS[model],
                    ls="-" if signal == "chosen" else "--",
                    lw=0.8,
                    marker="." if signal == "chosen" else None,
                    ms=2,
                )
        ax.axhline(1, color="#777777", ls=":", lw=0.6)
        ax.set_title(f"{monkey} · {source.lower()}", fontsize=5.7)
        ax.set_xlabel("Decision intervals")
        ax.set_ylim(-1.5, 1.2)
        if j == 0:
            ax.set_ylabel("Evidence / boundary")
    fig.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.010,
        "Blue: DDM; orange: forgetting. Solid: chosen; dashed: other paths.\nInferred endpoints are conditioned on STOP and choice.",
        ha="center",
        fontsize=5.3,
        va="top",
    )


def forgetting_interpretation(fig, rect):
    params = table(6, "parameters")
    revisit = table(6, "revisit_comparison")
    axes = grid(fig, rect, 1, 3, left=0.07, gap_x=0.11, bottom=0.27, top=0.13)
    ax = axes[0, 0]
    for monkey, color in [("Xixi", "#0072B2"), ("Yaya", "#D55E00")]:
        r = params.loc[
            (params.monkey == monkey) & (params.model == "forgetting"), "memory_retention"
        ].iloc[0]
        k = np.arange(21)
        ax.plot(k, r**k, color=color, label=f"{monkey}: r = {r:.3f}")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Updates without new evidence")
    ax.set_ylabel("Retained prior deviation")
    ax.set_title(r"$b^{-}=r b+(1-r)b_{prior}$", fontsize=6)
    ax.legend(fontsize=5, frameon=False)
    for ax, monkey in zip(axes[0, 1:], GROUPS):
        for model in ("real", "no_forgetting", "forgetting"):
            part = revisit.loc[(revisit.monkey == monkey) & (revisit.model == model)]
            band(
                ax,
                part,
                MODEL_COLORS[model],
                style="--" if model == "forgetting" else "-",
                marker="o",
                min_n=20,
            )
        ax.set_xticks([0, 1, 2], ["2–3", "4–6", "≥7"])
        ax.set_xlabel("Visits since previous look")
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_title(f"{monkey} · revisits", fontsize=6)
    axes[0, 1].set_ylabel("P(next target is unvisited)")
    axes[0, 2].legend(
        handles=[
            Line2D(
                [],
                [],
                color=MODEL_COLORS[m],
                ls="--" if m == "forgetting" else "-",
                label=MODEL_NAMES[m],
            )
            for m in ("real", "no_forgetting", "forgetting")
        ],
        fontsize=4.5,
        frameon=False,
        loc="lower right",
    )
    fig.text(
        rect[0] + rect[2] / 2,
        rect[1] - 0.008,
        "Revisit association is observable behavior, not a direct estimate of memory loss.",
        ha="center",
        fontsize=5.2,
    )


def forgetting_tradeoffs(fig, rect):
    data = table(6, "differences")
    axes = grid(fig, rect, 1, 4, left=0.05, gap_x=0.08, bottom=0.24, top=0.12)
    for ax, metric, title in zip(
        axes[0],
        ("score", "terminal_recall", "choice_top1", "wasserstein"),
        ("Predictive NLL", "Terminal STOP recall", "Choice top-1", "Count Wasserstein"),
    ):
        for j, monkey in enumerate(GROUPS):
            for k, c in enumerate(CONDITIONS):
                row = data.loc[
                    (data.monkey == monkey) & (data.condition == c) & (data.metric == metric)
                ].iloc[0]
                error(ax, k + (j - 0.5) * 0.21, row, COLORS[c], "o" if j == 0 else "^")
        ax.axhline(0, color="#888888", ls=":", lw=0.6)
        ax.set_title(title, fontsize=6)
        ax.set_xticks(range(5), LABELS, rotation=45, ha="right")
        if metric in ("terminal_recall", "choice_top1"):
            clean(ax, True)
    axes[0, 0].set_ylabel("Forgetting − DDM")


def run():
    render(
        6,
        "figure6_evidence_and_memory",
        [
            ("a", "Perceptual parameters", observation_functions),
            ("b", "Trial-averaged drift · circles: inferred; crosses: simulated", drift_speeds),
            ("c", "Example evidence trajectories · c = 0.0625", evidence_examples),
            ("d", "Memory retention and observable revisits", forgetting_interpretation),
            ("e", "Forgetting trade-offs · circles: Xixi; triangles: Yaya", forgetting_tradeoffs),
        ],
        [
            (0.06, 0.80, 0.89, 0.135),
            (0.06, 0.55, 0.89, 0.19),
            (0.06, 0.365, 0.89, 0.125),
            (0.06, 0.19, 0.89, 0.12),
            (0.06, 0.055, 0.89, 0.09),
        ],
        height=235,
        legend="condition",
    )


if __name__ == "__main__":
    run()
