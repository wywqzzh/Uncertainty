"""Figure 3 and the preserved supplementary Figure 2 descriptive panels."""

from matplotlib.lines import Line2D
from scripts.paper.figures2_6.plot_common import (
    GROUPS,
    CONDITIONS,
    COLORS,
    MARKERS,
    table,
    grid,
    clean,
    band,
    render,
)


def reward_panels(fig, rect, metric, depths):
    data = table(2, "reward")
    axes = grid(fig, rect, 1, len(depths) * 2, left=0.045, gap_x=0.065, bottom=0.24, top=0.14)
    for j, (monkey, depth) in enumerate((m, d) for m in GROUPS for d in depths):
        ax = axes[0, j]
        for condition in CONDITIONS:
            part = data.loc[
                (data.monkey == monkey)
                & (data.depth == depth)
                & (data.metric == metric)
                & (data.condition == condition)
            ]
            band(ax, part, COLORS[condition], marker=MARKERS[condition], min_n=20)
        ax.set_title(f"{monkey} · depth {depth}", fontsize=6, pad=3)
        ax.set_xticks([0, 1, 2], ["1–2", "3–4", "5–6"])
        ax.set_xlabel("Node reward")
        ax.set_ylim(0, 1)
        clean(ax, True)
        if j == 0:
            ax.set_ylabel("P(descend)" if metric == "descend" else "P(switch side)")


def reward_descend(fig, rect):
    reward_panels(fig, rect, "descend", (1, 2))


def reward_switch(fig, rect):
    reward_panels(fig, rect, "switch_side", (1, 2, 3))


def empirical_hazard(fig, rect):
    data = table(3, "hazard")
    axes = grid(fig, rect, 1, 2, left=0.06, gap_x=0.14, bottom=0.36, top=0.10)
    for j, monkey in enumerate(GROUPS):
        ax = axes[0, j]
        for c in CONDITIONS:
            band(
                ax,
                data.loc[(data.monkey == monkey) & (data.condition == c) & data.x.le(20)],
                COLORS[c],
                marker=None,
                min_n=20,
            )
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 20)
        ax.set_title(monkey, loc="left", pad=2)
        clean(ax, True)
        if j == 0:
            ax.set_ylabel("P(stop | survived)")
        box = ax.get_position()
        risk = fig.add_axes([box.x0, rect[1] + rect[3] * 0.10, box.width, rect[3] * 0.11])
        clean(risk)
        for c in CONDITIONS:
            part = data.loc[(data.monkey == monkey) & (data.condition == c) & data.x.le(20)]
            risk.plot(part.x, part.n, color=COLORS[c], lw=0.6)
        risk.set_xlim(0, 20)
        risk.set_yscale("log")
        risk.set_yticks([100, 1000])
        risk.set_xlabel("Completed node visits, t")
        risk.set_ylabel("At risk", fontsize=5.5)
        risk.tick_params(labelsize=5)
        ax.tick_params(labelbottom=False)


def completion_stop(fig, rect):
    data = table(3, "completion")
    axes = grid(fig, rect, 1, 2, left=0.08, gap_x=0.17, bottom=0.23, top=0.12)
    for ax, monkey in zip(axes[0], GROUPS):
        for c in CONDITIONS:
            band(
                ax,
                data.loc[(data.monkey == monkey) & (data.condition == c)],
                COLORS[c],
                marker=MARKERS[c],
                min_n=20,
            )
        ax.set_title(monkey, loc="left")
        ax.set_xticks([0, 1, 2], ["3–7", "8–10", "11–18"])
        ax.set_xlabel("Best fully visited path reward")
        ax.set_ylim(0, 1)
        clean(ax, True)
    axes[0, 0].set_ylabel("Standardized P(stop)")


def difficulty_panels(fig, rect, metric):
    data = table(3, "difficulty")
    axes = grid(fig, rect, 1, 2, left=0.09, gap_x=0.19, bottom=0.23, top=0.12)
    for ax, monkey in zip(axes[0], GROUPS):
        for c in CONDITIONS:
            band(
                ax,
                data.loc[(data.monkey == monkey) & (data.condition == c) & (data.metric == metric)],
                COLORS[c],
                marker=MARKERS[c],
            )
        if metric == "optimal":
            for c in CONDITIONS:
                part = data.loc[
                    (data.monkey == monkey)
                    & (data.condition == c)
                    & (data.metric == "optimal_chance")
                ]
                ax.plot(part.x, part["mean"], color=COLORS[c], ls=":", lw=0.65)
            ax.set_ylim(0, 1)
            clean(ax, True)
        ax.set_title(monkey, loc="left")
        ax.set_xticks(range(4), ["0", "1", "2", "3+"])
        ax.set_xlabel("Best − second-best path reward")
    axes[0, 0].set_ylabel("Node visits" if metric == "length" else "Optimal choice probability")


def difficulty_effort(fig, rect):
    difficulty_panels(fig, rect, "length")


def difficulty_quality(fig, rect):
    difficulty_panels(fig, rect, "optimal")


def attention_choice(fig, rect):
    data = table(3, "attention")
    axes = grid(fig, rect, 1, 2, left=0.07, gap_x=0.14, bottom=0.24, top=0.10)
    for ax, monkey in zip(axes[0], GROUPS):
        for c in CONDITIONS:
            for sequence, style in [("all", "-"), ("drop_last_2", "--")]:
                part = data.loc[
                    (data.monkey == monkey) & (data.condition == c) & (data.sequence == sequence)
                ]
                band(ax, part, COLORS[c], style, min_n=20)
        ax.axhline(0.5, color="#AAAAAA", lw=0.5, ls=":")
        ax.set_ylim(0, 1)
        clean(ax, True)
        ax.set_xticks([-8, -4, 0, 4, 8], ["≤−8", "−4", "0", "4", "≥8"])
        ax.set_xlabel("Left − right node visits")
        ax.set_title(monkey, loc="left")
    axes[0, 0].set_ylabel("Standardized P(choose left)")
    axes[0, 1].legend(
        handles=[
            Line2D([], [], color="#333333", ls=s, label=l)
            for s, l in [("-", "Full sequence"), ("--", "Remove last 2 visits")]
        ],
        frameon=False,
        fontsize=5.5,
        loc="lower right",
    )


def run():
    render(
        3,
        "figure3_stopping_and_choice",
        [
            ("a", "When exploration ends", empirical_hazard),
            ("b", "Visited path reward and stopping", completion_stop),
            ("c", "Task difficulty and search effort", difficulty_effort),
            ("d", "Task difficulty and choice quality", difficulty_quality),
            ("e", "Attention and final choice", attention_choice),
        ],
        [
            (0.06, 0.74, 0.89, 0.20),
            (0.06, 0.49, 0.89, 0.18),
            (0.06, 0.29, 0.42, 0.14),
            (0.55, 0.29, 0.40, 0.14),
            (0.06, 0.075, 0.89, 0.15),
        ],
        height=210,
    )


if __name__ == "__main__":
    run()
