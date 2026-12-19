"""Render the model diagram, validation trial and performance plots of Figure 2."""

from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.shared.style import CHANCE, DASH, GREY, MONKEYS

CONTRASTS = ("#303F51", "#4476C2", "#068976", "#DF8219", "#883D83")


def observation(p, curves):
    handles = []
    for j, monkey in enumerate(MONKEYS):
        ax = p.chart(13 + 39 * j, 6.5, 34.2, 25.4)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xticks=[0, 0.5, 1],
            xticklabels=["0", "0.5", "1"],
            yticks=[0, 0.5, 1],
        )
        ax.set_title(monkey)
        ax.axhline(1 / 6, lw=0.55, ls=DASH, color=CHANCE, zorder=0)
        ax.text(0.035, 0.066, "Chance", va="center", fontsize=5.15, color=GREY)
        if j == 0:
            ax.set_ylabel("P(correct observation)", fontsize=6.15)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.tick_params(labelleft=False)
        for i, (condition, color) in enumerate(zip(CONDITIONS, CONTRASTS, strict=True)):
            group = curves.loc[(curves.monkey == monkey) & (curves.condition == condition)]
            style = "-" if i < 3 else (0, (3, 3)) if i == 3 else (0, (1.2, 2.6))
            ax.plot(
                group.relative_distance,
                group.p_correct,
                color=color,
                lw=0.92,
                ls=style,
            )
            # Interleave symbols on the three overlapping low-contrast curves.
            shape = ("", "", "o", "^", "s")[i]
            if shape:
                knots = group.iloc[[22 + 16 * (i - 2), 82 + 16 * (i - 2)]]
                ax.plot(
                    knots.relative_distance,
                    knots.p_correct,
                    marker=shape,
                    ls="none",
                    ms=2.9,
                    mew=0.28,
                    mec="white",
                    mfc=color,
                    zorder=6,
                )
            if j == 0:
                handles.append(
                    Line2D(
                        [],
                        [],
                        ls=style,
                        marker=shape,
                        ms=2.35,
                        mew=0,
                        lw=1,
                        color=color,
                        label=condition,
                    )
                )
        if j == 0:
            ax.legend(
                handles=handles,
                loc="upper right",
                ncol=1,
                handlelength=1.9,
                handletextpad=0.4,
                labelspacing=0.12,
                borderpad=0.1,
                fontsize=5.4,
            )
    p.text(49.5, 37.9, "Relative distance")
