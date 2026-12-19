"""Figure 3 · d fixation distribution."""

import numpy as np
from matplotlib.ticker import PercentFormatter

from scripts.paper import CONDITIONS
from scripts.plot.shared.style import MONKEYS, SOURCES, Panel

from .layout import D_HEIGHT, decorate, legend


def distribution(fig, pmf, top=0):
    panel = Panel(fig, (0, top, 183, D_HEIGHT), "d")
    for i, monkey in enumerate(MONKEYS):
        for j, condition in enumerate(CONDITIONS):
            ax = panel.chart(
                17.1 + 33.4 * j + (1 if j else 0), 7 + 32 * i, 28.2 if j else 27.6, 27.5
            )
            rows = pmf[(pmf.monkey == monkey) & (pmf.condition == condition)]
            end = 20 if j else 10
            ticks = np.linspace(0, end, 5 if j else 6, dtype=int)
            labels = [str(k) for k in ticks]
            if j:
                labels[-1] += "+"
            ax.set(
                xlim=(-0.4, end + 0.4),
                xticks=ticks,
                xticklabels=labels,
                ylim=(0, 0.28 if j else 0.54),
                yticks=np.arange(6) * (0.05 if j else 0.1),
            )
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.tick_params(labelsize=5.5)
            if j > 1:
                ax.tick_params(axis="y", labelleft=False, length=0)
            if not i:
                ax.set_title(condition if not j else f"c = {condition}", fontsize=7.2)
            if not j:
                ax.set_ylabel("Probability")
            decorate(ax, monkey if not j else None, -0.48)
            for source, (_, color, marker) in reversed(SOURCES.items()):
                group = rows[rows.source == source]
                if not j and group.fixations.max() > end:
                    raise ValueError("Expand the No mask axis to include all trials")
                y = np.bincount(
                    group.fixations.clip(upper=end), weights=group.probability, minlength=end + 1
                )
                np.testing.assert_allclose(y.sum(), 1)
                model = source == "belief_search"
                ax.plot(
                    np.arange(end + 1),
                    y,
                    lw=0.86,
                    marker=marker,
                    color=color,
                    ls="--" if model else "-",
                    ms=2.6 if model else 1.9,
                    mew=0.55 if model else 0.23,
                    mec=color if model else "white",
                    mfc="white" if model else color,
                )
            if not i and not j:
                legend(ax, "d", SOURCES)
    panel.text(98.5, 73.8, "Number of fixations")
