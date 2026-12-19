"""Figure 3 · a choice accuracy."""

import matplotlib.pyplot as plt

from scripts.paper import prediction_table
from scripts.plot.shared.prediction_bars import model_panel
from scripts.plot.shared.style import PLOT_STYLE, register_fonts

from . import OUTPUT, TABLES

NAME = "a_choice_accuracy"


def render(table, *, fig=None, origin=(0, 0)):
    return model_panel(table, "a", fig=fig, origin=origin)


def main():
    table = prediction_table(TABLES / f"{NAME}.csv")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = render(table)
        for fmt in ("pdf", "png", "svg"):
            fig.savefig(OUTPUT / f"{NAME}.{fmt}", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
