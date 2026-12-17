"""Figure 3b. Run with PYTHONPATH=src:. python -m paper.figure3.panel_b."""

import matplotlib.pyplot as plt

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import PLOT_STYLE
from paper.figure3.panel_a import OUTPUT, TABLES
from paper.figure3.prediction_bars import model_panel
from paper.samples import prediction_table

NAME = "b_stop_auc"


def render(table, *, fig=None, origin=(0, 0)):
    return model_panel(table, "b", fig=fig, origin=origin)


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
