"""Figure 3a. Run with PYTHONPATH=src:. python -m scripts.figure3.panel_a."""

import matplotlib.pyplot as plt

from scripts.figure3.prediction_bars import model_panel
from scripts.shared.samples import prediction_table
from scripts.shared.style import PLOT_STYLE, register_fonts
from uncertainty.paths import FIGURES, ROOT

OUTPUT = FIGURES / "paper/figure3"
TABLES = ROOT / "data/paper/figure3"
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
