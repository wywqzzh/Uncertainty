"""Figure 3 · panels."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from scripts.paper import prediction_table
from scripts.plot.figure3 import OUTPUT, TABLES
from scripts.plot.figure3 import a_choice_accuracy as panel_a
from scripts.plot.figure3 import b_stop_auc as panel_b
from scripts.plot.figure3 import c_hybrid_comparison as panel_c
from scripts.plot.shared.style import PLOT_STYLE, register_fonts

from .d_fixation_distribution import distribution
from .e_objective_choice import objective_choice
from .fg_branch_exploration import branch_panel
from .layout import (
    C_TOP,
    D_HEIGHT,
    E_HEIGHT,
    FG_HEIGHT,
    HALF_WIDTH,
    NAMES,
    PREDICTION_HEIGHT,
    canvas,
    save,
)
from .supp.branch_coverage import supplements


def predictions(fig):
    for module, origin in ((panel_a, (0, 0)), (panel_b, (94, 0)), (panel_c, (0, C_TOP))):
        previous = prediction_table(TABLES / f"{module.NAME}.csv")
        module.render(previous, fig=fig, origin=origin)


def combined(table, pmf, branches, full):
    offset = PREDICTION_HEIGHT if full else 0
    fig = canvas(183, offset + D_HEIGHT + E_HEIGHT + FG_HEIGHT)
    if full:
        predictions(fig)
    distribution(fig, pmf, offset)
    objective_choice(fig, table, top=offset + D_HEIGHT)
    for j, letter in enumerate("fg"):
        branch_panel(fig, branches, letter, left=HALF_WIDTH * j, top=offset + D_HEIGHT + E_HEIGHT)
    return fig


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for module in (panel_a, panel_b, panel_c):
        module.main()
    pmf, choice, *parts = [
        pd.read_csv(TABLES / f"{name}.csv", dtype={"condition": str, "group": str})
        for name in NAMES.values()
    ]
    # 用整数频数还原完整精度，避免 CSV 中截断的小数影响曲线的像素位置。
    pmf["probability"] = pmf["count"] / (pmf.trials * pmf.draws)
    branches = pd.concat(parts, ignore_index=True)

    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig = canvas(183, D_HEIGHT)
        distribution(fig, pmf)
        save(fig, NAMES["d"])

        fig = canvas(183, E_HEIGHT)
        objective_choice(fig, choice)
        save(fig, NAMES["e"])

        for letter, sub in zip("fg", parts, strict=True):

            fig = canvas(HALF_WIDTH, FG_HEIGHT)
            branch_panel(fig, sub, letter)
            save(fig, NAMES[letter])

        supplements()

        behavior = combined(choice, pmf, branches, False)
        with PdfPages(OUTPUT / "figure3_print.pdf") as pdf:
            first = canvas(183, PREDICTION_HEIGHT)
            predictions(first)
            first.savefig(OUTPUT / "abc_prediction.png", dpi=400)
            pdf.savefig(first)
            plt.close(first)
            pdf.savefig(behavior)
        save(behavior, "dg_behavior")
        save(combined(choice, pmf, branches, True), "figure3")
    print(f"Figure 3 and supplements saved to {OUTPUT}")


if __name__ == "__main__":
    main()
