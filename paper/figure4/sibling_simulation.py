"""Compare observed and closed-loop gaze at the same validation forks."""

import matplotlib.pyplot as plt
import pandas as pd

from paper.figure1.panel_a import register_fonts
from paper.figure2.panels import PLOT_STYLE
from paper.figure4.sibling_choice import (
    DATA,
    FIG,
    checks_and_controls,
    collect,
    curves,
    entropy_groups,
    draw_curve_panel,
    legend_handles,
)

SIM_DATA = DATA / "simulation"


def compute():
    events, sources = collect(simulated=True)
    if len(sources) != 8 or (sources.condition == "No mask").any():
        raise ValueError("Expected four Mask conditions per monkey")
    observed = pd.read_csv(DATA / "sources.csv").set_index("dataset")
    fields = ["monkey", "condition", "split", "trials", "fingerprint", "state_sha256"]
    expected = observed.loc[observed.condition != "No mask", fields]
    pd.testing.assert_frame_equal(
        expected.sort_index(), sources.set_index("dataset")[fields].sort_index()
    )
    print(f"Analyzing {len(events):,} downward transitions", flush=True)
    SIM_DATA.mkdir(exist_ok=True, parents=True)
    sources.to_csv(SIM_DATA / "sources.csv", index=False)
    for prefix, frame in [("", events), ("belief_", entropy_groups(events, 0.02))]:
        points, fits = curves(frame)
        if (
            len(points) != 30
            or points.n.sum() != len(events)
            or points.hits.sum() != events.picked_left.sum()
        ):
            raise ValueError("Incomplete bins")
        points.to_csv(SIM_DATA / f"{prefix}points.csv", index=False)
        fits.to_csv(SIM_DATA / f"{prefix}probit.csv", index=False)
    checks, _ = checks_and_controls(events, controls=False)
    checks.to_csv(SIM_DATA / "checks.csv", index=False)
    print(checks.round(4).to_string(index=False))


def render(data=DATA, output=FIG):
    """Each pair of columns uses the same axes and group definitions."""
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(236 / 25.4, 102 / 25.4), sharey=True)
        fig.subplots_adjust(
            left=0.076, right=0.988, bottom=0.127, top=0.843, wspace=0.123, hspace=0.18
        )
        for col, (belief, simulated) in enumerate(
            ((False, False), (False, True), (True, False), (True, True))
        ):
            folder = data / "simulation" if simulated else data
            prefix = "belief_" if belief else ""
            points = pd.read_csv(folder / f"{prefix}points.csv")
            fits = pd.read_csv(folder / f"{prefix}probit.csv")
            for row, monkey in enumerate(("Xixi", "Yaya")):
                ax = axes[row, col]
                draw_curve_panel(ax, monkey, points, fits, belief=belief, show_xlabel=False)
                if col == 0:
                    ax.set_ylabel("P(fixate left)")
                    ax.text(
                        -0.293,
                        0.5,
                        monkey,
                        rotation=90,
                        ha="center",
                        va="center",
                        weight="bold",
                        transform=ax.transAxes,
                        fontsize=7.5,
                    )
                if row == 0:
                    ax.set_title("Simulation" if simulated else "Monkey", fontsize=7.3)
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ax.tick_params(axis="x", labelsize=5.2 if belief else 6)
        for start, belief in [(0, False), (2, True)]:
            middle = (axes[0, start].get_position().x0 + axes[0, start + 1].get_position().x1) / 2
            fig.legend(
                handles=legend_handles(belief),
                loc="upper center",
                bbox_to_anchor=(middle, 0.988),
                ncol=3,
                fontsize=6,
                columnspacing=1.45,
            )
            fig.text(
                middle,
                0.025,
                ("Expected reward" if belief else "Reward") + " difference (left − right)",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
        fig.text(0.012, 0.979, "a", weight="bold", va="top", fontsize=9)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / "a_sibling_comparison.png", dpi=320)
        plt.close(fig)


if __name__ == "__main__":
    compute()
    render()
