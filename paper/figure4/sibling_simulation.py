"""Compare observed and closed-loop gaze or final choices on the same tasks."""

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
    styles_for,
)
from paper.figure4.phase_comparison import PANELS, VISITS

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


def curve_tables(data, belief, simulated, choice, *, fine=False):
    if not choice:
        folder = data / "simulation" if simulated else data
        prefix = "belief_" if belief else ""
        return (pd.read_csv(folder / f"{prefix}{stem}.csv") for stem in ("points", "probit"))

    def subset(stem):
        path = data / "choice" / f"{stem}.csv"
        if fine and stem == "points":
            path = data / "supp/d_choice_width1.csv"
        df = pd.read_csv(path)
        source = "simulation" if simulated else "monkey"
        return df[(df.panel == PANELS[belief]) & (df.source == source)]

    points, fits = subset("points"), subset("probit")
    if not belief:
        # Share the colors of 4a but keep visit counts distinct from binary visit status.
        keys = dict(zip(VISITS, styles_for(False)))
        points = points.assign(group=points.group.map(keys))
        fits = fits.assign(specification=fits.specification.map(keys))
    return points, fits


def render(data=DATA, output=FIG, *, choice=False, fine=False):
    """Use the same layout for the exploration and final choice comparisons."""
    register_fonts()
    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(236 / 25.4, 102 / 25.4), sharey=True)
        fig.subplots_adjust(
            left=0.076, right=0.988, bottom=0.148, top=0.843, wspace=0.123, hspace=0.18
        )
        for col, (belief, simulated) in enumerate(
            ((False, False), (False, True), (True, False), (True, True))
        ):
            points, fits = curve_tables(data, belief, simulated, choice, fine=fine)
            for row, monkey in enumerate(("Xixi", "Yaya")):
                ax = axes[row, col]
                draw_curve_panel(
                    ax, monkey, points, fits, belief=belief, show_xlabel=False, fine=fine
                )
                ax.tick_params(axis="y", labelsize=6.9)
                if col == 0:
                    ax.set_ylabel("P(choose left)" if choice else "P(fixate left)")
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
                    ax.set_title("Belief" if simulated else "Monkey", fontsize=7.3)
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ax.tick_params(axis="x", labelsize=6.6)
        for start, belief in [(0, False), (2, True)]:
            middle = (axes[0, start].get_position().x0 + axes[0, start + 1].get_position().x1) / 2
            handles = legend_handles(belief)
            if choice and not belief:
                labels = ("Left visited less", "Equal visits", "Right visited less")
                for handle, label in zip(handles, labels):
                    handle.set_label(label)
            fig.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(middle, 0.988),
                ncol=3,
                fontsize=7,
                columnspacing=1.45,
            )
            fig.text(
                middle,
                0.025,
                ("Expected reward" if belief else "Reward") + " difference (left − right)",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )
        stem = "d_choice_comparison" if choice else "a_sibling_comparison"
        if fine:
            stem = "d_choice_width1"
            output = output / "supp"
        fig.text(0.012, 0.979, stem[0], weight="bold", va="top", fontsize=10.5)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / f"{stem}.pdf")
        fig.savefig(output / f"{stem}.png", dpi=320)
        plt.close(fig)


if __name__ == "__main__":
    compute()
    render()
