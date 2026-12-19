"""Render the model diagram, validation trial and performance plots of Figure 2."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from scripts.paper import PAPER_DATA, PAPER_FIGURES, prediction_table
from scripts.plot.shared.style import PLOT_STYLE, Panel, register_fonts
from uncertainty.task import make_geometry

from .a_model_architecture import architecture
from .b_observation_function import observation
from .c_belief_update import belief_sequence
from .d_prediction_performance import performance

TABLES = PAPER_DATA / "figure2"


def load_tables(folder):
    nodes = pd.read_csv(folder / "c_node_beliefs.csv").sort_values(["step", "node"])
    decisions = pd.read_csv(folder / "c_trial_decisions.csv").sort_values("step")
    example = dict(
        geometry=make_geometry(1, layout="bhv"),
        gaze=decisions.gaze.to_numpy(),
        chosen=tuple(map(int, decisions.chosen_path.iloc[0].split("-"))),
        belief=nodes[[f"p_reward_{i}" for i in range(1, 7)]].to_numpy().reshape(-1, 14, 6),
        certainty=nodes.certainty.to_numpy().reshape(-1, 14),
    )
    curves = pd.read_csv(folder / "b_observation.csv", dtype={"condition": str})
    return example, curves, prediction_table(folder / "d_test.csv")


OUTPUT = PAPER_FIGURES / "figure2"

PANELS = {
    "a_model": (0, 0, 94, 40),
    "b_observation": (94, 0, 89, 40),
    "c_belief_updates": (0, 41, 183, 51),
    "d_test": (0, 93, 183, 88),
}


def render(data, name=None):
    example, curves, performance_data = data
    calls = [
        (architecture, example),
        (observation, curves),
        (belief_sequence, example),
        (performance, performance_data),
    ]
    width, height = (183, 181) if name is None else PANELS[name][2:]
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    for (key, bounds), (draw, values) in zip(PANELS.items(), calls, strict=True):
        if name is None or name == key:
            panel = Panel(fig, bounds if name is None else (0, 0, width, height), key[0])
            draw(panel, values)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--table-dir", type=Path, default=TABLES)
    args = parser.parse_args()

    register_fonts()

    data = load_tables(args.table_dir)

    args.output_dir.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context(PLOT_STYLE):
        for panel in [*PANELS, None]:
            fig = render(data, panel)
            for fmt in ("pdf", "svg", "png"):
                fig.savefig(args.output_dir / f"{panel or 'figure2'}.{fmt}", dpi=600)
            plt.close(fig)
    print(args.output_dir / "figure2.pdf")


if __name__ == "__main__":
    main()
