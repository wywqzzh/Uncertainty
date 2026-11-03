#!/usr/bin/env python
"""Render all paper Figure 2–6 panels from the inspectable source tables."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.paper.figures2_6 import plot_models, plot_mechanism, captions
from scripts.paper.figure2 import plot as exploration
from scripts.paper.figure3 import plot as prediction
from scripts.paper.figure4 import plot as generation

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures", nargs="+", type=int, default=[2, 3, 4, 5, 6], choices=[2, 3, 4, 5, 6]
    )
    args = parser.parse_args()
    # Each pair shares source/visual definitions, but no analysis is rerun here.
    if 2 in args.figures:
        exploration.run()
    if 3 in args.figures:
        prediction.run()
    if 4 in args.figures:
        generation.run()
    if 5 in args.figures:
        plot_models.generative()
    if 6 in args.figures:
        plot_mechanism.run()
    captions.run(args.figures)
