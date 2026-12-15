#!/usr/bin/env python
"""Render all paper Figure 2–6 panels from the inspectable source tables."""
import argparse

from paper.figure2 import plot as exploration
from paper.figure3 import plot as prediction
from paper.figure4 import plot as generation
from paper.figure5 import plot as evidence
from paper.figure6 import plot as comparison

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, default=[2, 3, 4, 5, 6], choices=[2, 3, 4, 5, 6])
    args = parser.parse_args()
    # Each pair shares source/visual definitions, but no analysis is rerun here.
    if 2 in args.figures:
        exploration.run()
    if 3 in args.figures:
        prediction.run()
    if 4 in args.figures:
        generation.run()
    if 5 in args.figures:
        evidence.run()
    if 6 in args.figures:
        comparison.run()
