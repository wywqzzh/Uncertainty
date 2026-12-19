"""Simulate formal fits on the same validation tasks, without refitting."""

from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

import torch

from uncertainty.simulation.formal import OUTPUT, run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        '--belief-only', action='store_true', help='Only simulate the main model'
    )
    selection.add_argument(
        '--hybrid-only', action='store_true', help='Add only the Hybrid simulations'
    )
    parser.add_argument(
        '--repeats', type=int, default=128, help='Independent draws per layout and model'
    )
    parser.add_argument(
        '--cap', type=int, default=128, help='Safety limit for both three-stage models'
    )
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(**vars(args))


if __name__ == '__main__':
    main()
