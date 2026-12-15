"""Compare models on the ten primary validation conditions, giving each equal weight."""

import csv
import sys
from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

from analysis.comparison.validation import comparison
from uncertainty.experiments.registry import EXPERIMENTS


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--models', type=int, nargs='+', choices=EXPERIMENTS, default=list(EXPERIMENTS))
    p.add_argument('--output', type=Path, help='Optional new CSV file. Default: stdout.')
    args = p.parse_args()
    rows = list(comparison(args.models))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
    out = args.output.open("x", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output:
            out.close()


if __name__ == "__main__":
    main()
