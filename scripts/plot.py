"""Plot the seven validation behaviors from existing simulations. No fitting."""

from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

from threadpoolctl import threadpool_limits

from analysis.comparison.behavior.compare import compare
from analysis.comparison.behavior.figures import export
from analysis.comparison.behavior.metrics import compute
from uncertainty.experiments.registry import SEED
from uncertainty.paths import FIGURES


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=FIGURES / 'validation_behavior')
    p.add_argument(
        '--recompute',
        action='store_true',
        help='Regenerate summary tables from archived validation simulations.',
    )
    p.add_argument('--static-only', action='store_true', help='Skip offline viewer and ZIP.')
    p.add_argument('--dpi', type=int, default=200)
    args = p.parse_args()
    if args.recompute:
        compute(args.output)
        with threadpool_limits(1):
            compare(args.output, 3000, SEED)
    elif not (args.output / 'data/metrics.csv').exists():
        p.error("Use --recompute to create the validation tables on the first run")
    export(args.output, args.dpi, not args.static_only)


if __name__ == "__main__":
    main()
