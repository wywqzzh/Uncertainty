"""Fit one shared F8-8 to five conditions, without evaluating TEST."""

import argparse
import os
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from uncertainty.data.datasets import GROUPS
from uncertainty.experiments.jobs import output_root
from uncertainty.paths import diffusion_path
from uncertainty.training.diffusion import fit as fit_joint


def fit(args):
    return fit_joint(
        group=args.group,
        device=args.device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        validation_interval=args.validation_interval,
        resume=args.resume,
        smoke_test=args.smoke_test,
        destination=diffusion_path(args.output, args.group, True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.set_defaults(forgetting=True)
    parser.add_argument('--output', type=Path, default=output_root(2))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.resume and args.smoke_test:
        parser.error('--resume cannot be used for a smoke test')
    fit(args)


if __name__ == '__main__':
    main()
