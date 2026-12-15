"""Fit one shared F8-8 to five conditions, without evaluating TEST."""

import argparse
import os
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from uncertainty.data.datasets import GROUPS
from uncertainty.experiments.diffusion import (
    build_model,
    checkpoint_path,
    evaluate_conditions,
    initial_record,
)
from uncertainty.experiments.registry import output_root
from uncertainty.training.trainer import fit as fit_joint


def fit(args):
    return fit_joint(
        args,
        create_record=initial_record,
        model_factory=build_model,
        evaluator=evaluate_conditions,
        destination=checkpoint_path(args.output, args.group, args.forgetting),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument(
        '--forgetting', action='store_true', default=True, help='Retained model (always enabled).'
    )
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
