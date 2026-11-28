"""Train one independent Gaussian model; TEST is intentionally unavailable."""

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import torch
from gaussian_decision.config import configuration
from gaussian_decision.model import VARIANTS
from gaussian_decision.training import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monkey', choices=('xixi', 'yaya'), required=True)
    parser.add_argument('--partition', choices=('mask', 'no_mask'), required=True)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--integration-points', type=int, default=256)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = configuration(args.monkey, args.partition, args.variant, data_root=args.data_root,
                           epochs=2 if args.smoke_test else args.epochs,
                           integration_points=args.integration_points)
    base = ROOT/'results'/('smoke' if args.smoke_test else 'fits')
    folder = args.output or base/args.monkey/args.partition/args.variant
    fit(config, folder, ROOT/'results/splits', args.device, args.resume, 16 if args.smoke_test else None)


if __name__ == '__main__':
    main()
