"""Generate validation predictions, simulations and independent figures."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import torch
from gaussian_decision.analysis import analyze, summarize

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.run:
        analyze(args.run, ROOT/'results/splits', args.device, 16 if args.smoke_test else None)
    summarize(ROOT/'results')
