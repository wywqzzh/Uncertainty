"""Timed full forward/backward/optimizer updates on identical real TRAIN batches."""

import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import torch
from gaussian_decision.config import configuration
from gaussian_decision.data import prepare, atomic_json
from gaussian_decision.model import GaussianDecision, VARIANTS
from gaussian_decision.loss import objective


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--integration-points', type=int, default=256)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = configuration('xixi', 'mask', args.variant, integration_points=args.integration_points)
    prepared = prepare(cfg, ROOT/'results/splits', args.device, ('train',))
    model = GaussianDecision(args.variant, 4, args.integration_points).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    b = prepared[-1]['train']['batch'].select(np.random.default_rng(44).choice(len(prepared[-1]['train']['batch']), 128, replace=False))
    mean_length = float(prepared[-1]['train']['batch'].lengths.double().mean())
    def sync():
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(args.iterations+3):
        sync(); start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        p = model(b.values, b.fixations, b.lengths, 3)
        loss = objective(p, b.fixations, b.lengths, b.choices, mean_length)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step(); model.project()
        sync()
        if i >= 3:
            times.append(time.perf_counter()-start)
    result = dict(variant=args.variant, points=args.integration_points, batch=128,
        valid_states=int((b.lengths+1).sum()), max_length=int(b.lengths.max()),
        median_update_seconds=float(np.median(times)), mean_update_seconds=float(np.mean(times)),
        peak_memory_mb=torch.cuda.max_memory_allocated()/2**20 if args.device.startswith('cuda') else None)
    atomic_json(args.output, result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
