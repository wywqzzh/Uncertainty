"""Time exact path probabilities and TRAIN-only complete forward/backward passes."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch

from uncertainty.bayesian_dynamic_decision import PathConfidence
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    GROUPS, build_model, initial_record, prepare_conditions,
)


def measure(backward, parameters, device, repeats):
    def synchronize():
        if device.startswith('cuda'):
            torch.cuda.synchronize(device)

    durations = []
    for repeat in range(repeats + 3):
        for parameter in parameters:
            parameter.grad = None
        synchronize()
        tick = perf_counter()
        backward()
        synchronize()
        if repeat >= 3:
            durations.append(perf_counter() - tick)
    return float(np.median(durations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--states', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--group', choices=GROUPS, help='Also time all condition TRAIN batches, without fitting.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    geometry = make_geometry(1.)
    probability = PathConfidence(geometry.paths).to(args.device)
    logits = torch.randn(args.states, 14, 6, dtype=torch.float64, device=args.device, requires_grad=True)
    weights = torch.randn(args.states, 8, dtype=torch.float64, device=args.device)

    def confidence_backward():
        (probability(logits.softmax(-1)) * weights).sum().backward()

    seconds = measure(confidence_backward, [logits], args.device, args.repeats)
    report = dict(device=args.device, dtype='float64', states=args.states,
                  confidence_forward_backward_ms=seconds * 1000)
    if args.group:
        record = initial_record(args.group, True)
        _, tensors = prepare_conditions(record, ('train',), args.device)
        geometry = make_geometry(**record['config']['task'])
        model = build_model(record['config'], geometry).to(args.device)
        batches = [part['train'] for part in tensors.values()]
        means = [float(batch.lengths.double().mean()) for batch in batches]
        size = record['config']['training']['batch_size']

        def update():
            # Backward separately per condition, just as in joint training.
            for condition, (batch, mean) in enumerate(zip(batches, means)):
                part = batch.select(slice(0, size))
                output = model(part.value_indices, part.fixations, part.lengths, condition)
                loss = model.loss(*output[:3], part.fixations, part.lengths, part.choices, mean) / len(batches)
                loss.backward()

        if args.device.startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(args.device)
        seconds = measure(update, list(model.parameters()), args.device, args.repeats)
        steps = int(np.ceil(max(len(batch.lengths) for batch in batches) / size))
        report.update(parameters=sum(p.numel() for p in model.parameters()),
                      condition_batch_size=size, seconds_per_joint_update=seconds,
                      estimated_training_epoch_seconds=seconds * steps,
                      peak_cuda_mib=(torch.cuda.max_memory_allocated(args.device) / 2**20
                                     if args.device.startswith('cuda') else None),
                      note='TRAIN-only; excludes optimizer, validation, I/O. No saved fit or TEST evaluation.')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
