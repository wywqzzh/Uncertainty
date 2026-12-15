"""Shared command-line arguments for validation and simulation."""

from argparse import ArgumentParser
from pathlib import Path

import torch

from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import EXPERIMENTS, MONKEYS, SEED
from uncertainty.paths import RESULTS


def arguments(description, *, simulation=False):
    p = ArgumentParser(description=description)
    p.add_argument('--model-id', required=True, type=int, choices=EXPERIMENTS)
    p.add_argument('--monkey', choices=MONKEYS)
    p.add_argument('--group')
    p.add_argument('--device', default='cuda')
    p.add_argument('--input', type=Path, help="Fit output root. Default: archived weights.")
    p.add_argument('--limit', type=int, help="Use only the first N validation trials per condition.")
    if simulation:
        p.add_argument('--output', type=Path, default=RESULTS / "simulation")
        p.add_argument('--seed', type=int, default=SEED)
        p.add_argument('--cap', type=int, default=30)
    else:
        p.add_argument('--split', choices=('validation',), default='validation')
    args = p.parse_args()
    tasks = list(jobs(args.model_id, args.monkey, args.group))
    if not tasks:
        p.error("No matching jobs")
    if args.limit is not None and args.limit < 1:
        p.error("Use a positive trial limit")
    torch.set_num_threads(1)
    return args, tasks
