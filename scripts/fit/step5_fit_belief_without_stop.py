"""Fit exploration and choice without STOP supervision, or check saved fits."""

import os
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import numpy as np
import torch

from scripts.fit.fit_batch import run_logged
from uncertainty.config import MONKEYS
from uncertainty.training.belief_without_stop import evaluate, folder_for, frozen, train


def tasks_for(batch):
    """主实验覆盖全部条件，两个重复种子只覆盖 Mask。"""
    for seed in (1234, 1235, 1236):
        if batch == "primary" and seed != 1234:
            continue
        if batch == "replicate" and seed == 1234:
            continue
        groups = ("low", "c1", "no_mask") if seed == 1234 else ("low", "c1")
        for group in groups:
            for monkey in MONKEYS:
                yield monkey, group, seed


def verify_fits(tasks):
    torch.set_num_threads(1)
    for monkey, group, seed in tasks:
        model, record, data, batches = frozen(monkey, group, seed)
        mean, rows = evaluate(model, data, batches)
        actual = {"mean": mean, **rows}
        saved = {"mean": record["validation"], **record["condition_validation"]}
        if actual.keys() != saved.keys():
            raise ValueError(f"Unexpected conditions for {monkey} {group} {seed}")
        for name, metrics in actual.items():
            for key, value in metrics.items():
                np.testing.assert_allclose(value, saved[name][key], rtol=1e-9, atol=1e-10,
                                           err_msg=f"{monkey} {group} {seed} {name} {key}")
        print(f"{monkey} {group} seed={seed} validation score={mean['score']:.6f}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("monkey", nargs="?", choices=MONKEYS)
    parser.add_argument("group", nargs="?", choices=("c1", "low", "no_mask"))
    parser.add_argument("--seed", type=int, help="Single fit only (default 1234)")
    parser.add_argument("--batch", choices=("primary", "replicate", "all"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="CPU replay, all 14 fits by default")
    mode.add_argument("--dry-run", action="store_true", help="Print commands without writing")
    args = parser.parse_args()
    if args.monkey:
        if not args.group or args.batch:
            parser.error("Specify monkey and group together, without --batch")
        seed = 1234 if args.seed is None else args.seed
        if not (args.verify_only or args.dry_run):
            return train(args.monkey, args.group, seed, args.device)
        tasks = [(args.monkey, args.group, seed)]
    else:
        if args.seed is not None or not (args.batch or args.verify_only or args.dry_run):
            parser.error("Specify monkey and group for a single fit or --batch for multiple fits")
        tasks = list(tasks_for(args.batch or "all"))
    if args.verify_only:
        return verify_fits(tasks)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def execute(task):
        monkey, group, seed = task
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), monkey, group,
               "--seed", str(seed), "--device", args.device]
        print(" ".join(cmd), flush=True)
        if not args.dry_run:
            run_logged(cmd, folder_for(*task), env=env)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, tasks))


if __name__ == "__main__":
    main()
