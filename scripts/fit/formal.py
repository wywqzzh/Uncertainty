"""Fit and verify the three formal models in data/fits/. Use --verify-only for read-only replay."""

import csv
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import torch

from uncertainty.data.datasets import DATASETS
from uncertainty.evaluation.formal import verify_pair
from uncertainty.experiments.jobs import jobs, run_batch
from uncertainty.experiments.registry import ensure_writable_destination
from uncertainty.paths import FITS
from uncertainty.training.tree import tree_fit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        '--workers', type=int, choices=(1, 2, 3), default=3, help='Concurrent three-stage fits'
    )
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--verify-only', action='store_true', help='Never train or write files')
    args = parser.parse_args()
    torch.set_num_threads(1)
    tasks = list(jobs(15))
    hybrids = {(j.monkey, j.group): j for j in jobs(17)}
    tasks.sort(key=lambda j: (j.group == 'low', j.monkey == 'yaya'), reverse=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        if not args.verify_only:
            pending = [job for job in [*tasks, *hybrids.values()] if not job.path().is_file()]
            main_fits = pool.submit(run_batch, pending, args.workers, args.device)
        trees = {}
        for job in tasks:
            trees[job] = tree_fit(job.monkey, job.group, verify_only=args.verify_only)
            print('Tree ready', job.monkey, job.group, flush=True)
        if not args.verify_only:
            main_fits.result()

    rows = []
    for job in tasks:
        hybrid = hybrids[job.monkey, job.group]
        main = verify_pair(job, trees[job], args.device)
        control = verify_pair(hybrid, trees[job], args.device)
        for row, other in zip(main, control, strict=True):
            if any(row[k] != other[k] for k in row.keys() & other.keys()):
                raise ValueError(f"Mismatched validation results for {row['dataset']}")
            rows.append({**row, **other})
    if sorted(row['dataset'] for row in rows) != sorted(DATASETS):
        raise ValueError('Expected exactly the ten primary validation conditions')
    rows.sort(key=lambda row: (row['monkey'], ('no_mask', 'c1', 'low').index(row['group'])))
    for row in rows:
        print(
            f"{row['dataset']}   n={row['transitions']}   Tree={row['tree_transition_top1']:.2%}   "
            f"Belief-Guided Search={row['belief_search_transition_top1']:.2%}   Hybrid={row['hybrid_transition_top1']:.2%}"
        )
    if not args.verify_only:
        path = FITS / 'validation.csv'
        ensure_writable_destination(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        with temp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
        print(path)


if __name__ == '__main__':
    main()
