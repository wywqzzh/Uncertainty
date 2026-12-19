"""Fit and verify the two formal models in data/fits/. Use --verify-only for read-only replay."""

import csv
from argparse import ArgumentParser

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import torch

from scripts.fit.batch import run_batch
from uncertainty.data.datasets import DATASETS
from uncertainty.evaluation.verification import verify_pair
from uncertainty.experiments.jobs import jobs
from uncertainty.paths import FITS, ensure_writable_destination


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
    if not args.verify_only:
        pending = [job for job in [*tasks, *hybrids.values()] if not job.path().is_file()]
        run_batch(pending, args.workers, args.device)

    rows = []
    for job in tasks:
        rows.extend(verify_pair(job, hybrids[job.monkey, job.group], args.device))
    if sorted(row['dataset'] for row in rows) != sorted(DATASETS):
        raise ValueError('Expected exactly the ten primary validation conditions')
    rows.sort(key=lambda row: (row['monkey'], ('no_mask', 'c1', 'low').index(row['group'])))
    for row in rows:
        print(
            f"{row['dataset']}   n={row['transitions']}   "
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
