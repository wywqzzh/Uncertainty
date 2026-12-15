"""Verify saved validation data, with optional full model replay on the original GPU."""

from argparse import ArgumentParser

if not __package__:
    import _bootstrap  # noqa: F401

import torch

from uncertainty.evaluation.formal import verify_pair
from uncertainty.evaluation.verification import verify
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.registry import EXPERIMENTS
from uncertainty.experiments.replay import verify_legacy
from uncertainty.training.tree import tree_fit


def main():
    parser = ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--all', action='store_true')
    select.add_argument('--model-id', nargs='+', type=int, choices=EXPERIMENTS)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument(
        '--device', default='cuda', help="Replay device for models 1–6. Others use the saved device."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for number in args.model_id or EXPERIMENTS:
        count = 0
        for job in jobs(number):
            if job.number == 17:
                tree = tree_fit(job.monkey, job.group, verify_only=True)
                rows = verify_pair(
                    job, tree, args.device if args.replay else 'cpu', replay_predictions=args.replay
                )
                count += sum(row['validation_trials'] for row in rows)
            elif job.spec.family == 'paired':
                count += verify(job.archive, job.spec, args.replay)
            else:
                count += verify_legacy(job, args.replay, args.device)
        print(f"Model {number} passed, {count} validation trials, replay={args.replay}", flush=True)


if __name__ == '__main__':
    main()
