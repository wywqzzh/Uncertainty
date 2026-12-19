"""Verify formal validation data, with optional full replay on the original GPU."""

from argparse import ArgumentParser

if not __package__:
    import _bootstrap  # noqa: F401

import torch

from uncertainty.evaluation.verification import verify
from uncertainty.experiments.jobs import jobs

FORMAL_MODELS = (15, 17)


def main():
    parser = ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument('--all', action='store_true')
    select.add_argument('--model-id', nargs='+', type=int, choices=FORMAL_MODELS)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument(
        '--device',
        default='cuda',
        help="Replay device for the main model and Hybrid.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for number in args.model_id or FORMAL_MODELS:
        count = sum(verify(job, args.replay, args.device) for job in jobs(number))
        print(f"Model {number} passed, {count} validation trials, replay={args.replay}", flush=True)


if __name__ == '__main__':
    main()
