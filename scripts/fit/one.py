"""Fit one registered model on one subject and training group."""

from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

from uncertainty.experiments.jobs import fit_one, jobs
from uncertainty.experiments.registry import EXPERIMENTS, MONKEYS


def main(*, model_id=None):
    p = ArgumentParser(description=__doc__)
    if model_id is None:
        p.add_argument("--model-id", required=True, type=int, choices=EXPERIMENTS)
    else:
        p.set_defaults(model_id=model_id)
    p.add_argument("--monkey", required=True, choices=MONKEYS)
    p.add_argument(
        "--group",
        required=True,
        help="Dataset ID (1), joint (2), no_mask/c1/low (12, 15, 17)",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    tasks = list(jobs(args.model_id, args.monkey, args.group))
    if len(tasks) != 1:
        p.error(f"Choose one of {[j.group for j in jobs(args.model_id,args.monkey)]}")
    fit_one(tasks[0], args.device, args.output, args.epochs, args.resume, args.smoke_test)


if __name__ == "__main__":
    main()
