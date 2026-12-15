"""List archived weights or launch separate fits for one model."""

from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

from uncertainty.experiments import registry
from uncertainty.experiments.jobs import jobs, run_batch


def main():
    p = ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true")
    action.add_argument("--model-id", type=int, choices=registry.EXPERIMENTS)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--monkey", choices=registry.MONKEYS)
    p.add_argument("--group")
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.list:
        return registry.main()
    tasks = list(jobs(args.model_id, args.monkey, args.group))
    if not tasks:
        p.error("No matching jobs")
    run_batch(tasks, args.workers, args.device, args.output, args.epochs, args.smoke_test, args.dry_run)


if __name__ == "__main__":
    main()
