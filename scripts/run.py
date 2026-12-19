"""List formal fits and optional reference models, or launch a batch of fits."""

from argparse import ArgumentParser
from pathlib import Path

if not __package__:
    import _bootstrap  # noqa: F401

from scripts.fit.batch import run_batch
from uncertainty.config import MONKEYS
from uncertainty.experiments.jobs import EXPERIMENTS, jobs, output_root
from uncertainty.paths import ROOT


def list_models():
    for number, spec in sorted(EXPERIMENTS.items()):
        files = [job.path() for job in jobs(number)]
        actual = sum(p.is_file() for p in files)
        role = "formal" if number in (15, 17) else "optional"
        print(
            f"{number:2}  {spec['family']:10} {spec['update']:9} {spec['choice']:10} "
            f"{role:8}  {actual:2}/{len(files)}  {output_root(number).relative_to(ROOT)}"
            + (f"  [{spec['name']}]" if spec['name'] else "")
        )


def main():
    p = ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true")
    action.add_argument("--model-id", type=int, choices=EXPERIMENTS)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--monkey", choices=MONKEYS)
    p.add_argument("--group")
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.list:
        return list_models()
    tasks = list(jobs(args.model_id, args.monkey, args.group))
    if not tasks:
        p.error("No matching jobs")
    run_batch(tasks, args.workers, args.device, args.output, args.epochs, args.smoke_test, args.dry_run)


if __name__ == "__main__":
    main()
