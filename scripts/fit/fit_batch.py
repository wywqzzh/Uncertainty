"""List formal fits and optional reference models, or launch a batch of fits."""

import subprocess
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

from uncertainty.config import MONKEYS
from uncertainty.experiments.jobs import EXPERIMENTS, jobs, output_root
from uncertainty.experiments.records import completed_fit
from uncertainty.paths import ROOT, ensure_writable_destination
from uncertainty.training.checkpoint import resume_path


def run_logged(cmd, folder, *, env=None):
    ensure_writable_destination(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "training.log").open("a") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, env=env)


def run_batch(tasks, workers, device, output=None, epochs=None, smoke=False, dry_run=False):
    """Independent child processes isolate PyTorch settings and random streams."""

    def execute(job):
        path = job.path(output)
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("fit_single_model.py")),
            "--model-id",
            str(job.number),
            "--monkey",
            job.monkey,
            "--group",
            job.group,
            "--device",
            device,
        ]
        if output is not None:
            cmd.extend(["--output", str(output.resolve())])
        if epochs is not None:
            cmd.extend(["--epochs", str(epochs)])
        if smoke:
            cmd.append("--smoke-test")
        elif resume_path(path, job.spec['family']).exists():
            cmd.append("--resume")
        print(" ".join(cmd), flush=True)
        if dry_run:
            return
        if smoke:
            subprocess.run(cmd, cwd=ROOT, check=True)
            return
        run_logged(cmd, path.parent)
        if not completed_fit(job, path, job.epochs if epochs is None else epochs):
            raise RuntimeError(f"Fit incomplete at {path}. Check STOP and training.log before resuming.")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(execute, tasks))


def fit_formal(model_id, description):
    """只调度指定三阶段模型，已有拟合也要独立回放核验。"""
    import torch

    from uncertainty.evaluation.verification import verify

    parser = ArgumentParser(description=description)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Replay saved fits without writing")
    mode.add_argument("--dry-run", action="store_true", help="List all six commands without running them")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tasks = list(jobs(model_id))
    if model_id == 15:
        tasks.sort(key=lambda j: (j.group == "low", j.monkey == "yaya"), reverse=True)
    if args.dry_run:
        return run_batch(tasks, args.workers, args.device, dry_run=True)
    if not args.verify_only:
        run_batch([j for j in tasks if not j.path().is_file()], args.workers, args.device)
    count = sum(verify(job, True, args.device) for job in tasks)
    print(f"Model {model_id} passed, {count} validation trials, replay=True")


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
