"""Launch independent fits through the single-job CLI."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from uncertainty.experiments.records import completed_fit
from uncertainty.paths import ROOT, ensure_writable_destination
from uncertainty.training.checkpoint import resume_path


def run_batch(tasks, workers, device, output=None, epochs=None, smoke=False, dry_run=False):
    """Independent child processes isolate PyTorch settings and random streams."""

    def execute(job):
        path = job.path(output)
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("one.py")),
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
        ensure_writable_destination(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / "training.log").open("a") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not completed_fit(job, path, job.epochs if epochs is None else epochs):
            raise RuntimeError(f"Fit incomplete at {path}. Check STOP and training.log before resuming.")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(execute, tasks))
