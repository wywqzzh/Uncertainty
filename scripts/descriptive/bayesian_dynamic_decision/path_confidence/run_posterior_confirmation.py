"""Fit original-belief probability matching for selected conditions, then analyze."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib

from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    GROUPS, OUTPUT, checkpoint_path,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.run_no_acceptance import (
    file_hash, write_json, protected_results, summarize_results,
)

SCRIPTS = Path(__file__).parent


def run(args):
    if args.report_only:
        summarize_results(args.output, args.groups)
        return
    batch = args.output / "batch"
    batch.mkdir(parents=True, exist_ok=True)
    run_lock = (batch / "run.lock").open("w")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = dict(stage="fitting", pid=os.getpid(), started=time.time(),
                  test_evaluated=False, jobs={})
    lock = Lock()

    def mark(group, stage, **values):
        with lock:
            status["jobs"].setdefault(group, {}).update(stage=stage, **values)
            status["updated"] = time.time()
            write_json(batch / "status.json", status)

    protected = protected_results(args.output)

    def command(group, stage, script, arguments):
        log = batch / f"{group}_{stage}.log"
        with log.open("a") as stream:
            process = subprocess.Popen([sys.executable, "-u", str(script), *arguments],
                                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            mark(group, stage, pid=process.pid, log=str(log))
            last_epoch = None
            while process.poll() is None:
                lines = log.read_text().splitlines()
                latest = next((json.loads(line) for line in reversed(lines)
                               if line.startswith("{")), {})
                epoch = latest.get("epoch")
                if epoch is not None and epoch != last_epoch:
                    last_epoch = epoch
                    mark(group, stage, current=latest)
                    if epoch % 50 == 0:
                        print(json.dumps(dict(stage=stage, **latest)), flush=True)
                time.sleep(5)
        if process.returncode:
            raise RuntimeError(f"{group} {stage} failed; see {log}")

    def subject(group):
        path = checkpoint_path(args.output, group, True)
        if path.exists():
            saved_model = joblib.load(path)['config']['model']['path_confidence']['mechanism']
            if saved_model != "posterior_confirmation":
                raise ValueError(f"Unsupported saved model: {saved_model}; use a new output.")
        if path.exists() and args.contrasts is not None:
            saved = joblib.load(path)["config"]["model"]["joint_contrast"]["contrasts"]
            if set(saved) != set(args.contrasts):
                raise ValueError(f"Existing conditions {saved} differ from {args.contrasts}; use a new output.")
        complete = path.exists() and joblib.load(path)["epochs"] >= args.max_epochs
        if not complete:
            arguments = ["--group", group,
                         "--output", str(args.output), "--device", args.device,
                         "--max-epochs", str(args.max_epochs), "--patience", str(args.max_epochs)]
            if args.contrasts is not None:
                arguments += ["--contrasts", *args.contrasts]
            if (path.parent / "training_state.pt").exists():
                arguments.append("--resume")
            command(group, "fit", SCRIPTS / "fit.py", arguments)
        command(group, "analysis", SCRIPTS / "analyze.py",
                ["--group", group, "--checkpoint", str(path), "--device", args.device])
        mark(group, "complete")

    try:
        with ThreadPoolExecutor(max_workers=min(2, len(args.groups))) as pool:
            list(pool.map(subject, args.groups))
        summarize_results(args.output, args.groups)
        changed = [p for p, digest in protected.items()
                   if not (ROOT / p).is_file() or file_hash(ROOT / p) != digest]
        assert not changed, changed
        status.update(stage="complete", protected_files=len(protected), ended=time.time())
    except Exception as error:
        status.update(stage="failed", error=str(error), ended=time.time())
        raise
    finally:
        write_json(batch / "status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--contrasts", nargs="+", choices=("reference", "1", "0.25", "0.125", "0.0625"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    run(args)
