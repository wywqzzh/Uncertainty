#!/usr/bin/env python
"""Screen readouts on validation, cross finalists, then replicate frozen architectures."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset, load_result
from scripts.descriptive.bayesian_dynamic_decision.readout_search.catalog import (
    DATASET, OUTPUT_DIR, FIXATION, CHOICE, make_config, result_path, screening_pairs,
)
from scripts.descriptive.bayesian_dynamic_decision.readout_search.train import fit_one


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_job(job):
    root, pair, seed, epochs, patience, device, trial_limit, evaluate_test = job
    log_path = Path(root) / "logs" / f"{'_'.join(pair)}_seed-{seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        return fit_one(make_config(*pair), result_path(root, pair, seed), seed=seed,
                       max_epochs=epochs, patience=patience, device=device,
                       trial_limit=trial_limit, evaluate_test=evaluate_test)


def run_pool(args, pairs, seeds, epochs, evaluate_test=False):
    jobs = [(str(args.output_dir), pair, seed, epochs, args.patience, args.device,
             args.trial_limit, evaluate_test) for seed in seeds for pair in pairs]
    started = perf_counter()
    devices = [(args.device, args.workers)]
    if args.cpu_workers:
        devices.append(("cpu", args.cpu_workers))
    queue = iter(jobs)
    completed = 0
    with ExitStack() as stack:
        pending = {}
        for device, workers in devices:
            pool = stack.enter_context(ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")))
            for _ in range(min(workers, len(jobs))):
                job = next(queue, None)
                if job is None:
                    break
                job = (*job[:5], device, *job[6:])
                pending[pool.submit(run_job, job)] = (pool, device)
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pool, device = pending.pop(future)
                summary = future.result()
                completed += 1
                print(json.dumps({"completed": completed, "total": len(jobs), "device": device,
                                  "wall_seconds": round(perf_counter() - started, 1), **summary}), flush=True)
                job = next(queue, None)
                if job is not None:
                    job = (*job[:5], device, *job[6:])
                    pending[pool.submit(run_job, job)] = (pool, device)


def validation_rows(root, pairs, seed=1234):
    rows = []
    for pair in pairs:
        result = load_result(result_path(root, pair, seed))
        rows.append({"fixation": pair[0], "choice": pair[1],
                     "score": result["validation"]["selection_score"],
                     "best_epoch": result["best_epoch"], "epochs": result["epochs"],
                     "parameter_count": result["parameter_count"]})
    return sorted(rows, key=lambda row: (row["score"], row["fixation"], row["choice"]))


def select_cross(root):
    rows = validation_rows(root, screening_pairs())
    best_e = [row["fixation"] for row in rows if row["choice"] == "C0" and row["fixation"] != "E0"][:2]
    best_c = [row["choice"] for row in rows if row["fixation"] == "E0" and row["choice"] != "C0"][:2]
    return [(e, c) for e in best_e for c in best_c]


def select_finalists(root, cross):
    rows = validation_rows(root, screening_pairs() + cross)
    return [(row["fixation"], row["choice"]) for row in rows
            if (row["fixation"], row["choice"]) != ("E0", "C0")][:2]


def protocol(args):
    config = make_config("E0", "C0")
    prepared = load_dataset(DATASET, config, args.trial_limit)
    path = prepared["path"]
    return {
        "dataset": DATASET, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split": prepared["split"],
        "trials": {key: part["trials"].trial_count for key, part in prepared["subsets"].items()},
        "fixation_candidates": FIXATION, "choice_candidates": CHOICE,
        "training": config["training"], "screen_epochs": args.screen_epochs,
        "replicate_epochs": args.replicate_epochs, "patience": args.patience,
        "screen_seed": 1234, "replicate_seeds": [2345, 3456, 4567],
        "trial_limit": args.trial_limit,
        "selection": "validation fixation_nll_mean + stopping_time_nll_mean + choice_nll_mean",
        "initialization": "independent module streams: seed+101 fixation, +202 choice, +303 STOP",
        "test_policy": "Only frozen baseline and finalists are evaluated after validation selection; historically inspected test is exploratory.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--stage", choices=("all", "screen", "cross", "replicate", "finalize"), default="all")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cpu-workers", type=int, default=0,
                        help="Optional CPU fits alongside the GPU pool; one CPU thread per fit.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--screen-epochs", type=int, default=500)
    parser.add_argument("--replicate-epochs", type=int, default=1500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--trial-limit", type=int, help="Smoke tests only; use a separate output directory.")
    parser.add_argument("--simulation-repeats", type=int, default=5)
    parser.add_argument("--simulation-workers", type=int, default=12)
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    if args.workers < 1 or args.cpu_workers < 0 or (args.cpu_workers and not args.device.startswith("cuda")):
        parser.error("workers must be positive; cpu-workers requires a CUDA primary pool.")
    requested = protocol(args)
    protocol_path = args.output_dir / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != requested:
        raise ValueError(f"Protocol differs from {protocol_path}; use a separate directory.")
    write_json(protocol_path, requested)
    if args.stage in ("all", "screen"):
        run_pool(args, screening_pairs(), [1234], args.screen_epochs)
    if args.stage == "screen":
        return 0
    cross = select_cross(args.output_dir)
    selection_path = args.output_dir / "selection.json"
    selection = {"cross": cross, "screen_ranking": validation_rows(args.output_dir, screening_pairs())}
    write_json(selection_path, selection)
    if args.stage in ("all", "cross"):
        run_pool(args, cross, [1234], args.screen_epochs)
    if args.stage == "cross":
        return 0
    finalists = select_finalists(args.output_dir, cross)
    pairs = [("E0", "C0")] + finalists
    selection.update(finalists=finalists, ranking=validation_rows(args.output_dir, screening_pairs() + cross))
    write_json(selection_path, selection)
    if args.stage in ("all", "replicate"):
        run_pool(args, pairs, [2345, 3456, 4567], args.replicate_epochs)
    if args.stage == "replicate":
        return 0
    if args.stage in ("all", "finalize"):
        run_pool(args, pairs, [2345, 3456, 4567], args.replicate_epochs, evaluate_test=True)
        # Discovery-seed checkpoints retain the 500-epoch screening budget.
        run_pool(args, pairs, [1234], args.screen_epochs, evaluate_test=True)
        from scripts.descriptive.bayesian_dynamic_decision.readout_search.analyze import analyze
        analyze(args.output_dir)
        if args.trial_limit is None:
            from scripts.descriptive.bayesian_dynamic_decision.readout_search.simulate import main as simulate
            simulate(["--result-dir", str(args.output_dir), "--repeats", str(args.simulation_repeats),
                      "--workers", str(args.simulation_workers), "--max-fixations", "30"])
        write_json(args.output_dir / "completed.json", {
            "status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
            "finalists": finalists, "summary": str(args.output_dir / "summary.csv"),
            "simulation_repeats": args.simulation_repeats if args.trial_limit is None else 0,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
