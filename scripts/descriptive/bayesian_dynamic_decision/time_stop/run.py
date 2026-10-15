#!/usr/bin/env python
"""Fit time-only and time-plus-belief STOP, simulate, and plot both experiments."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = Path(__file__).resolve().parents[1]


def run_command(script: str, arguments: list[str], log) -> None:
    command = [sys.executable, str(SCRIPTS / script), *arguments]
    print(shlex.join(command), file=log, flush=True)
    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_mode(mode: str, args) -> str:
    output = args.output_dir / mode
    output.mkdir(parents=True, exist_ok=True)
    with (output / ("smoke.log" if args.smoke_test else "run.log")).open("a") as log:
        arguments = [
            "--datasets", args.dataset, "--readout", "linear", "--stop-mode", mode,
            "--no-path-features", "--seed", str(args.seed), "--device", args.device,
            "--output-dir", str(output), "--reference-fit", str(args.reference_fit),
        ]
        if args.smoke_test:
            arguments.append("--smoke-test")
        if args.overwrite:
            arguments.append("--overwrite")
        print(f"{mode}: fitting", flush=True)
        run_command("fit.py", arguments, log)
        if args.smoke_test:
            return mode

        print(f"{mode}: plotting", flush=True)
        run_command("plot.py", [
            "--datasets", args.dataset, "--result-dir", str(output),
            "--figure-dir", str(output / "figs"), "--device", "cpu",
        ], log)
        arguments = [
            "--datasets", args.dataset, "--result-dir", str(output), "--policy", "stochastic",
            "--fit-seed", str(args.seed), "--seed", str(args.seed),
            "--max-fixations", str(args.max_fixations), "--device", "cpu",
        ]
        if args.overwrite:
            arguments.append("--overwrite")
        print(f"{mode}: stochastic simulation", flush=True)
        run_command("simulate.py", arguments, log)
        simulation = output / "simulations" / f"stochastic_maxfix-{args.max_fixations}_seed-{args.seed}"
        mechanism = output / "mechanism_comparison"
        print(f"{mode}: mechanism analysis", flush=True)
        run_command("mechanism/compute.py", [
            "--datasets", args.dataset, "--fit-dir", str(output),
            "--simulation-dir", str(simulation), "--output-dir", str(mechanism),
            "--fit-seed", str(args.seed), "--device", "cpu",
        ], log)
        run_command("mechanism/plot.py", [
            "--datasets", args.dataset, "--metrics-dir", str(mechanism / "data"),
            "--output-dir", str(mechanism / "figs"),
        ], log)
    return mode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_bhv-c0.0625_dedup")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_time_stop")
    parser.add_argument("--reference-fit", type=Path)
    parser.add_argument("--modes", nargs="+", choices=("time_only", "time_belief"),
                        default=["time_only", "time_belief"])
    parser.add_argument("--max-workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.reference_fit is None:
        args.reference_fit = (ROOT / "exploration" / "bayesian_dynamic_decision_belief_stop" / "alpha-0.7"
                              / "data" / args.dataset / f"{args.dataset}_seed-{args.seed}.joblib")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [pool.submit(run_mode, mode, args) for mode in dict.fromkeys(args.modes)]
        for future in as_completed(futures):
            print(f"completed {future.result()}", flush=True)
    print(f"finished in {perf_counter() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
