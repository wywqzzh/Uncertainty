#!/usr/bin/env python
"""Fit belief-only STOP class weights, then simulate and analyse each fit."""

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


def run_weight(weight: float, args) -> float:
    output = args.output_dir / f"alpha-{weight:g}"
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / ("smoke.log" if args.smoke_test else "run.log")
    fit_arguments = [
        "--datasets", args.dataset, "--readout", "linear", "--seed", str(args.seed),
        "--device", args.device, "--output-dir", str(output),
        "--reference-fit", str(args.reference_fit), "--stop-continue-weight", str(weight),
    ]
    if args.smoke_test:
        fit_arguments.append("--smoke-test")
    if args.path_features is not None:
        fit_arguments.append("--path-features" if args.path_features else "--no-path-features")
    if args.overwrite:
        fit_arguments.append("--overwrite")
    with log_path.open("a") as log:
        print(f"alpha={weight:g}: fitting", flush=True)
        run_command("fit.py", fit_arguments, log)
        if args.smoke_test:
            return weight

        print(f"alpha={weight:g}: plotting fit", flush=True)
        run_command("plot.py", [
            "--datasets", args.dataset, "--result-dir", str(output),
            "--figure-dir", str(output / "figs"), "--device", "cpu",
        ], log)

        print(f"alpha={weight:g}: stochastic simulation", flush=True)
        simulation_arguments = [
            "--datasets", args.dataset, "--result-dir", str(output), "--policy", "stochastic",
            "--fit-seed", str(args.seed), "--seed", str(args.seed),
            "--max-fixations", str(args.max_fixations), "--device", "cpu",
        ]
        if args.overwrite:
            simulation_arguments.append("--overwrite")
        run_command("simulate.py", simulation_arguments, log)

        print(f"alpha={weight:g}: mechanism analysis", flush=True)
        simulation = output / "simulations" / f"stochastic_maxfix-{args.max_fixations}_seed-{args.seed}"
        mechanism = output / "mechanism_comparison"
        run_command("mechanism/compute.py", [
            "--datasets", args.dataset, "--fit-dir", str(output),
            "--simulation-dir", str(simulation), "--output-dir", str(mechanism),
            "--fit-seed", str(args.seed), "--device", "cpu",
        ], log)
        run_command("mechanism/plot.py", [
            "--datasets", args.dataset, "--metrics-dir", str(mechanism / "data"),
            "--output-dir", str(mechanism / "figs"),
        ], log)
    return weight


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_bhv-c0.0625_dedup")
    parser.add_argument("--reference-fit", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--path-features", action=argparse.BooleanOptionalAction, default=None,
                        help="Use path reward means and variances for STOP and choice.")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.7, 0.74, 0.78, 0.82, 0.86, 0.9])
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        experiment = "bayesian_dynamic_decision_path_readout" if args.path_features else "bayesian_dynamic_decision_belief_stop"
        args.output_dir = ROOT / "exploration" / experiment
    if args.reference_fit is None:
        args.reference_fit = (ROOT / "exploration" / "bayesian_dynamic_decision_linear" / "data"
                              / args.dataset / f"{args.dataset}_seed-{args.seed}.joblib")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = [pool.submit(run_weight, weight, args) for weight in args.weights]
        for future in as_completed(futures):
            print(f"alpha={future.result():g}: completed", flush=True)
    if not args.smoke_test:
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("compare.py")),
            "--dataset", args.dataset, "--result-dir", str(args.output_dir),
            "--baseline-dir", str(args.reference_fit.parents[2]),
            "--weights", *map(str, args.weights), "--seed", str(args.seed),
        ], cwd=ROOT, check=True)
    print(f"Completed in {perf_counter() - started:.1f}s: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
