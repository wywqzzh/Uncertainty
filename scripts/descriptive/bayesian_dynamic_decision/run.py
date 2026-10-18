#!/usr/bin/env python
"""Fit, plot, simulate and analyse the Bayesian dynamic decision model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.descriptive.bayesian_dynamic_decision.common import DATASETS, default_output_dir


def run(script: str, arguments: list[str]) -> None:
    command = [sys.executable, str(SCRIPTS / script), *arguments]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["Xixi_mask_bhv-c0.0625_dedup"])
    parser.add_argument("--readout", choices=("local", "linear", "mlp"), default="linear")
    parser.add_argument("--choice-readout", choices=("shared", "node_mlp", "node_linear"), default="shared")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--policy", choices=("deterministic", "stochastic"), default="stochastic")
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    output = default_output_dir(args.readout, args.choice_readout) if args.output_dir is None else args.output_dir
    datasets = ["--datasets", *args.datasets]
    overwrite = ["--overwrite"] if args.overwrite else []
    fit_arguments = [*datasets, "--readout", args.readout, "--output-dir", str(output),
                     "--choice-readout", args.choice_readout,
                     "--seed", str(args.seed), "--device", args.device,
                     "--max-workers", str(args.max_workers), *overwrite]
    if args.smoke_test:
        fit_arguments.append("--smoke-test")
    run("fit.py", fit_arguments)
    if args.smoke_test:
        return 0
    run("plot.py", [*datasets, "--result-dir", str(output),
                    "--figure-dir", str(output / "figs"), "--device", "cpu"])
    run("simulate.py", [*datasets, "--result-dir", str(output), "--policy", args.policy,
                        "--fit-seed", str(args.seed), "--seed", str(args.seed),
                        "--max-fixations", str(args.max_fixations), "--device", "cpu", *overwrite])
    simulation = output / "simulations" / f"{args.policy}_maxfix-{args.max_fixations}_seed-{args.seed}"
    mechanism = output / "mechanism_comparison"
    observable = mechanism / "observable"
    model_based = mechanism / "model_based" / "all"
    run("mechanism/compute.py", [*datasets, "--fit-dir", str(output), "--fit-seed", str(args.seed),
                                 "--simulation-dir", str(simulation),
                                 "--output-dir", str(model_based), "--seed", str(args.seed),
                                 "--max-fixations", str(args.max_fixations)])
    run("mechanism/plot.py", [*datasets,
                              "--metrics-dir", str(model_based / "data"),
                              "--output-dir", str(model_based / "figs")])
    run("mechanism/observable.py", [*datasets, "--result-dir", str(output),
                                   "--simulation-dir", str(simulation),
                                   "--output-dir", str(observable),
                                   "--seed", str(args.seed),
                                   "--max-fixations", str(args.max_fixations)])
    run("mechanism/plot_observable.py", [*datasets,
                                        "--input-dir", str(observable / "all" / "data"),
                                        "--output-dir", str(observable / "all" / "figs")])
    mask_datasets = [name for name in DATASETS if "_mask_bhv-" in name]
    if all((simulation / "data" / name / f"{name}.joblib").is_file() for name in mask_datasets):
        run("mechanism/contrast_summary.py", ["--result-dir", str(output),
                                              "--simulation-dir", str(simulation),
                                              "--seed", str(args.seed),
                                              "--max-fixations", str(args.max_fixations)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
