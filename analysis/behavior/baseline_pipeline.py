#!/usr/bin/env python
"""Fit, plot, simulate and analyse the Bayesian dynamic decision model."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from uncertainty.experiments.registry import ensure_writable_destination, output_root
from uncertainty.paths import FIGURES, ROOT

MODULES = {
    "fit.py": "uncertainty.training.baseline",
    "simulate.py": "uncertainty.simulation.empirical",
    "plot.py": "analysis.prediction.baseline",
    "summary.py": "analysis.parameters.baseline",
    **{
        f"mechanism/{name}.py": f"analysis.behavior.{name}"
        for name in ("compute", "plot", "observable", "plot_observable", "contrast_summary")
    },
}

from uncertainty.data.datasets import DATASETS
from uncertainty.experiments.artifacts import simulation_path


def run(script: str, arguments: list[str]) -> None:
    command = [sys.executable, '-m', MODULES[script], *arguments]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--data-dir", type=Path, default=output_root(1))
    parser.add_argument("--figure-dir", type=Path, default=FIGURES / "baseline")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--split-method", choices=("session", "trial"), default="trial")
    parser.add_argument("--yaya-reveal-radius", type=float, default=2.4)
    parser.add_argument("--policy", choices=("deterministic", "stochastic"), default="stochastic")
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-epochs", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--resume", action="store_true")
    parser.add_argument("--finalize-test", action="store_true")
    args = parser.parse_args(argv)
    data = args.data_dir
    figures = args.figure_dir
    if not args.smoke_test:
        ensure_writable_destination(data)
        ensure_writable_destination(figures)
    datasets = ["--datasets", *args.datasets]
    overwrite = ["--overwrite"] if args.overwrite else []
    fit_arguments = [
        *datasets,
        "--output-dir",
        str(data),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--max-workers",
        str(args.max_workers),
        "--cpu-threads",
        str(args.cpu_threads),
        "--split-method",
        args.split_method,
        *overwrite,
    ]
    if args.yaya_reveal_radius is not None:
        fit_arguments.extend(["--yaya-reveal-radius", str(args.yaya_reveal_radius)])
    if args.max_epochs is not None:
        fit_arguments.extend(["--max-epochs", str(args.max_epochs)])
    if args.smoke_test:
        fit_arguments.append("--smoke-test")
    if args.resume:
        fit_arguments.append("--resume")
    if args.finalize_test:
        fit_arguments.append("--finalize-test")
    run("fit.py", fit_arguments)
    if args.smoke_test or not args.finalize_test:
        return 0
    run(
        "plot.py",
        [
            *datasets,
            "--subset",
            "test",
            "--result-dir",
            str(data),
            "--figure-dir",
            str(figures),
            "--device",
            "cpu",
            "--fit-seed",
            str(args.seed),
        ],
    )
    run(
        "summary.py",
        [
            *datasets,
            "--subset",
            "test",
            "--result-dir",
            str(data),
            "--output-dir",
            str(figures / "summary"),
            "--seed",
            str(args.seed),
        ],
    )
    run(
        "simulate.py",
        [
            *datasets,
            "--result-dir",
            str(data),
            "--policy",
            args.policy,
            "--fit-seed",
            str(args.seed),
            "--seed",
            str(args.seed),
            "--max-fixations",
            str(args.max_fixations),
            "--device",
            "cpu",
            *overwrite,
        ],
    )
    simulation_arguments = [
        "--simulation-dir",
        str(data),
        "--policy",
        args.policy,
        "--simulation-seed",
        str(args.seed),
        "--max-fixations",
        str(args.max_fixations),
        "--seed",
        str(args.seed),
    ]
    run(
        "mechanism/compute.py",
        [
            *datasets,
            "--fit-dir",
            str(data),
            "--fit-seed",
            str(args.seed),
            "--output-dir",
            str(data),
            *simulation_arguments,
        ],
    )
    run("mechanism/plot.py", [*datasets, "--metrics-dir", str(data), "--output-dir", str(figures)])
    run(
        "mechanism/observable.py",
        [*datasets, "--result-dir", str(data), "--output-dir", str(data), *simulation_arguments],
    )
    run(
        "mechanism/plot_observable.py",
        [*datasets, "--input-dir", str(data), "--output-dir", str(figures)],
    )
    mask_datasets = [name for name in DATASETS if "_mask_" in name]
    if all(
        simulation_path(data, name, args.policy, args.max_fixations, args.seed).is_file()
        for name in mask_datasets
    ):
        run(
            "mechanism/contrast_summary.py",
            ["--result-dir", str(data), "--output-dir", str(figures / "summary"), *simulation_arguments],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
