#!/usr/bin/env python
"""Run independent baseline / local-VOI / local-IG / combined experiments."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.descriptive.differentiable.fit import main as fit_model
from scripts.descriptive.differentiable.evaluate import main as evaluate_model


MODES = ("baseline", "voi", "ig", "both")
CONFIGS = Path(__file__).with_name("configs")
OUTPUT = ROOT / "exploration/categorical_differentiable_path_information"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--unlock-test", action="store_true")
    short = parser.add_mutually_exclusive_group()
    short.add_argument("--smoke-test", action="store_true")
    short.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.unlock_test and (args.smoke_test or args.dry_run):
        parser.error("Short runs do not evaluate test data.")
    for mode in args.modes:
        print(f"Experiment: {mode}", flush=True)
        arguments = ["--config", str(CONFIGS / f"{mode}.yaml"),
                     "--output-dir", str(args.output_dir / mode), "--device", args.device,
                     "--count", str(args.count), "--max-workers", "1"]
        if args.smoke_test:
            arguments.append("--smoke-test")
        if args.dry_run:
            arguments.append("--dry-run")
        fit_model(arguments)
    if args.unlock_test:
        for mode in args.modes:
            evaluate_model(["--result-dir", str(args.output_dir / mode),
                            "--device", args.device, "--unlock-test"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
