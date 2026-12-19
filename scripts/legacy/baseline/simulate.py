"""Simulate fitted Bayesian dynamic decision agents on legal-choice trials."""

import argparse
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

import torch

from uncertainty.paths import BASELINE_DIR, fitted_datasets
from uncertainty.simulation.baseline import simulate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--result-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fit-seed", type=int, default=1234)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--policy",
        choices=("deterministic", "stochastic"),
        default="stochastic",
        help="Decision policy; default: stochastic.",
    )
    parser.add_argument("--max-fixations", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.datasets is None:
        args.datasets = fitted_datasets(args.result_dir, args.fit_seed)

    destination = args.output_dir or args.result_dir
    for dataset in dict.fromkeys(args.datasets):
        print(
            simulate_dataset(
                dataset,
                args.result_dir,
                destination,
                fit_seed=args.fit_seed,
                seed=args.seed,
                device=args.device,
                policy=args.policy,
                max_fixations=args.max_fixations,
                overwrite=args.overwrite,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
