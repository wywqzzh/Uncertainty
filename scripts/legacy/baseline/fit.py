"""Jointly fit Bayesian dynamic decision fixation, stopping and choice parameters."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

if not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import _bootstrap  # noqa: F401

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from uncertainty.data.datasets import DATASETS
from uncertainty.experiments.jobs import output_root
from uncertainty.training.baseline import fit_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--output-dir", type=Path, default=output_root(1))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument(
        "--cpu-threads", type=int, default=1, help="PyTorch CPU threads per fit process."
    )
    parser.add_argument(
        "--split-method",
        choices=("session", "trial"),
        default="trial",
        help="Split by sorted sessions or randomly assign whole trials (70/15/15).",
    )
    parser.add_argument(
        "--yaya-reveal-radius",
        type=float,
        default=2.4,
        help="Keep this reveal radius in Yaya mask datasets; Yaya20 has no radius field.",
    )
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--finalize-test", action="store_true", help="Explicit final held-out evaluation after selection"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overwrite", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    data_config = {"split_method": args.split_method, "yaya_reveal_radius": args.yaya_reveal_radius}
    overrides = {}
    if args.max_epochs is not None:
        overrides["max_epochs"] = args.max_epochs
    if args.patience is not None:
        overrides["patience"] = args.patience
    if args.smoke_test and (args.resume or args.finalize_test):
        parser.error("Smoke tests cannot resume or finalize")
    if any(v < 1 for v in (*overrides.values(), args.max_workers, args.cpu_threads)):
        parser.error("Epoch, patience and worker counts must be positive")
    pending = list(dict.fromkeys(args.datasets))
    options = dict(
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        training_override=overrides,
        smoke=args.smoke_test,
        data_config=data_config,
        cpu_threads=args.cpu_threads,
        finalize_test=args.finalize_test,
        resume=args.resume,
        overwrite=args.overwrite,
    )
    if args.max_workers == 1:
        for dataset in pending:
            result = fit_dataset(dataset, **options)
            print(result, flush=True)
            if args.finalize_test and result['stop_reason'] == 'requested':
                raise RuntimeError(f"{dataset} interrupted. Resume before final evaluation.")
        return 0
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(fit_dataset, dataset, **options) for dataset in pending]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(f"[{done}/{len(futures)}] {result}", flush=True)
            if args.finalize_test and result['stop_reason'] == 'requested':
                raise RuntimeError(f"{result['dataset']} interrupted. Resume before final evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
