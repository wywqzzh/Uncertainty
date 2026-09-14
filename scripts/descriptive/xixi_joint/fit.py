#!/usr/bin/env python
"""Fit joint linear/MLP beliefs on Xixi c0.0625, then evaluate validation-selected fits."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import yaml

from scripts.descriptive.differentiable.fit import fit_one
from scripts.descriptive.differentiable.common import load_result, load_subset
from scripts.descriptive.differentiable.evaluate import main as evaluate_main


DEFAULT_OUTPUT = ROOT / "exploration/categorical_differentiable_xixi"
CONFIG_DIR = ROOT / "scripts/descriptive/differentiable/configs"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--count", type=int, default=1, help="Independent starts per readout")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke-test", action="store_true", help="Two short fits, no saved results or test evaluation")
    args = parser.parse_args(argv)
    if args.max_workers < 1 or not 1 <= args.count <= 50:
        parser.error("Use positive workers and 1..50 starts per readout")

    configs = {}
    for kind in ("linear", "mlp"):
        config = yaml.safe_load((CONFIG_DIR / f"{kind}.yaml").read_text())
        config["count"] = 1 if args.smoke_test else args.count
        if args.smoke_test:
            config["training"]["max_epochs"] = 2
        configs[kind] = config

    prepared = {}
    for subset in ("train", "validation"):
        prepared[subset] = load_subset(configs["linear"], subset, 32 if args.smoke_test else None)
    tasks = []
    for index in range(configs["linear"]["count"]):
        for kind, config in configs.items():
            seed = config["seed"] + index
            output = args.output_dir / kind
            dataset = config["split"]["dataset"]
            path = output / "data" / dataset / f"{dataset}_seed-{seed}.joblib"
            if path.exists() and not args.smoke_test:
                saved = load_result(path)
                if saved["config"] != config:
                    raise ValueError(f"Existing result uses a different configuration: {path}")
                continue
            tasks.append((kind, config, seed, output))

    workers = min(args.max_workers, len(tasks))
    if args.device == "cuda":
        workers = min(workers, 2)
    print(f"Pending={len(tasks)}, workers={workers}; fixed sessions; test not prepared", flush=True)
    start = perf_counter()
    if tasks:
        with TemporaryDirectory(prefix="xixi-joint-") as directory:
            cache_path = Path(directory) / "trials.joblib"
            joblib.dump(prepared, cache_path, compress=0)
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                futures = {}
                for kind, config, seed, output in tasks:
                    future = pool.submit(fit_one, config, seed, cache_path, output, args.device, args.smoke_test)
                    futures[future] = kind
                for count, future in enumerate(as_completed(futures), 1):
                    print(f"[{count}/{len(tasks)}] {futures[future]} {future.result()}", flush=True)
    print(f"Fit wall time: {perf_counter()-start:.1f} seconds", flush=True)
    if not args.smoke_test:
        # Both model selections are frozen before any test results influence analysis.
        for kind in configs:
            evaluate_main(["--result-dir", str(args.output_dir / kind), "--device", args.device])
        for kind in configs:
            evaluate_main(["--result-dir", str(args.output_dir / kind), "--device", args.device, "--unlock-test"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
