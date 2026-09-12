#!/usr/bin/env python
"""Fit several categorical configurations in one shared process pool."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from scripts.descriptive.categorical.fit_multiseed import fit_one, load_data  # noqa: E402
from uncertainty.categorical import (  # noqa: E402
    decode_parameters,
    generate_lbfgsb_starts,
    parse_fit_config,
    parse_model_config,
    score_model,
)
from uncertainty.task import make_geometry  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", nargs=2, action="append", metavar=("CONFIG", "OUTPUT"),
                        required=True, help="Repeat for every YAML configuration and output data root.")
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--max-workers", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    tasks = []
    warmups = []
    for config_name, output_name in args.experiment:
        config_path, output_dir = Path(config_name), Path(output_name)
        with config_path.open(encoding="utf-8") as stream:
            configuration = yaml.safe_load(stream)
        geometry = make_geometry(float(configuration["task"]["scale"]))
        model = parse_model_config(configuration["model"])
        fit = parse_fit_config(configuration["fit"], model)
        seeds = [fit.seed + index for index in range(args.n_seeds)]
        starts = generate_lbfgsb_starts(fit, args.n_seeds) if fit.optimizer == "lbfgsb" else None

        first_data = None
        for dataset in dict.fromkeys(args.datasets):
            data_path = args.data_dir / f"{dataset}.joblib"
            if dataset == "Xixi_mask_8" or dataset.startswith("Xixi_mask_8_"):
                data_path = args.data_dir / "Xixi_mask_8" / f"{dataset}.joblib"
            elif dataset.startswith(("Xixi_mask_bhv-", "Yaya_mask_bhv-")):
                data_path = args.data_dir / dataset.split("-", 1)[0] / f"{dataset}.joblib"
            if not data_path.exists():
                parser.error(f"dataset not found: {data_path}")
            data = load_data(data_path, geometry, model)
            first_data = data if first_data is None else first_data
            for index, seed in enumerate(seeds):
                output = output_dir / dataset / f"{dataset}_seed-{seed}.joblib"
                if output.exists():
                    if model.path_choice_gain:
                        saved = joblib.load(output)
                        saved_config = saved.get("config", {})
                        if (saved_config.get("task") != configuration["task"]
                                or {"normalize_features": False, **saved_config.get("model", {})}
                                != {"normalize_features": False, **configuration["model"]}
                                or parse_fit_config(saved_config.get("fit", {}), model) != replace(fit, seed=seed)
                                or saved.get("fit_seed") != seed
                                or not np.array_equal(saved.get("trial_ids"), data.trial_ids)
                                or not np.array_equal(saved.get("chosen_paths"), data.chosen_paths)):
                            raise ValueError(f"Existing conditional result does not match this task: {output}. "
                                             "Use another output directory.")
                    continue
                initialization = None if starts is None else {
                    "method": "lhs_v1", "seed": fit.seed, "count": args.n_seeds,
                    "start_id": index, "values": starts[index],
                }
                tasks.append((data_path, output, seed, configuration, False, initialization))

        midpoint = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
        warmups.append((first_data, geometry, model, fit, midpoint))
        print(f"{config_path.name}: datasets={len(args.datasets)} pending="
              f"{sum(task[3] is configuration for task in tasks)}", flush=True)

    print(f"pooled pending={len(tasks)} workers={min(args.max_workers, len(tasks))}", flush=True)
    if args.dry_run or not tasks:
        return 0

    for data, geometry, model, fit, midpoint in warmups:
        score_model(data, geometry, model, decode_parameters(midpoint, model, fit),
                    include_accuracy=fit.accuracy_lambda > 0, accuracy_tau=fit.accuracy_tau)

    with ProcessPoolExecutor(max_workers=min(args.max_workers, len(tasks)),
                             mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(fit_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            output = future.result()
            print(f"[{completed}/{len(tasks)}] saved {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
