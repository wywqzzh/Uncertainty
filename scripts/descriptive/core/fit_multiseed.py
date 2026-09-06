#!/usr/bin/env python
"""Fit the YAML-defined exploration model with independent fit seeds."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import joblib
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.model import fit_exploration, parse_fit_config, parse_model_config  # noqa: E402
from uncertainty.task import make_geometry, prepare_trials  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "scripts" / "descriptive" / "exploration_direct.yaml"
DEFAULT_DATASETS = ("Xixi5", "Xixi15", "Yaya20", "Yaya_mask_3", "Xixi_mask_8")
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "exploration"
    / "models"
    / "dir_no-forget_fixed-u_d-sd-sw-cl-tr"
    / "data"
)


def _load_batch(path: Path, geometry, trial_limit: int | None = None):
    frame = joblib.load(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} must contain a pandas DataFrame.")
    if "choice_valid" in frame:
        frame = frame.loc[frame["choice_valid"]]
    if trial_limit is not None:
        frame = frame.iloc[:trial_limit]
    trials = [
        {
            "trial_id": int(getattr(row, "trial_uid", index + 1)),
            "node_values": row.node_values if hasattr(row, "node_values") else row.node_rewards,
            "fixation_seq": row.fixation_seq,
            "chosen_path": row.chosen_path,
            "optimal_path": row.optimal_path,
        }
        for index, row in enumerate(frame.itertuples(index=False))
    ]
    return prepare_trials(trials, geometry)


def _fit_one(task: tuple[Path, Path, int, dict, bool]) -> Path | None:
    data_path, result_path, seed, config, smoke_test = task
    geometry = make_geometry(float(config["task"]["scale"]))
    model = parse_model_config(config["model"])
    fit_mapping = dict(config["fit"])
    fit_mapping["seed"] = seed
    if smoke_test:
        fit_mapping["optimizer_options"] = {
            **fit_mapping["optimizer_options"],
            "population_size": 1,
            "de_maxiter": 0,
            "lbfgsb_maxiter": 1,
        }
    fit = parse_fit_config(fit_mapping, model, stage="exploration")
    batch = _load_batch(data_path, geometry, trial_limit=3 if smoke_test else None)
    result = fit_exploration(batch, geometry, model, fit)
    if smoke_test:
        return None

    payload = {
        "dataset": data_path.stem.removesuffix("_clean"),
        "fit_seed": seed,
        "config": config,
        "fit_result": asdict(result),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = result_path.with_name(f".{result_path.name}.tmp")
    try:
        joblib.dump(payload, temporary, compress=3)
        temporary.replace(result_path)
    finally:
        temporary.unlink(missing_ok=True)
    return result_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-seeds", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=min(100, os.cpu_count() or 1))
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    geometry = make_geometry(float(config["task"]["scale"]))
    model = parse_model_config(config["model"])
    parse_fit_config(config["fit"], model, stage="exploration")

    datasets = args.datasets[:1] if args.smoke_test else args.datasets
    seeds = [int(config["fit"]["seed"])] if args.smoke_test else [
        int(config["fit"]["seed"]) + index for index in range(args.n_seeds)
    ]
    tasks = []
    for dataset in datasets:
        data_path = args.data_dir / f"{dataset}.joblib"
        if not data_path.exists():
            parser.error(f"dataset not found: {data_path}")
        for seed in seeds:
            result_path = args.output_dir / dataset / f"{dataset}_seed-{seed}.joblib"
            if not args.skip_existing or not result_path.exists():
                tasks.append((data_path, result_path, seed, config, args.smoke_test))

    print(
        f"model={model.policy} biases={','.join(model.enabled_biases)} "
        f"datasets={len(datasets)} seeds={len(seeds)} pending={len(tasks)}",
        flush=True,
    )
    if args.dry_run:
        for task in tasks:
            print(task[1])
        return 0
    if not tasks:
        return 0

    workers = min(args.max_workers, len(tasks))
    if workers == 1:
        for completed, task in enumerate(tasks, 1):
            output = _fit_one(task)
            message = "smoke fit completed (not saved)" if output is None else f"saved {output}"
            print(f"[{completed}/{len(tasks)}] {message}", flush=True)
        return 0

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = {pool.submit(_fit_one, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), 1):
            output = future.result()
            message = "smoke fit completed (not saved)" if output is None else f"saved {output}"
            print(f"[{completed}/{len(tasks)}] {message}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
