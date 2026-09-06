#!/usr/bin/env python
"""Fit ranking weights in one seed pool; add at most one batch per weight.

Each weight starts with 100 paired seeds. If fewer than 20 belong to the first
objective basin, add another 100, then stop even if the target is not reached.
This script never imports plotting code or saves replay trajectories.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

# Thread limits are set here before NumPy/Numba imports, including spawned workers.
from scripts.descriptive.categorical.fit_multiseed import (
    DEFAULT_CONFIG, fit_one, load_data, result_objective, select_first_basin,
)

import joblib
import numpy as np
import yaml

from uncertainty.categorical import parse_fit_config, parse_model_config
from uncertainty.task import make_geometry

DEFAULT_WEIGHTS = (.1, .3, .5, .7, 1.)
DEFAULT_OUTPUT = ROOT / "exploration/categorical_rank_sweep"


def weight_config(configuration: dict, weight: float) -> dict:
    config = deepcopy(configuration)
    config["fit"].setdefault("regularization", {})["rank_lambda"] = weight
    return config


def required_count(records: dict[int, dict], seed_start: int, batch_size: int,
                   min_effective: int) -> int:
    """Decide the second batch from the COMPLETE first batch, not partial fits."""
    seeds = range(seed_start, seed_start + batch_size)
    if any(seed not in records for seed in seeds):
        return batch_size
    first = [records[seed] for seed in seeds]
    has_second_batch = any(seed >= seed_start + batch_size for seed in records)
    extend = len(select_first_basin(first)) < min_effective or has_second_batch
    return batch_size * (2 if extend else 1)


def build_tasks(configs: dict[float, dict], counts: dict[float, int], seed_start: int,
                data_path: Path, output: Path, records: dict[float, dict]) -> list[tuple]:
    return [(data_path, output / "data" / f"rank-{weight:g}" / data_path.stem
             / f"{data_path.stem}_seed-{seed}.joblib", seed, configs[weight], False)
            for seed in range(seed_start, seed_start + max(counts.values()))
            for weight in configs
            if seed < seed_start + counts[weight] and seed not in records[weight]]


def read_result(path: Path, configuration: dict, data, model, dataset: str) -> dict:
    """Validate result identity and loss decomposition without replaying beliefs."""
    payload = joblib.load(path)
    seed = int(payload["fit_seed"])
    saved = payload["config"]
    expected = replace(parse_fit_config(configuration["fit"], model), seed=seed)
    result = payload["fit_result"]
    score = result["score"]
    if (payload.get("schema_version") != "categorical-exploration-v3-uniform"
            or payload["dataset"] != dataset or path.name != f"{dataset}_seed-{seed}.joblib"
            or saved["task"] != configuration["task"] or saved["model"] != configuration["model"]
            or parse_fit_config(saved["fit"], model) != expected
            or not np.array_equal(payload["trial_ids"], data.trial_ids)
            or score["prediction_count"] != int(data.lengths.sum())
            or not np.isfinite(score["exploration_nll"]) or not np.isfinite(result_objective(payload))):
        raise ValueError(f"Result does not match the rank experiment: {path}")
    gamma_penalty = score["prediction_count"] * expected.gamma_lambda * result["params"]["gamma"]
    rank_penalty = 0.
    if expected.rank_lambda > 0:
        rank_loss = score.get("ranking_loss")
        if rank_loss is None or not np.isfinite(rank_loss) or rank_loss < 0:
            raise ValueError(f"Missing or invalid ranking loss: {path}")
        rank_penalty = expected.rank_lambda * rank_loss
    if (abs(result.get("regularization_penalty", 0.) - gamma_penalty) > 1e-8
            or abs(result.get("ranking_penalty", 0.) - rank_penalty) > 1e-8
            or not np.isfinite(result.get("objective_value", np.nan))
            or abs(result["objective_value"] - result_objective(payload)) > 1e-8):
        raise ValueError(f"Saved loss components do not agree: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rank-lambdas", type=float, nargs="+", default=list(DEFAULT_WEIGHTS))
    parser.add_argument("--seed-batch-size", type=int, default=100)
    parser.add_argument("--min-effective", type=int, default=20)
    parser.add_argument("--max-workers", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true", help="Inspect pending first-batch tasks; never fit or write")
    args = parser.parse_args(argv)
    weights = sorted(args.rank_lambdas)
    if (not weights or any(not np.isfinite(w) or w <= 0 for w in weights)
            or len({f"{w:g}" for w in weights}) != len(weights)):
        parser.error("rank-lambdas must be positive, finite, and have distinct directory names")
    if not 1 <= args.min_effective <= args.seed_batch_size or args.max_workers < 1:
        parser.error("Require 1 <= min-effective <= seed-batch-size and max-workers >= 1")
    configuration = yaml.safe_load(args.config.read_text())
    model = parse_model_config(configuration["model"])
    geometry = make_geometry(float(configuration["task"]["scale"]))
    data_path = args.data_dir / f"{args.dataset}.joblib"
    data = load_data(data_path, geometry, model)
    seed_start = int(configuration["fit"]["seed"])
    configs = {weight: weight_config(configuration, weight) for weight in weights}
    records = {weight: {} for weight in weights}
    for weight in weights:
        parse_fit_config(configs[weight]["fit"], model)
        directory = args.output_dir / "data" / f"rank-{weight:g}" / args.dataset
        for path in sorted(directory.glob("*.joblib")):
            result = read_result(path, configs[weight], data, model, args.dataset)
            seed = result["fit_seed"]
            if not seed_start <= seed < seed_start + 2 * args.seed_batch_size:
                raise ValueError(f"Seed outside this experiment's two batches: {path}")
            records[weight][seed] = result
    print(f"{args.dataset}: trials={data.trial_count}, predictions={int(data.lengths.sum())}; "
          f"weights={weights}; first batch={args.seed_batch_size}, effective target={args.min_effective}, "
          f"maximum per weight={2 * args.seed_batch_size}", flush=True)
    counts = {weight: (required_count(records[weight], seed_start, args.seed_batch_size, args.min_effective)
                      if args.dry_run else args.seed_batch_size) for weight in weights}
    for batch in (1, 2):
        tasks = build_tasks(configs, counts, seed_start, data_path, args.output_dir, records)
        print(f"Batch {batch}: pending={len(tasks)}, workers={min(args.max_workers, len(tasks))}", flush=True)
        if args.dry_run:
            for task in tasks:
                print(task[1])
            print("Second batch is conditional on the complete first-batch basin; no work started.")
            return 0
        if tasks:
            workers = min(args.max_workers, len(tasks))
            if workers == 1:
                for index, task in enumerate(tasks, 1):
                    path = fit_one(task)
                    weight = task[3]["fit"]["regularization"]["rank_lambda"]
                    records[weight][task[2]] = read_result(path, configs[weight], data, model, args.dataset)
                    print(f"[{index}/{len(tasks)}] saved {path}", flush=True)
            else:
                with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                    futures = {pool.submit(fit_one, task): task for task in tasks}
                    for index, future in enumerate(as_completed(futures), 1):
                        task = futures[future]
                        path = future.result()
                        weight = task[3]["fit"]["regularization"]["rank_lambda"]
                        records[weight][task[2]] = read_result(path, configs[weight], data, model, args.dataset)
                        print(f"[{index}/{len(tasks)}] saved {path}", flush=True)
        counts = {weight: required_count(records[weight], seed_start, args.seed_batch_size, args.min_effective)
                  for weight in weights}
        for weight in weights:
            selected = select_first_basin(list(records[weight].values()))
            print(f"rank={weight:g}: effective={len(selected)}/{len(records[weight])}; "
                  f"required total={counts[weight]}", flush=True)
    for weight in weights:
        effective = len(select_first_basin(list(records[weight].values())))
        if effective < args.min_effective:
            print(f"rank={weight:g}: effective target NOT reached ({effective}/{args.min_effective}); "
                  "two-batch limit reached, no third batch.", flush=True)
    print("Fitting complete. Run plot_rank_sweep.py separately; no figures were generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
