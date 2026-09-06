#!/usr/bin/env python
"""Fit fixed gamma values on Xixi_mask_8_mask-20 in one global seed pool.

Use --dry-run to inspect tasks. This entry point never imports plotting code
or replays trajectories. Existing matching fits are skipped automatically.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

# Set Numba/BLAS/OpenMP thread limits before numerical imports.
from scripts.descriptive.categorical.fit_multiseed import fit_one, load_data

import joblib
import numpy as np
import yaml

from uncertainty.categorical import (
    CategoricalParams, decode_parameters, parse_fit_config, parse_model_config,
)
from uncertainty.task import make_geometry


def build_tasks(configuration: dict, gammas: list[float], seeds: list[int],
                data_path: Path, output: Path) -> list[tuple]:
    """Interleave gamma values within each seed in a single global task list."""
    configs = {}
    for gamma in gammas:
        config = deepcopy(configuration)
        config["fit"]["parameters"]["gamma"] = {"fixed": gamma}
        parse_fit_config(config["fit"], parse_model_config(config["model"]))
        configs[gamma] = config
    return [
        (data_path, output / "data" / f"gamma-{gamma:g}" / data_path.stem
         / f"{data_path.stem}_seed-{seed}.joblib", seed, configs[gamma], False)
        for seed in seeds for gamma in gammas
    ]


def read_result(task: tuple, data, model) -> dict:
    """Check saved configuration, IDs and parameters without replaying a fit."""
    data_path, path, seed, config, _ = task
    payload = joblib.load(path)
    expected = {**config, "fit": {**config["fit"], "seed": seed}}
    result = payload.get("fit_result", {})
    score = result.get("score", {})
    fit = parse_fit_config(expected["fit"], model)
    if (payload.get("schema_version") != "categorical-exploration-v3-uniform"
            or payload.get("dataset") != data_path.stem
            or payload.get("config") != expected or payload.get("fit_seed") != seed
            or not np.array_equal(payload.get("trial_ids"), data.trial_ids)
            or not np.isfinite(score.get("exploration_nll", np.nan))
            or score.get("prediction_count") != int(data.lengths.sum())
            or result.get("seed") != seed
            or result.get("fixed_parameters") != dict(fit.fixed_parameters)
            or tuple(result.get("free_parameter_names", ())) != tuple(p.name for p in fit.free_parameters)):
        raise ValueError(f"Result does not match this experiment: {path}. Use a different --output-dir.")
    values = np.asarray(result["free_parameter_values"])
    saved_params = dict(result["params"])
    if saved_params.get("beta_class") is not None:
        saved_params["beta_class"] = tuple(saved_params["beta_class"])
    if (any(v < p.lower or v > p.upper for v, p in zip(values, fit.free_parameters))
            or asdict(decode_parameters(values, model, fit)) != asdict(CategoricalParams(**saved_params))):
        raise ValueError(f"Result parameters do not match their optimizer vector: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/descriptive/categorical_gamma_profile.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration/categorical_gamma_profile")
    parser.add_argument("--gammas", nargs="+", type=float, default=[.2, 1, 3, 5, 10, 20, 40, 70, 100])
    parser.add_argument("--n-seeds", type=int, default=100)
    parser.add_argument("--max-workers", type=int, default=220)
    parser.add_argument("--dry-run", action="store_true", help="Validate and list tasks without fitting or saving")
    args = parser.parse_args(argv)
    if args.n_seeds < 1 or args.max_workers < 1:
        parser.error("n-seeds and max-workers must be positive")
    if any(not np.isfinite(g) or g <= 0 for g in args.gammas) or len(set(args.gammas)) != len(args.gammas):
        parser.error("gammas must be unique, finite and positive")
    gammas = sorted(args.gammas)
    if len({f"{g:g}" for g in gammas}) != len(gammas):
        parser.error("gamma directory names collide; use distinct gamma values")
    configuration = yaml.safe_load(args.config.read_text())
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    fit = parse_fit_config(configuration["fit"], model)
    if fit.gamma_lambda != 0 or fit.rank_lambda != 0:
        parser.error("Gamma profile requires gamma_lambda=0 and rank_lambda=0; use categorical_gamma_profile.yaml.")
    data_path = args.data_dir / "Xixi_mask_8_mask-20.joblib"
    data = load_data(data_path, geometry, model)
    seed_start = int(configuration["fit"]["seed"])
    seeds = list(range(seed_start, seed_start + args.n_seeds))
    tasks = build_tasks(configuration, gammas, seeds, data_path, args.output_dir)
    pending = []
    for task in tasks:
        if task[1].exists():
            read_result(task, data, model)
        else:
            pending.append(task)
    print(f"Xixi_mask_8_mask-20: trials={data.trial_count}, predictions={int(data.lengths.sum())}")
    print(f"gammas={gammas}, seeds={seeds[0]}..{seeds[-1]}, total={len(tasks)}, "
          f"pending={len(pending)}, workers={min(args.max_workers, len(pending))}", flush=True)
    if args.dry_run:
        for task in pending:
            print(task[1])
        return 0
    if pending:
        workers = min(args.max_workers, len(pending))
        if workers == 1:
            for index, task in enumerate(pending, 1):
                print(f"[{index}/{len(pending)}] saved {fit_one(task)}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                futures = [pool.submit(fit_one, task) for task in pending]
                for index, future in enumerate(as_completed(futures), 1):
                    print(f"[{index}/{len(pending)}] saved {future.result()}", flush=True)
    for task in tasks:
        read_result(task, data, model)
    print(f"Completed {len(tasks)}/{len(tasks)} matching fit files. Run plot_gamma_profile.py separately for analysis.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
