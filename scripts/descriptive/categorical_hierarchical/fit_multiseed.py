#!/usr/bin/env python
"""Fit a YAML-configured hierarchical model with independent, paired fit seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from multiprocessing import get_context
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from uncertainty.task import make_geometry, prepare_trials
from uncertainty.categorical_hierarchical import (
    fit_exploration, generate_lbfgsb_starts, parse_model_config, parse_fit_config, prepare_data,
)
from uncertainty.categorical_hierarchical.fitting import _prepare_objective

DEFAULT_CONFIG = PROJECT_ROOT / "scripts/descriptive/categorical_hierarchical.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "exploration/categorical_hierarchical/data"
SCHEMA_VERSION = "categorical-hierarchical-exploration-v1"


def result_objective(payload: dict) -> float:
    result = payload["fit_result"]
    return (float(result["score"]["exploration_nll"]) + float(result["regularization_penalty"])
            + float(result["ranking_penalty"]))


def select_first_basin(results: list[dict]) -> list[dict]:
    """Use the first significant total-objective gap, not the largest later gap."""
    ordered = sorted((r for r in results if np.isfinite(result_objective(r))),
                     key=lambda r: (result_objective(r), r["fit_seed"]))
    if len(ordered) < 2:
        return ordered
    gaps = np.diff([result_objective(r) for r in ordered])
    median = np.median(gaps)
    threshold = max(2.0, median + 10 * 1.4826 * np.median(np.abs(gaps - median)))
    jumps = np.flatnonzero(gaps > threshold)
    return ordered[:int(jumps[0]) + 1] if jumps.size else ordered


def load_data(path: Path, geometry, model, trial_limit: int | None = None):
    """Read current processed fields; preserve trial IDs, fixation order and empty trials."""
    frame = joblib.load(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} must contain a processed DataFrame.")
    frame = frame.loc[frame["choice_valid"]]
    if trial_limit is not None:
        frame = frame.loc[frame["fixation_seq"].map(len) > 0].iloc[:trial_limit]
    trials = [{"trial_id": int(row.trial_uid), "node_values": row.node_values,
               "fixation_seq": row.fixation_seq, "chosen_path": row.chosen_path,
               "optimal_path": row.optimal_path} for row in frame.itertuples(index=False)]
    data = prepare_data(prepare_trials(trials, geometry), model)
    if not data.lengths.sum():
        raise ValueError(f"{path} contains no choice-valid exploration predictions.")
    return data


def validate_result(payload: dict, dataset: str, configuration: dict, data, seed: int,
                    initialization: dict | None = None) -> None:
    """Require the same model, fit settings and trial identity before reuse or analysis."""
    saved = payload.get("config", {})
    result = payload.get("fit_result", {})
    score = result.get("score", {})
    if (payload.get("schema_version") != SCHEMA_VERSION or payload.get("dataset") != dataset
            or payload.get("fit_seed") != seed or saved.get("task") != configuration["task"]
            or {"normalize_features": False, **saved.get("model", {})}
            != {"normalize_features": False, **configuration["model"]}
            or not np.array_equal(payload.get("trial_ids"), data.trial_ids)
            or score.get("prediction_count") != int(data.lengths.sum())
            or not np.isfinite(score.get("exploration_nll", np.nan))):
        raise ValueError(f"Result does not match model/data: {dataset}, seed={seed}.")
    model = parse_model_config(configuration["model"])
    expected = replace(parse_fit_config(configuration["fit"], model), seed=seed)
    if (parse_fit_config(saved["fit"], model) != expected
            or tuple(result.get("free_parameter_names", ())) != tuple(p.name for p in expected.free_parameters)
            or not np.isfinite(result_objective(payload))
            or not np.isclose(result.get("objective_value", np.nan), result_objective(payload), rtol=0, atol=1e-8)):
        raise ValueError(f"Result does not match fit settings/loss: {dataset}, seed={seed}.")
    if initialization is not None:
        metadata = {key: value for key, value in initialization.items() if key != "values"}
        if (payload.get("initialization") != metadata
                or not np.array_equal(result.get("initial_parameter_values"), initialization["values"])):
            raise ValueError(f"Result does not match LHS start: {dataset}, seed={seed}.")


def fit_one(task: tuple[Path, Path, int, dict, bool, dict | None]) -> Path | None:
    data_path, output_path, seed, configuration, smoke, initialization = task
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    settings = {**configuration["fit"], "seed": seed}
    configuration["model"].setdefault("normalize_features", False)
    if smoke:
        settings["optimizer_options"] = {**settings["optimizer_options"], "population_size": 1,
                                         "de_maxiter": 0, "lbfgsb_maxiter": 1}
    fit = parse_fit_config(settings, model)
    data = load_data(data_path, geometry, model, trial_limit=3 if smoke else None)
    if initialization is None:
        result = fit_exploration(data, geometry, model, fit)
    else:
        result = fit_exploration(data, geometry, model, fit, initial_values=initialization["values"])
    if (not np.isfinite(result.objective_value) or not np.isfinite(result.score.exploration_nll)
            or result.score.prediction_count != int(data.lengths.sum())):
        raise ValueError(f"Invalid fit result: {data_path.stem}, seed={seed}.")
    if smoke:
        return None
    payload = {
        "schema_version": SCHEMA_VERSION, "dataset": data_path.stem, "fit_seed": seed,
        "trial_ids": data.trial_ids, "parallel_mode": "outer_seed_numba_serial_trials",
        "fit_seconds": result.seconds, "config": {**configuration, "fit": settings},
        "fit_result": {**asdict(result), "objective_value": result.objective_value},
    }
    if initialization is not None:
        payload["initialization"] = {key: value for key, value in initialization.items() if key != "values"}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    try:
        joblib.dump(payload, temporary, compress=3)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", required=True, help="Processed dataset names without .joblib")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-seeds", type=int, default=1,
                        help="Independent fits; in lbfgsb mode, total number of paired LHS starts")
    parser.add_argument("--max-workers", type=int, default=min(100, os.cpu_count() or 1))
    parser.add_argument("--rank-lambda", type=float, help="Override the YAML ranking-loss coefficient")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true", help="Report tasks only; no fitting, JIT warmup or output writes")
    parser.add_argument("--smoke-test", action="store_true", help="Short fit on at most three nonempty trials and one seed; never save")
    args = parser.parse_args(argv)
    if args.n_seeds < 1 or args.max_workers < 1:
        parser.error("--n-seeds and --max-workers must be positive")
    with args.config.open(encoding="utf-8") as stream:
        configuration = yaml.safe_load(stream)
    if set(configuration) != {"task", "model", "fit"}:
        parser.error("configuration must contain task, model and fit sections")
    if args.rank_lambda is not None:
        configuration["fit"].setdefault("regularization", {})["rank_lambda"] = args.rank_lambda
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    fit = parse_fit_config(configuration["fit"], model)
    seeds = [fit.seed] if args.smoke_test else list(range(fit.seed, fit.seed + args.n_seeds))
    if seeds[-1] >= 2 ** 32:
        parser.error("seed range must remain below 2**32")
    initializations = [None] * len(seeds)
    if fit.optimizer == "lbfgsb":
        starts = generate_lbfgsb_starts(fit, args.n_seeds)
        initializations = [
            {"method": "paired_lhs_v1", "seed": fit.seed, "count": args.n_seeds,
             "start_id": index, "kind": "small" if index % 2 == 0 else "full", "values": starts[index]}
            for index in range(len(seeds))
        ]
    tasks = []
    for dataset in dict.fromkeys(args.datasets):
        data_path = args.data_dir / f"{dataset}.joblib"
        data = load_data(data_path, geometry, model, trial_limit=3 if args.smoke_test else None)
        print(f"{dataset}: trials={data.trial_count} predictions={data.lengths.sum()} "
              f"free_parameters={len(fit.free_parameters)}", flush=True)
        for seed, initialization in zip(seeds, initializations):
            output = args.output_dir / dataset / f"{dataset}_seed-{seed}.joblib"
            if args.skip_existing and output.exists() and not args.smoke_test:
                try:
                    validate_result(joblib.load(output), dataset, configuration, data, seed, initialization)
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"Existing result does not match: {output}. "
                                     "Use another --output-dir or --no-skip-existing.") from error
                continue
            tasks.append((data_path, output, seed, configuration, args.smoke_test, initialization))
    workers = min(args.max_workers, len(tasks))
    print(f"hierarchical optimizer={fit.optimizer} gamma_lambda={fit.gamma_lambda:g} "
          f"rank_lambda={fit.rank_lambda:g} seeds={len(seeds)} pending={len(tasks)} workers={workers}", flush=True)
    if args.dry_run:
        for task in tasks:
            start_label = (f" start={task[5]['start_id']} kind={task[5]['kind']}" if task[5] else "")
            print(f"{task[1]}" + start_label + (" (smoke: not saved)" if args.smoke_test else ""))
        return 0
    if not tasks:
        return 0
    if workers == 1:
        for completed, task in enumerate(tasks, 1):
            output = fit_one(task)
            print(f"[{completed}/{len(tasks)}] " + (f"saved {output}" if output else "smoke completed; not saved"), flush=True)
        return 0
    # Compile the replay, feature cache and gradient variants before workers start.
    small = load_data(tasks[0][0], geometry, model, trial_limit=3)
    warm, _ = _prepare_objective(small, geometry, model, fit)
    midpoint = np.array([(p.lower + p.upper) / 2 for p in fit.free_parameters])
    warm(midpoint, True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(fit_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            output = future.result()
            print(f"[{completed}/{len(tasks)}] " + (f"saved {output}" if output else "smoke completed; not saved"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
