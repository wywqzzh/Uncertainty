#!/usr/bin/env python
"""Fit categorical exploration with local, linear or mlp readouts across seeds.

Set model.readout in YAML (default: local); mlp uses readout_hidden_size=16 by
default. Linear and mlp require an explicit independent --output-dir.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import joblib
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.categorical import (  # noqa: E402
    decode_parameters,
    fit_exploration,
    generate_lbfgsb_starts,
    parse_fit_config,
    parse_model_config,
    prepare_data,
    score_model,
)
from uncertainty.task import make_geometry, prepare_trials  # noqa: E402
from uncertainty.categorical.path_information import information_batch_kernel  # noqa: E402
from uncertainty.categorical.switch_calibration import estimate_switch_parameters  # noqa: E402


DEFAULT_CONFIG = PROJECT_ROOT / "scripts" / "descriptive" / "categorical_entropy_static_raw.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "exploration" / "categorical_static_raw_eye" / "data"


def model_settings(mapping: dict) -> dict:
    """Canonical defaults used when comparing old and new saved configurations."""
    return {"path_information": False, "normalize_features": False, "path_choice_gain": False,
            "readout": "local", "readout_hidden_size": 16, **mapping}


def result_objective(payload: dict) -> float:
    """Read the complete fitting objective, including optional training penalties."""
    fit = payload["fit_result"]
    return (
        float(fit["score"]["exploration_nll"])
        + float(fit.get("regularization_penalty", 0.0))
        + float(fit.get("accuracy_penalty", 0.0))
        + float(fit.get("choice_penalty", 0.0))
    )


def select_first_basin(results: list[dict]) -> list[dict]:
    """Keep finite fits before the first significant objective jump."""
    ordered = sorted((r for r in results if np.isfinite(result_objective(r))), key=result_objective)
    if len(ordered) < 2:
        return ordered
    gaps = np.diff([result_objective(r) for r in ordered])
    median = float(np.median(gaps))
    threshold = max(2.0, median + 10.0 * 1.4826 * np.median(np.abs(gaps - median)))
    jumps = np.flatnonzero(gaps > threshold)
    return ordered[: int(jumps[0]) + 1] if jumps.size else ordered


def load_data(path: Path, geometry, model, trial_limit: int | None = None):
    """Load one processed dataframe and prepare categorical arrays."""
    frame = joblib.load(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} must contain a pandas DataFrame.")
    frame = frame.loc[frame["choice_valid"]]
    if trial_limit is not None:
        frame = frame.loc[frame["fixation_seq"].map(len) > 0].iloc[:trial_limit]
    trials = []
    for row in frame.itertuples(index=False):
        trials.append(
            {
                "trial_id": int(row.trial_uid),
                "node_values": row.node_values,
                "fixation_seq": row.fixation_seq,
                "chosen_path": row.chosen_path,
                "optimal_path": row.optimal_path,
            }
        )
    data = prepare_data(prepare_trials(trials, geometry), model)
    if not data.lengths.sum():
        raise ValueError(f"{path} has no choice-valid exploration predictions.")
    return data


def dataset_path(data_dir: Path, name: str) -> Path:
    path = data_dir / f"{name}.joblib"
    if path.exists():
        return path
    matches = sorted(data_dir.glob(f"*/{name}.joblib"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(path)
    raise ValueError(f"dataset name is ambiguous under {data_dir}: {name}")


def normalize_saved_result(payload: dict) -> dict:
    """Drop inactive legacy fields in memory; never reinterpret retired models."""
    if "model" not in payload.get("config", {}):
        raise ValueError("Existing result does not match the model schema: missing config.model")
    model = payload["config"]["model"]
    for name, default in (("separate_first_biases", False), ("class_mode", "fixed"),
                          ("class_probabilities", None), ("path_attention", False),
                          ("duration_observation", False)):
        value = model.get(name, default)
        matches = value is None if default is None else value == default
        if not matches:
            raise ValueError(f"Result uses retired setting: {name}")
        model.pop(name, None)
    retired = {"vertical", "relative_vertical", "relative_horizontal"}
    biases = model.get("enabled_biases", ())
    if isinstance(biases, str):
        biases = [name.strip() for name in biases.split(",")]
    if retired.intersection(biases):
        raise ValueError("Result uses retired directional biases")
    values = payload["fit_result"]["params"]
    for name in tuple(values):
        if name.startswith("beta_first_") or name in (
                "beta_vertical", "beta_relative_vertical", "beta_relative_horizontal", "beta_class_time",
                "attention_retention", "attention_bias", "choice_attention_bias", "observation_tau_ms"):
            if values[name] is not None:
                raise ValueError(f"Result uses retired parameter: {name}")
            del values[name]
    return payload


def fit_one(task: tuple[Path, Path, int, dict, bool, dict | None], *, ga_workers: int = 1) -> Path | None:
    """Run one dataset and fit-seed task; smoke fits are never saved."""
    data_path, output_path, seed, configuration, smoke_test, initialization = task
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    configuration["model"].setdefault("normalize_features", False)
    fit_mapping = dict(configuration["fit"])
    fit_mapping["seed"] = seed
    if smoke_test:
        smoke_options = ({"ga_population_size": 8, "ga_max_generations": 2}
                         if str(fit_mapping["optimizer"]).lower() == "ga" else
                         {"population_size": 1, "de_maxiter": 0, "lbfgsb_maxiter": 1})
        fit_mapping["optimizer_options"] = {
            **fit_mapping["optimizer_options"],
            **smoke_options,
        }
    fit = parse_fit_config(fit_mapping, model)
    data = load_data(data_path, geometry, model, trial_limit=3 if smoke_test else None)
    started = perf_counter()
    if fit.optimizer == "ga" and ga_workers > 1:
        generations = fit.optimizer_options["ga_max_generations"]
        def progress(generation, objective):
            if generation == 1 or generation % 25 == 0 or generation == generations:
                print(f"GA {data_path.stem} seed={seed} generation={generation}/{generations} "
                      f"objective={objective:.6f} elapsed_s={perf_counter()-started:.1f}", flush=True)
        result = fit_exploration(data, geometry, model, fit, ga_workers=ga_workers, ga_progress=progress)
    elif initialization is None:
        result = fit_exploration(data, geometry, model, fit)
    else:
        result = fit_exploration(data, geometry, model, fit, initial_values=initialization["values"])
    fit_seconds = perf_counter() - started
    if (
        not np.isfinite(result.objective_value)
        or not np.isfinite(result.score.exploration_nll)
        or result.score.prediction_count != int(data.lengths.sum())
    ):
        raise ValueError(f"Invalid fit score for {data_path.stem}, seed={seed}")
    if smoke_test:
        return None

    payload = {
        "schema_version": "categorical-exploration-v4-accuracy",
        "dataset": data_path.stem,
        "fit_seed": seed,
        "trial_ids": data.trial_ids,
        "parallel_mode": "ga_population" if ga_workers > 1 else "outer_seed_trial_batch",
        "path_information_backend": information_batch_kernel()[1] if model.path_information else None,
        "fit_seconds": fit_seconds,
        "config": {**{key: value for key, value in configuration.items()
                      if key != "switch_calibration"},
                   "fit": fit_mapping},
        "fit_result": {**asdict(result), "objective_value": result.objective_value},
    }
    if fit.optimizer == "ga":
        payload["ga_workers"] = ga_workers
    if model.path_choice_gain:
        payload["chosen_paths"] = data.chosen_paths
    if initialization is not None:
        payload["initialization"] = {key: value for key, value in initialization.items() if key != "values"}
    if "switch_calibration" in configuration:
        payload["switch_calibration"] = configuration["switch_calibration"]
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
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="YAML with model.readout=local (default), linear or mlp")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Processed dataset names without .joblib (no automatic grouping)",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path,
                        help="Output data root; required for linear/mlp readouts to keep experiments independent")
    parser.add_argument("--n-seeds", type=int, default=1,
                        help="Independent fits; in lbfgsb mode, total number of independent LHS starts")
    parser.add_argument("--max-workers", type=int, default=min(100, os.cpu_count() or 1))
    parser.add_argument("--ga-workers", type=int, default=1,
                        help="GA population processes; when >1, independent fits run sequentially")
    parser.add_argument("--accuracy-lambda", type=float,
                        help="Override fit.regularization.accuracy_lambda from the YAML config.")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--calibrate-switch", action="store_true",
                        help="Estimate exponential switch center/tau once per dataset before fitting.")
    args = parser.parse_args(argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be at least one")
    if args.max_workers < 1:
        parser.error("--max-workers must be at least one")
    if args.ga_workers < 1:
        parser.error("--ga-workers must be at least one")

    with args.config.open(encoding="utf-8") as stream:
        configuration = yaml.safe_load(stream)
    if not isinstance(configuration, dict) or set(configuration) != {"task", "model", "fit"}:
        parser.error("configuration must contain exactly task, model, and fit sections")
    if args.accuracy_lambda is not None:
        if not np.isfinite(args.accuracy_lambda) or args.accuracy_lambda < 0:
            parser.error("--accuracy-lambda must be finite and nonnegative")
        configuration["fit"].setdefault("regularization", {})["accuracy_lambda"] = args.accuracy_lambda
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    if args.calibrate_switch and (model.switch_mode != "exponential" or "switch" not in model.enabled_biases):
        parser.error("--calibrate-switch requires an enabled exponential switch bias.")
    fit = parse_fit_config(configuration["fit"], model)
    if fit.optimizer == "ga" and args.output_dir is None:
        parser.error("optimizer='ga' requires an explicit --output-dir")
    if model.path_choice_gain and args.output_dir is None:
        parser.error("path_choice_gain requires an explicit independent --output-dir")
    if model.readout != "local" and args.output_dir is None:
        parser.error("nonlocal readout requires an explicit independent --output-dir")
    if args.ga_workers > 1 and fit.optimizer != "ga":
        parser.error("--ga-workers is only supported for optimizer='ga'")
    output_dir = args.output_dir or DEFAULT_OUTPUT

    datasets = list(dict.fromkeys(args.datasets))
    base_seed = int(configuration["fit"]["seed"])
    seeds = [base_seed] if args.smoke_test else [base_seed + index for index in range(args.n_seeds)]
    initializations = [None] * len(seeds)
    if fit.optimizer == "lbfgsb":
        starts = generate_lbfgsb_starts(fit, args.n_seeds)
        initializations = [
            {"method": "lhs_v1", "seed": fit.seed, "count": args.n_seeds,
             "start_id": index, "values": starts[index]}
            for index in range(len(seeds))
        ]
    tasks = []
    for name in datasets:
        data_path = dataset_path(args.data_dir, name)
        if not data_path.exists():
            parser.error(f"dataset not found: {data_path}")
        data = load_data(data_path, geometry, model,
                         trial_limit=3 if args.smoke_test and not args.calibrate_switch else None)
        task_configuration = {**configuration, "model": dict(configuration["model"])}
        if args.calibrate_switch:
            calibration = estimate_switch_parameters(data.fixations, data.lengths, geometry.side)
            task_configuration["switch_calibration"] = calibration
            task_configuration["model"].update(
                switch_center=calibration["center"], switch_tau=calibration["tau"])
            model = parse_model_config(task_configuration["model"])
            print(f"{name}: calibrated switch center={model.switch_center:.8g} "
                  f"tau={model.switch_tau:.8g}; completed runs={calibration['completed_runs']}", flush=True)
        model = parse_model_config(task_configuration["model"])
        predictions = int(data.lengths.sum())
        print(
            f"{name}: trials={len(data.lengths)} predictions={predictions} "
            f"free_parameters={len(fit.free_parameters)}",
            flush=True,
        )
        for seed, initialization in zip(seeds, initializations):
            output_path = output_dir / name / f"{name}_seed-{seed}.joblib"
            if args.skip_existing and output_path.exists() and not args.smoke_test:
                saved = normalize_saved_result(joblib.load(output_path))
                saved_config = saved.get("config", {})
                score = saved.get("fit_result", {}).get("score", {})
                if (
                    saved.get("schema_version") != "categorical-exploration-v4-accuracy"
                    or saved.get("dataset") != name
                    or saved_config.get("task") != configuration["task"]
                    or model_settings(saved_config.get("model", {}))
                    != model_settings(task_configuration["model"])
                    or saved.get("switch_calibration") != task_configuration.get("switch_calibration")
                    or parse_fit_config(saved_config.get("fit", {}), model) != replace(fit, seed=seed)
                    or saved.get("fit_seed") != seed
                    or not np.array_equal(saved.get("trial_ids"), data.trial_ids)
                    or (model.path_choice_gain and not np.array_equal(saved.get("chosen_paths"), data.chosen_paths))
                    or not np.isfinite(score.get("exploration_nll", np.nan))
                    or score.get("prediction_count") != predictions
                ):
                    raise ValueError(
                        f"Existing result does not match this task: {output_path}. "
                        "Choose another --output-dir or use --no-skip-existing."
                    )
                if initialization is not None:
                    metadata = {key: value for key, value in initialization.items() if key != "values"}
                    if (saved.get("initialization") != metadata or not np.array_equal(
                            saved["fit_result"].get("initial_parameter_values"), initialization["values"])):
                        raise ValueError(f"Existing result does not match LHS start: {output_path}. "
                                         "Use another --output-dir or --no-skip-existing.")
                continue
            tasks.append((data_path, output_path, seed, task_configuration, args.smoke_test, initialization))

    workers = min(1 if args.ga_workers > 1 else args.max_workers, len(tasks))
    print(
        f"categorical-direct readout={model.readout} optimizer={fit.optimizer} biases={','.join(model.enabled_biases)} "
        f"gamma_lambda={fit.gamma_lambda:g} accuracy_lambda={fit.accuracy_lambda:g} "
        f"accuracy_tau={fit.accuracy_tau:g} "
        f"datasets={len(datasets)} seeds={len(seeds)} pending={len(tasks)} "
        f"workers={workers} ga_workers={args.ga_workers}",
        flush=True,
    )
    if args.dry_run:
        for task in tasks:
            start_label = f" start={task[5]['start_id']}" if task[5] else ""
            print(f"{task[1]}" + start_label)
        return 0
    if not tasks:
        return 0

    if model.path_information:
        _, backend = information_batch_kernel()
        print(f"path_information_backend={backend}; worker_threads=1", flush=True)

    if workers == 1:
        for completed, task in enumerate(tasks, 1):
            output = fit_one(task, ga_workers=args.ga_workers) if args.ga_workers > 1 else fit_one(task)
            message = "smoke fit completed (not saved)" if output is None else f"saved {output}"
            print(f"[{completed}/{len(tasks)}] {message}", flush=True)
        return 0

    # Populate the shared Numba cache before spawned workers compile the same loop.
    warm_values = np.array([(parameter.lower + parameter.upper) / 2 for parameter in fit.free_parameters])
    score_model(
        data, geometry, model, decode_parameters(warm_values, model, fit),
        include_accuracy=fit.accuracy_lambda > 0,
        accuracy_tau=fit.accuracy_tau,
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(fit_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), 1):
            output = future.result()
            message = "smoke fit completed (not saved)" if output is None else f"saved {output}"
            print(f"[{completed}/{len(tasks)}] {message}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
