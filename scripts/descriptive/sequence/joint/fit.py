#!/usr/bin/env python
"""Train/validate independent starts; never evaluate the held-out test sessions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import asdict, replace
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root), str(root / "src")]

import joblib
import numpy as np
import yaml
from uncertainty.categorical import fit_exploration, generate_lbfgsb_starts, parse_fit_config, run_model
from scripts.descriptive.sequence.common import load_subset
from scripts.descriptive.sequence.evaluation import fit_readout, metrics


def fit_one(task):
    configuration, split, seed, initial, output, smoke = task
    configuration = deepcopy(configuration)
    configuration["fit"]["seed"] = seed
    if smoke:
        configuration["fit"]["optimizer_options"]["lbfgsb_maxiter"] = 2
    train, geometry, model, train_frame = load_subset(configuration, split, "train", trial_limit=3 if smoke else None)
    validation, _, _, val_frame = load_subset(configuration, split, "validation", trial_limit=3 if smoke else None)
    fit = parse_fit_config(configuration["fit"], model)
    start = perf_counter()
    result = fit_exploration(train, geometry, model, fit, initial_values=initial)
    if not np.isfinite(result.objective_value) or result.score.prediction_count != int(train.lengths.sum()):
        raise ValueError("Invalid training score or prediction count")
    fit_seconds = perf_counter() - start
    params = result.params
    eval_model = model
    readout = None
    if not model.choice_model:
        run = run_model(train, geometry, model, params)
        readout = fit_readout(run, train, geometry)
        params = replace(params, choice_beta_value=float(readout.x[0]),
                         choice_beta_uncertainty=float(readout.x[1]))
        eval_model = replace(model, choice_model=True)
        del run
    eval_config = deepcopy(configuration)
    eval_config["model"]["choice_model"] = True
    training_metrics = metrics(run_model(train, geometry, eval_model, params), train, geometry,
                               train_frame.session_id.astype(str))
    validation_metrics = metrics(run_model(validation, geometry, eval_model, params), validation, geometry,
                                 val_frame.session_id.astype(str))
    if not np.isfinite(validation_metrics["selection_score"]):
        raise ValueError("Non-finite validation score")
    if abs(training_metrics["eye_nll"] - result.score.exploration_nll) > 1e-8:
        raise ValueError("Saved objective and train replay disagree")
    payload = {
        "schema_version": "categorical-sequence-v1", "dataset": split["dataset"],
        "fit_seed": seed, "config": configuration, "evaluation_config": eval_config,
        "split": split, "initial_values": initial, "initial_total": 200,
        "trial_ids": train.trial_ids, "chosen_paths": train.chosen_paths,
        "fit_result": {**asdict(result), "objective_value": result.objective_value},
        "evaluation_params": asdict(params), "train": training_metrics, "validation": validation_metrics,
        "readout": None if readout is None else {"success": bool(readout.success), "message": str(readout.message),
                                                 "nll": float(readout.fun), "params": readout.x},
        "fit_seconds": fit_seconds, "total_seconds": perf_counter() - start,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
    }
    if not smoke:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            joblib.dump(payload, temporary, compress=3)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return {"path": str(output), "seed": seed, "fit_seconds": fit_seconds,
            "peak_rss_gib": payload["peak_rss_gib"], "success": result.success,
            "train": training_metrics["selection_score"], "validation": validation_metrics["selection_score"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    parser.add_argument("--split-config", type=Path, default=root / "scripts/descriptive/sequence/configs/split.yaml")
    parser.add_argument("--output-dir", type=Path, default=root / "exploration/categorical_sequence/01_joint")
    parser.add_argument("--count", type=int, default=50, help="Prefix of the same precomputed 200-point LHS")
    parser.add_argument("--max-workers", type=int, default=100)
    parser.add_argument("--peak-rss-gib", type=float, default=0.8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.count <= 200 or args.max_workers < 1:
        parser.error("count must be 1..200 and max-workers positive")
    split = yaml.safe_load(args.split_config.read_text())
    by_config = []
    for path in args.configs:
        configuration = yaml.safe_load(path.read_text())
        data, geometry, model, frame = load_subset(configuration, split, "train", trial_limit=3 if args.smoke_test else None)
        fit = parse_fit_config(configuration["fit"], model)
        starts = generate_lbfgsb_starts(fit, 200)
        tasks = []
        for index in range(1 if args.smoke_test else args.count):
            seed = fit.seed + index
            output = args.output_dir / path.stem / "data" / split["dataset"] / f"{split['dataset']}_seed-{seed}.joblib"
            task = (configuration, split, seed, starts[index], output, args.smoke_test)
            if output.exists() and not args.smoke_test:
                old = joblib.load(output)
                expected = deepcopy(configuration)
                expected["fit"]["seed"] = seed
                if (old["config"] != expected or old["split"] != split or old["fit_seed"] != seed
                        or not np.array_equal(old["initial_values"], starts[index])
                        or not np.array_equal(old["trial_ids"], data.trial_ids)
                        or not np.array_equal(old["chosen_paths"], data.chosen_paths)):
                    raise ValueError(f"Resume mismatch: {output}")
                continue
            tasks.append(task)
        by_config.append(tasks)
        print(f"{path.stem}: train_trials={data.trial_count} predictions={data.lengths.sum()} "
              f"parameters={len(fit.free_parameters)} pending={len(tasks)}", flush=True)
    # Interleave configurations so one slow model does not delay all other models' first results.
    tasks = [group[index] for index in range(max(map(len, by_config), default=0))
             for group in by_config if index < len(group)]
    workers = min(args.max_workers, len(tasks))
    if args.dry_run:
        for task in tasks[:8]:
            print(task[4])
        print(f"pending={len(tasks)} workers={workers}; test not loaded")
        return 0
    if not tasks:
        return 0
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) / 2**20
    if 1.25 * args.peak_rss_gib * workers + 20 >= available:
        raise RuntimeError(f"Memory gate failed: workers={workers}, available={available:.2f} GiB")
    start = perf_counter()
    if workers == 1:
        for task in tasks:
            print(fit_one(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(fit_one, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                print(f"[{done}/{len(tasks)}] {future.result()}", flush=True)
    print(f"wall_seconds={perf_counter()-start:.3f}; test not evaluated", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
