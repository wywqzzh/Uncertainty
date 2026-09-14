#!/usr/bin/env python
"""Joint belief/readout training; train/validation only, one checkpoint per seed."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import numpy as np
import torch
import yaml

from uncertainty.differentiable import TrialTensors
from scripts.descriptive.differentiable.common import (
    SCHEMA, build_model, evaluate, load_result, load_subset, observation_parameters, save_result)


HISTORY_METRICS = (
    "objective", "selection_score", "eye_nll_mean", "choice_nll_mean",
    "eye_top1", "eye_top2", "choice_top1", "choice_top2",
)


def train_epoch(model, optimizer, values, train_mean_length, training, rng):
    model.train()
    order = rng.permutation(len(values.lengths))
    gradient_norms = []
    belief_gradients = []
    for start in range(0, len(order), training["batch_size"]):
        index = torch.as_tensor(order[start:start + training["batch_size"]], device=values.lengths.device)
        batch = values.select(index)
        optimizer.zero_grad(set_to_none=True)
        eyes, choices, _ = model(batch.value_indices, batch.fixations, batch.lengths)
        loss = model.loss(eyes, choices, batch.fixations, batch.lengths, batch.choices, train_mean_length)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite joint training loss.")
        loss.backward()
        belief_gradients.append(torch.stack((model.belief.q_near.grad,
                                             model.belief.a_far.grad,
                                             model.belief.log_gamma.grad)).detach().abs())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"], error_if_nonfinite=True)
        gradient_norms.append(norm.detach())
        optimizer.step()
        model.belief.project_parameters_()
    norms = torch.stack(gradient_norms)
    gradients = torch.stack(belief_gradients).mean(0).cpu().tolist()
    return dict(gradient_norm_mean=float(norms.mean()), gradient_norm_max=float(norms.max()),
                gradient_clip_fraction=float((norms > training["gradient_clip"]).double().mean()),
                q_near_gradient_mean=gradients[0], a_far_gradient_mean=gradients[1],
                log_gamma_gradient_mean=gradients[2])


def fit_one(config, seed, cache_path, output_dir, device="cpu", smoke=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prepared = joblib.load(cache_path, mmap_mode="r")
    values = {}
    levels = config["model"]["belief"]["value_levels"]
    for subset, part in prepared.items():
        batch = TrialTensors.from_trials(part["trials"], part["geometry"], levels)
        values[subset] = batch.to(device)
    mean_length = float(prepared["train"]["trials"].lengths.mean())
    model = build_model(config, prepared["train"]["geometry"]).to(device)
    training = config["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    history = []
    best_score = meaningful_score = np.inf
    stale = 0
    start = perf_counter()
    for epoch in range(1, training["max_epochs"] + 1):
        gradient_stats = train_epoch(model, optimizer, values["train"], mean_length, training, rng)
        summaries = {}
        for subset, part in prepared.items():
            summaries[subset] = evaluate(model, values[subset], part, mean_length, training["batch_size"])
        score = summaries["validation"]["selection_score"]
        if not np.isfinite(score):
            raise ValueError(f"Non-finite validation score: seed {seed}, epoch {epoch}")
        row = {"epoch": epoch}
        row.update(gradient_stats)
        row.update(observation_parameters(model))
        for subset, metrics in summaries.items():
            for key in HISTORY_METRICS:
                row[f"{subset}_{key}"] = metrics[key]
        history.append(row)
        if score < best_score:
            best_score = score
            state = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
            best_epoch, best = epoch, summaries
        significant = not np.isfinite(meaningful_score)
        if not significant:
            threshold = meaningful_score - abs(meaningful_score) * training["relative_improvement"]
            significant = score < threshold
        if significant:
            meaningful_score, stale = score, 0
        else:
            stale += 1
        if stale >= training["patience"]:
            break
        if epoch % 100 == 0:
            elapsed = perf_counter() - start
            print(f"{config['model']['readout']} seed={seed} epoch={epoch} "
                  f"best_validation={best_score:.6f} elapsed={elapsed:.1f}s", flush=True)
    prediction_count = prepared["train"]["trials"].lengths.sum()
    result = {
        "schema_version": SCHEMA,
        "dataset": config["split"]["dataset"],
        "model": config["model"]["readout"],
        "fit_seed": seed,
        "config": deepcopy(config),
        "state_dict": state,
        "train_mean_length": mean_length,
        "history": history,
        "train": best["train"],
        "validation": best["validation"],
        "best_epoch": best_epoch,
        "epochs": epoch,
        "stop_reason": "patience" if stale >= training["patience"] else "max_epochs",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "fit_result": {"objective_value": best["train"]["objective"] * prediction_count},
        "fit_seconds": perf_counter() - start,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "device": device,
        "torch_version": str(torch.__version__),
    }
    if not smoke:
        dataset = result["dataset"]
        save_result(Path(output_dir) / "data" / dataset / f"{dataset}_seed-{seed}.joblib", result)
    summary = {}
    for key in ("fit_seed", "best_epoch", "epochs", "stop_reason", "fit_seconds", "peak_rss_gib"):
        summary[key] = result[key]
    summary["validation"] = best_score
    best_parameters = {}
    for name in ("q_near", "a_far", "gamma"):
        best_parameters[name] = history[best_epoch - 1][name]
    summary["parameters"] = best_parameters
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-workers", type=int, default=50)
    parser.add_argument("--count", type=int)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-test", action="store_true", help="One seed, 32 trials/subset, two epochs; no results saved")
    mode.add_argument("--benchmark", action="store_true", help="One seed, full train/validation, three epochs; no results saved")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    training = config["training"]
    count = config["count"] if args.count is None else args.count
    if not 1 <= count <= config["count"]:
        parser.error("count must be within the configured seed count")
    if args.max_workers < 1:
        parser.error("max-workers must be positive")
    for key in ("batch_size", "max_epochs", "patience", "gradient_clip"):
        if training[key] <= 0:
            parser.error(f"{key} must be positive")
    relative = training["relative_improvement"]
    if not np.isfinite(relative) or relative < 0:
        parser.error("relative_improvement must be finite and nonnegative")
    short = args.smoke_test or args.benchmark
    if short:
        count = 1
        training["max_epochs"] = 2 if args.smoke_test else 3
    prepared = {}
    trial_limit = 32 if args.smoke_test else None
    for subset in ("train", "validation"):
        prepared[subset] = load_subset(config, subset, trial_limit)
    seeds = []
    for seed in range(config["seed"], config["seed"] + count):
        dataset = config["split"]["dataset"]
        path = args.output_dir / "data" / dataset / f"{dataset}_seed-{seed}.joblib"
        if path.exists() and not short:
            saved = load_result(path)
            if saved["config"] != config or saved["fit_seed"] != seed:
                raise ValueError(f"Existing result configuration differs: {path}")
        else:
            seeds.append(seed)
    workers = min(args.max_workers, len(seeds))
    if args.device == "cuda" and workers > 1:
        parser.error("Use --max-workers 1 on a single GPU")
    counts = {subset: part["trials"].trial_count for subset, part in prepared.items()}
    print(f"trials={counts}; pending={len(seeds)} workers={workers}; test not prepared", flush=True)
    if args.dry_run:
        build_model(config, prepared["train"]["geometry"])
        return 0
    if not seeds:
        return 0
    with TemporaryDirectory(prefix="differentiable-trials-") as directory:
        cache_path = Path(directory) / "trials.joblib"
        joblib.dump(prepared, cache_path, compress=0)
        if workers == 1:
            for seed in seeds:
                print(fit_one(config, seed, cache_path, args.output_dir, args.device, short), flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                futures = []
                for seed in seeds:
                    futures.append(pool.submit(fit_one, config, seed, cache_path, args.output_dir, args.device, short))
                for done, future in enumerate(as_completed(futures), 1):
                    print(f"[{done}/{len(futures)}] {future.result()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
