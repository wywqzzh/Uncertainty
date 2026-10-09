#!/usr/bin/env python
"""Fit state and increment joint-commitment models over aspiration thresholds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    JOINT_SCHEMA, build_model, default_config, evaluate_model, load_dataset,
    load_result, make_tensors, save_result,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import train_epoch


DATASET = "Xixi_mask_bhv-c0.0625_dedup"
MODES = ("state", "increment")
THRESHOLDS = range(4, 19)


def config_for(mode: str, threshold: int, seed: int) -> dict:
    config = default_config("mlp")
    config["dataset"] = DATASET
    config["task"]["layout"] = "bhv"
    config["seed"] = seed
    config["model"].update(kind="joint_commitment", mode=mode,
                           threshold=threshold, hidden_size=16)
    config["training"] = {
        key: config["training"][key]
        for key in ("learning_rate", "batch_size", "max_epochs", "patience",
                    "relative_improvement", "gradient_clip", "gamma_lambda")
    }
    return config


def candidate_path(output_dir: Path, mode: str, threshold: int, seed: int) -> Path:
    return (output_dir / mode / "candidates" / f"theta_{threshold:02d}" / "data" / DATASET /
            f"{DATASET}_seed-{seed}.joblib")


def predictive_score(metrics: dict, train_mean_length: float) -> float:
    fixation = metrics["fixation_nll"] / (metrics["trial_count"] * train_mean_length)
    return float(fixation + metrics["stop_time_nll_mean"] + metrics["choice_nll_mean"])


def fit_candidate(mode: str, threshold: int, output_dir: Path, seed: int,
                  device: str, smoke: bool, overwrite: bool) -> dict:
    path = candidate_path(output_dir, mode, threshold, seed)
    if path.exists() and not overwrite and not smoke:
        result = load_result(path, JOINT_SCHEMA)
        return {"mode": mode, "threshold": threshold, "validation_score": result["validation_score"],
                "best_epoch": result["best_epoch"], "fit_seconds": result["fit_seconds"], "cached": True}

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = config_for(mode, threshold, seed)
    if smoke:
        config["training"]["max_epochs"] = 2
    prepared = load_dataset(DATASET, config, trial_limit=32 if smoke else None)
    tensors = make_tensors(prepared, config, device)
    train_mean_length = float(prepared["subsets"]["train"]["trials"].lengths.mean())
    model = build_model(config, prepared["geometry"]).to(device)
    training = config["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    best_score = np.inf
    meaningful_score = np.inf
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    started = perf_counter()

    for epoch in range(1, training["max_epochs"] + 1):
        row = {"epoch": epoch, **train_epoch(model, optimizer, tensors["train"],
                                              train_mean_length, training, rng)}
        validation = evaluate_model(model, tensors["validation"], prepared["subsets"]["validation"],
                                    prepared["geometry"], training["batch_size"])
        score = predictive_score(validation, train_mean_length)
        row.update(validation_score=score, validation_fixation_top1=validation["fixation_top1"],
                   validation_terminal_stop_top1=validation["terminal_stop_top1"],
                   validation_choice_top1=validation["choice_top1"])
        history.append(row)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().numpy().copy()
                          for key, value in model.state_dict().items()}
        target = meaningful_score - abs(meaningful_score) * training["relative_improvement"]
        if not np.isfinite(meaningful_score) or score < target:
            meaningful_score = score
            stale = 0
        else:
            stale += 1
        if epoch % 100 == 0:
            print(f"{mode} theta={threshold} epoch={epoch} validation={best_score:.6f} "
                  f"elapsed={perf_counter() - started:.1f}s", flush=True)
        if stale >= training["patience"]:
            break

    model.load_state_dict({key: torch.from_numpy(value).to(device) for key, value in best_state.items()})
    result = {
        "schema_version": JOINT_SCHEMA,
        "dataset": DATASET,
        "model": f"joint_{mode}",
        "fit_seed": seed,
        "config": deepcopy(config),
        "split": prepared["split"],
        "data_path": str(prepared["path"].relative_to(ROOT)),
        "state_dict": best_state,
        "train_mean_length": train_mean_length,
        "history": history,
        "best_epoch": best_epoch,
        "epochs": epoch,
        "stop_reason": "patience" if stale >= training["patience"] else "max_epochs",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "fit_seconds": perf_counter() - started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "device": device,
        "torch_version": str(torch.__version__),
        "validation_score": best_score,
        "train": evaluate_model(model, tensors["train"], prepared["subsets"]["train"],
                                prepared["geometry"], training["batch_size"]),
        "validation": evaluate_model(model, tensors["validation"], prepared["subsets"]["validation"],
                                     prepared["geometry"], training["batch_size"]),
    }
    if not smoke:
        save_result(path, result)
    return {"mode": mode, "threshold": threshold, "validation_score": best_score,
            "best_epoch": best_epoch, "fit_seconds": result["fit_seconds"], "cached": False}


def select_candidate(mode: str, rows: list[dict], output_dir: Path, seed: int, device: str) -> dict:
    winner = min((row for row in rows if row["mode"] == mode),
                 key=lambda row: (row["validation_score"], row["threshold"]))
    result = load_result(candidate_path(output_dir, mode, winner["threshold"], seed), JOINT_SCHEMA)
    prepared = load_dataset(DATASET, result["config"])
    tensors = make_tensors(prepared, result["config"], device)
    model = build_model(result["config"], prepared["geometry"]).to(device)
    model.load_state_dict({key: torch.from_numpy(value).to(device)
                           for key, value in result["state_dict"].items()})
    result["test"] = evaluate_model(model, tensors["test"], prepared["subsets"]["test"],
                                    prepared["geometry"], result["config"]["training"]["batch_size"])
    result["test_joint_score"] = predictive_score(result["test"], result["train_mean_length"])
    result["fit_result"] = {"objective_value": predictive_score(result["train"], result["train_mean_length"])}
    selected_path = output_dir / mode / "data" / DATASET / f"{DATASET}_seed-{seed}.joblib"
    save_result(selected_path, result)
    return {"mode": mode, "threshold": winner["threshold"],
            "validation_score": winner["validation_score"],
            "test_joint_score": result["test_joint_score"],
            "fixation_top1": result["test"]["fixation_top1"],
            "terminal_stop_top1": result["test"]["terminal_stop_top1"],
            "choice_top1": result["test"]["choice_top1"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_joint")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    tasks = [(mode, threshold) for mode in MODES
             for threshold in ((13,) if args.smoke_test else THRESHOLDS)]
    if args.max_workers == 1:
        rows = [fit_candidate(mode, threshold, args.output_dir, args.seed, args.device,
                              args.smoke_test, args.overwrite) for mode, threshold in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(fit_candidate, mode, threshold, args.output_dir, args.seed,
                                   args.device, args.smoke_test, args.overwrite) for mode, threshold in tasks]
            rows = []
            for done, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                print(f"[{done}/{len(tasks)}] {row}", flush=True)
    if args.smoke_test:
        return 0
    selected = [select_candidate(mode, rows, args.output_dir, args.seed, args.device) for mode in MODES]
    summary_dir = args.output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["mode", "threshold"]).to_csv(summary_dir / "threshold_search.csv", index=False)
    pd.DataFrame(selected).to_csv(summary_dir / "selected_models.csv", index=False)
    for row in selected:
        print(row, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
