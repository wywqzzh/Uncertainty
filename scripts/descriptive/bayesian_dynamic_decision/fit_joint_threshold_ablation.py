#!/usr/bin/env python
"""Fit joint state readouts with and without learned path acceptability."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
import os
from pathlib import Path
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
    JOINT_SOFT_SCHEMA, build_model, evaluate_model, load_dataset, load_result,
    make_tensors, save_result,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import train_epoch
from scripts.descriptive.bayesian_dynamic_decision.fit_joint import (
    DATASET, config_for as base_config_for, predictive_score,
)


VARIANTS = ("full", "ablation")


def config_for(variant: str, seed: int) -> dict:
    config = base_config_for("state", 11, seed)
    config["model"].update(
        trainable_threshold=variant == "full",
        include_acceptability=variant == "full",
        acceptance_temperature=1.,
    )
    return config


def result_path(output_dir: Path, variant: str, seed: int) -> Path:
    return output_dir / variant / "data" / DATASET / f"{DATASET}_seed-{seed}.joblib"


def summary_row(variant: str, result: dict) -> dict:
    metrics = result["test"]
    return {
        "variant": variant,
        "threshold": result["learned_threshold"],
        "validation_score": result["validation_score"],
        "test_score": result["test_joint_score"],
        "fixation_top1": metrics["fixation_top1"],
        "terminal_stop_top1": metrics["terminal_stop_top1"],
        "choice_top1": metrics["choice_top1"],
        "best_epoch": result["best_epoch"],
    }


def fit_variant(variant: str, output_dir: Path, seed: int, device: str,
                smoke: bool, overwrite: bool) -> dict:
    path = result_path(output_dir, variant, seed)
    if path.exists() and not smoke and not overwrite:
        return summary_row(variant, load_result(path, JOINT_SOFT_SCHEMA))

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config = config_for(variant, seed)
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
        validation = evaluate_model(model, tensors["validation"],
                                    prepared["subsets"]["validation"], prepared["geometry"],
                                    training["batch_size"])
        score = predictive_score(validation, train_mean_length)
        row["validation_score"] = score
        if model.acceptability is not None:
            row["threshold"] = float(model.acceptability.threshold_value.detach())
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
            print(f"{variant} epoch={epoch} validation={best_score:.6f} "
                  f"elapsed={perf_counter() - started:.1f}s", flush=True)
        if stale >= training["patience"]:
            break

    model.load_state_dict({key: torch.from_numpy(value).to(device)
                           for key, value in best_state.items()})
    learned_threshold = (float(model.acceptability.threshold_value.detach())
                         if model.acceptability is not None else None)
    if smoke:
        return {"variant": variant, "validation_score": best_score,
                "threshold": learned_threshold, "epochs": epoch}

    result = {
        "schema_version": JOINT_SOFT_SCHEMA,
        "dataset": DATASET,
        "model": f"joint_state_{variant}",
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
        "device": device,
        "validation_score": best_score,
        "learned_threshold": learned_threshold,
        "train": evaluate_model(model, tensors["train"], prepared["subsets"]["train"],
                                prepared["geometry"], training["batch_size"]),
        "validation": evaluate_model(model, tensors["validation"],
                                     prepared["subsets"]["validation"], prepared["geometry"],
                                     training["batch_size"]),
        "test": evaluate_model(model, tensors["test"], prepared["subsets"]["test"],
                               prepared["geometry"], training["batch_size"]),
    }
    result["test_joint_score"] = predictive_score(result["test"], train_mean_length)
    save_result(path, result)
    return summary_row(variant, result)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_joint_threshold_ablation")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.max_workers == 1:
        rows = [fit_variant(variant, args.output_dir, args.seed, args.device,
                            args.smoke_test, args.overwrite) for variant in VARIANTS]
    else:
        with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(fit_variant, variant, args.output_dir, args.seed,
                                   args.device, args.smoke_test, args.overwrite)
                       for variant in VARIANTS]
            rows = [future.result() for future in as_completed(futures)]
    for row in rows:
        print(row, flush=True)
    if not args.smoke_test:
        summary = args.output_dir / "summary"
        summary.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).sort_values("variant").to_csv(summary / "comparison.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
