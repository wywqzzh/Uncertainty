#!/usr/bin/env python
"""Time real training epochs with node and path readouts on TRAIN and VALID only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import json
from math import ceil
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
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    build_model,
    evaluate_model,
    load_dataset,
    load_result,
    make_tensors,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import train_epoch


DATASET = "Xixi_mask_bhv-c0.0625_dedup"
REFERENCE = (ROOT / "exploration" / "bayesian_dynamic_decision_belief_stop" /
             "alpha-0.7" / "data" / DATASET / f"{DATASET}_seed-1234.joblib")


def synchronize(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_worker(dataset: str, reference_fit: Path, device: str,
                     path_features: bool, workers: int, worker: int,
                     warmup_epochs: int, measured_epochs: int) -> dict:
    started = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reference = load_result(reference_fit)
    config = deepcopy(reference["config"])
    config["dataset"] = dataset
    config["model"]["stop_input"] = "belief"
    config["model"]["path_features"] = path_features
    seed = config["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    split = {name: reference["split"][name] for name in ("train", "validation")}
    prepared = load_dataset(dataset, config, split=split)
    values = make_tensors(prepared, config, device)
    training = config["training"]
    train_mean_length = float(prepared["subsets"]["train"]["trials"].lengths.mean())
    model = build_model(config, prepared["geometry"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    synchronize(device)
    startup_seconds = perf_counter() - started

    rows = []
    for epoch in range(1, warmup_epochs + measured_epochs + 1):
        synchronize(device)
        epoch_start = perf_counter()
        train_epoch(model, optimizer, values["train"], train_mean_length, training, rng)
        synchronize(device)
        train_end = perf_counter()
        metrics = {}
        for subset in ("train", "validation"):
            metrics[subset] = evaluate_model(
                model, values[subset], prepared["subsets"][subset],
                prepared["geometry"], training["batch_size"],
            )
        synchronize(device)
        epoch_end = perf_counter()
        rows.append({
            "path_features": path_features,
            "workers": workers,
            "worker": worker,
            "epoch": epoch,
            "phase": "warmup" if epoch <= warmup_epochs else "measured",
            "train_seconds": train_end - epoch_start,
            "evaluation_seconds": epoch_end - train_end,
            "epoch_seconds": epoch_end - epoch_start,
            "validation_selection_score": metrics["validation"]["selection_score"],
        })
        if epoch == warmup_epochs or epoch == warmup_epochs + measured_epochs:
            print(f"paths={path_features} workers={workers} worker={worker} "
                  f"epoch={epoch} seconds={epoch_end - epoch_start:.3f}", flush=True)

    return {
        "worker": worker,
        "config": config,
        "train_trials": int(len(values["train"].lengths)),
        "validation_trials": int(len(values["validation"].lengths)),
        "train_mean_length": train_mean_length,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": device,
        "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
        "torch_version": str(torch.__version__),
        "startup_seconds": startup_seconds,
        "epochs": rows,
    }


def summarize(results: list[dict], path_features: bool, workers: int,
              group_seconds: float) -> dict:
    rows = [row for result in results for row in result["epochs"] if row["phase"] == "measured"]
    epoch_seconds = float(np.median([row["epoch_seconds"] for row in rows]))
    summary = {
        "path_features": path_features,
        "workers": workers,
        "train_trials": results[0]["train_trials"],
        "validation_trials": results[0]["validation_trials"],
        "parameter_count": results[0]["parameter_count"],
        "device": results[0]["device"],
        "gpu": results[0]["gpu"],
        "train_seconds_median": float(np.median([row["train_seconds"] for row in rows])),
        "evaluation_seconds_median": float(np.median([row["evaluation_seconds"] for row in rows])),
        "epoch_seconds_median": epoch_seconds,
        "group_seconds": group_seconds,
    }
    for epochs in (659, 1500):
        summary[f"estimated_fit_minutes_{epochs}"] = epoch_seconds * epochs / 60
        summary[f"estimated_six_fits_hours_{epochs}"] = ceil(6 / workers) * epoch_seconds * epochs / 3600
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--reference-fit", type=Path, default=REFERENCE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 3])
    parser.add_argument("--path-features", action=argparse.BooleanOptionalAction, default=None,
                        help="Time one feature setting; omit to compare both.")
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--measured-epochs", type=int, default=10)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_path_timing")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path_modes = [False, True] if args.path_features is None else [args.path_features]
    groups = []
    for path_features in path_modes:
        for workers in args.workers:
            print(f"Starting paths={path_features} workers={workers} device={args.device}", flush=True)
            started = perf_counter()
            arguments = (args.dataset, args.reference_fit, args.device, path_features, workers)
            if workers == 1:
                results = [benchmark_worker(*arguments, 0, args.warmup_epochs, args.measured_epochs)]
            else:
                with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                    futures = [pool.submit(benchmark_worker, *arguments, worker,
                                           args.warmup_epochs, args.measured_epochs)
                               for worker in range(workers)]
                    results = [future.result() for future in futures]
            summary = summarize(results, path_features, workers, perf_counter() - started)
            groups.append({"summary": summary, "workers": results})
            print(f"Finished paths={path_features} workers={workers}: "
                  f"{summary['epoch_seconds_median']:.3f}s/epoch, "
                  f"1500 epochs≈{summary['estimated_fit_minutes_1500']:.1f}min/fit", flush=True)
            write_csv(args.output_dir / "summary.csv", [group["summary"] for group in groups])
            write_csv(args.output_dir / "epochs.csv", [row for group in groups
                      for result in group["workers"] for row in result["epochs"]])
            report = {
                "dataset": args.dataset,
                "reference_fit": str(args.reference_fit),
                "warmup_epochs": args.warmup_epochs,
                "measured_epochs": args.measured_epochs,
                "estimated_epoch_counts": [659, 1500],
                "timing_scope": "Training and TRAIN/VALID evaluation; excludes loading and checkpoint writes.",
                "groups": groups,
            }
            with (args.output_dir / "benchmark.json").open("w", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
