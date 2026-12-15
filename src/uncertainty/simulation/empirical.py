#!/usr/bin/env python
"""Simulate fitted Bayesian dynamic decision agents on legal-choice trials."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.data.datasets import DATASET_PATHS
from uncertainty.data.splits import select_trials
from uncertainty.experiments.artifacts import (
    DATA_DIR,
    fit_path,
    fitted_datasets,
    save_result,
    simulation_path,
)
from uncertainty.simulation.bayesian import simulate_trial
from uncertainty.training.checkpoint import load_fitted_model


def path_value(node_values, path) -> float:
    values = np.asarray(node_values, dtype=float)
    return float(sum(values[int(node) - 1] for node in path))


def optimal_path(node_values, geometry) -> tuple[int, int, int]:
    values = np.asarray(node_values, dtype=float)
    scores = [path_value(values, path) for path in geometry.paths]
    return tuple(int(node) for node in geometry.paths[int(np.argmax(scores))])


def simulation_seed(base_seed: int, row_index: int, policy: str) -> int | None:
    if policy == "deterministic":
        return None
    return int(base_seed + row_index)


def simulate_frame(
    frame: pd.DataFrame, model, geometry, *, max_fixations: int, policy: str, seed: int
) -> pd.DataFrame:
    rows = frame.copy(deep=True)
    for index, row in enumerate(rows.itertuples()):
        sim = simulate_trial(
            model,
            node_values=row.node_values,
            geometry=geometry,
            max_fixations=max_fixations,
            policy=policy,
            seed=simulation_seed(seed, index, policy),
        )
        chosen_path = tuple(int(node) for node in sim.chosen_path)
        best_path = optimal_path(row.node_values, geometry)
        rows.at[row.Index, "fixation_seq"] = tuple(int(node) for node in sim.fixations)
        rows.at[row.Index, "chosen_path"] = chosen_path
        rows.at[row.Index, "optimal_path"] = best_path
        rows.at[row.Index, "chosen_path_value"] = path_value(row.node_values, chosen_path)
        rows.at[row.Index, "optimal_path_value"] = path_value(row.node_values, best_path)
        rows.at[row.Index, "is_optimal"] = chosen_path == best_path
        rows.at[row.Index, "choice_valid"] = True
        if "trial_error" in rows.columns:
            rows.at[row.Index, "trial_error"] = 0
    return rows


def simulate_dataset(
    dataset: str,
    result_dir: Path,
    output_dir: Path,
    *,
    fit_seed: int,
    seed: int,
    device: str,
    policy: str,
    max_fixations: int,
    overwrite: bool,
) -> dict:
    checkpoint = fit_path(result_dir, dataset, fit_seed)
    data_path = DATASET_PATHS[dataset]
    save_path = simulation_path(output_dir, dataset, policy, max_fixations, seed)
    if save_path.exists() and not overwrite:
        return {"dataset": dataset, "status": "skipped", "path": str(save_path)}
    model, geometry, result = load_fitted_model(checkpoint, device=device)
    radius = result["config"].get("data", {}).get("yaya_reveal_radius")
    frame = select_trials(joblib.load(data_path), dataset, radius)
    simulated = simulate_frame(
        frame, model, geometry, max_fixations=max_fixations, policy=policy, seed=seed
    )
    save_result(save_path, simulated)
    return {"dataset": dataset, "status": "saved", "rows": len(simulated), "path": str(save_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--result-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fit-seed", type=int, default=1234)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--policy",
        choices=("deterministic", "stochastic"),
        default="stochastic",
        help="Decision policy; default: stochastic.",
    )
    parser.add_argument("--max-fixations", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.datasets is None:
        args.datasets = fitted_datasets(args.result_dir, args.fit_seed)

    destination = args.output_dir or args.result_dir
    for dataset in dict.fromkeys(args.datasets):
        print(
            simulate_dataset(
                dataset,
                args.result_dir,
                destination,
                fit_seed=args.fit_seed,
                seed=args.seed,
                device=args.device,
                policy=args.policy,
                max_fixations=args.max_fixations,
                overwrite=args.overwrite,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
