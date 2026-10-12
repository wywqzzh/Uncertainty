#!/usr/bin/env python
"""Compute mechanism-level statistics for real and simulated datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision import load_fitted_model
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, save_result


DATASETS = (
    "Xixi15_dedup",
    "Xixi_mask_bhv-c1_dedup",
    "Xixi_mask_bhv-c0.25_dedup",
    "Xixi_mask_bhv-c0.125_dedup",
    "Xixi_mask_bhv-c0.0625_dedup",
    "Yaya20_dedup",
    "Yaya_mask_bhv-c1_dedup",
    "Yaya_mask_bhv-c0.25_dedup",
    "Yaya_mask_bhv-c0.125_dedup",
    "Yaya_mask_bhv-c0.0625_dedup",
)


def dataset_label(dataset: str) -> tuple[str, str]:
    if dataset.startswith("Xixi"):
        monkey = "Xixi"
    elif dataset.startswith("Yaya"):
        monkey = "Yaya"
    else:
        monkey = "Unknown"
    if "-c" in dataset:
        condition = "c=" + dataset.split("-c", 1)[1].split("_", 1)[0]
    else:
        condition = monkey
    return monkey, condition


def path_index(path, geometry) -> int | None:
    if len(path) != 3:
        return None
    target = np.asarray(path, dtype=np.int64)
    matches = np.flatnonzero(np.all(geometry.paths == target, axis=1))
    return int(matches[0]) if len(matches) else None


def legal_trials(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame.choice_valid].copy()


def padded_fixations(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sequences = [tuple(int(node) for node in seq) for seq in frame.fixation_seq]
    lengths = np.asarray([len(seq) for seq in sequences], dtype=np.int64)
    max_length = int(lengths.max(initial=0))
    fixations = np.zeros((len(frame), max_length), dtype=np.int64)
    for row, seq in enumerate(sequences):
        if seq:
            fixations[row, :len(seq)] = seq
    return fixations, lengths


def value_indices(frame: pd.DataFrame, levels: np.ndarray) -> np.ndarray:
    values = np.asarray([tuple(row) for row in frame.node_values], dtype=np.float64)
    matches = values[..., None] == levels[None, None, :]
    if values.shape[1] != 14 or not np.all(matches.sum(axis=-1) == 1):
        raise ValueError("node_values must be 14 values from the model value levels.")
    return matches.argmax(axis=-1).astype(np.int64)


def replay(frame: pd.DataFrame, model, geometry, device: str, batch_size: int) -> SimpleNamespace:
    fixations, lengths = padded_fixations(frame)
    values = value_indices(frame, model.belief.value_levels.detach().cpu().numpy())
    max_length = fixations.shape[1]
    n = len(frame)
    beliefs = np.empty((n, max_length + 1, 14, 6), dtype=np.float64)
    choice_probabilities = np.empty((n, 8), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            batch_values = torch.as_tensor(values[start:stop], dtype=torch.long, device=device)
            batch_fixations = torch.as_tensor(fixations[start:stop], dtype=torch.long, device=device)
            batch_lengths = torch.as_tensor(lengths[start:stop], dtype=torch.long, device=device)
            _, _, choice_logits, batch_beliefs = model(batch_values, batch_fixations, batch_lengths)
            beliefs[start:stop] = batch_beliefs.cpu().numpy()
            choice_probabilities[start:stop] = choice_logits.softmax(-1).cpu().numpy()
    return SimpleNamespace(fixations=fixations, lengths=lengths, beliefs=beliefs,
                           choice_probabilities=choice_probabilities)


def belief_stats(beliefs: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    means = np.sum(beliefs * levels[None, None, None, :], axis=-1)
    safe = np.clip(beliefs, 1e-300, 1.0)
    entropy = -np.sum(np.where(beliefs > 0, beliefs * np.log(safe), 0.0), axis=-1)
    return means, entropy


def path_values_from_means(means: np.ndarray, geometry) -> np.ndarray:
    return means[..., geometry.paths - 1].sum(axis=-1)


def path_gain_for_target(path_values: np.ndarray, target_node: int, geometry) -> float:
    contains = geometry.path_mask[:, int(target_node)]
    inside = float(np.max(path_values[contains]))
    outside = float(np.max(path_values[~contains]))
    return inside - outside


def choice_rows(frame: pd.DataFrame, geometry) -> tuple[np.ndarray, np.ndarray]:
    targets = []
    valid = []
    for path in frame.chosen_path:
        index = path_index(path, geometry)
        valid.append(index is not None)
        targets.append(-1 if index is None else index)
    return np.asarray(targets, dtype=np.int64), np.asarray(valid, dtype=bool)


def summarize_source(dataset: str, source: str, frame: pd.DataFrame,
                     replayed: SimpleNamespace, model, geometry) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monkey, condition = dataset_label(dataset)
    levels = model.belief.value_levels.detach().cpu().numpy()
    means, entropy = belief_stats(replayed.beliefs, levels)
    path_values = path_values_from_means(means, geometry)
    terminal_index = replayed.lengths
    terminal_path_values = path_values[np.arange(len(frame)), terminal_index]
    sorted_terminal = np.sort(terminal_path_values, axis=1)
    choice_margin = sorted_terminal[:, -1] - sorted_terminal[:, -2]
    choice_prob = replayed.choice_probabilities
    safe_choice = np.clip(choice_prob, 1e-300, 1.0)
    choice_entropy = -np.sum(np.where(choice_prob > 0, choice_prob * np.log(safe_choice), 0.0), axis=1)
    choice_confidence = np.max(choice_prob, axis=1)

    event_rows = []
    transition = np.zeros((15, 14), dtype=np.int64)
    node_values = np.asarray([tuple(row) for row in frame.node_values], dtype=np.float64)
    for trial, length in enumerate(replayed.lengths):
        previous = 0
        for step in range(int(length)):
            node = int(replayed.fixations[trial, step])
            if 1 <= node <= 14:
                current_paths = path_values[trial, step]
                best_path = int(np.argmax(current_paths))
                event_rows.append({
                    "dataset": dataset,
                    "monkey": monkey,
                    "condition": condition,
                    "source": source,
                    "step": step + 1,
                    "target_node": node,
                    "true_value": float(node_values[trial, node - 1]),
                    "belief_mean": float(means[trial, step, node - 1]),
                    "belief_entropy": float(entropy[trial, step, node - 1]),
                    "path_gain": path_gain_for_target(current_paths, node, geometry),
                    "in_best_path": bool(geometry.path_mask[best_path, node]),
                })
                transition[previous, node - 1] += 1
                previous = node

    _, choice_valid = choice_rows(frame, geometry)
    chosen_is_optimal = frame.is_optimal.to_numpy(dtype=bool)
    summary = {
        "dataset": dataset,
        "monkey": monkey,
        "condition": condition,
        "source": source,
        "fixation_trial_count": int(len(frame)),
        "choice_trial_count": int(choice_valid.sum()),
        "optimal_rate": float(chosen_is_optimal[choice_valid].mean()) if choice_valid.any() else np.nan,
        "fixation_count_mean": float(replayed.lengths.mean()),
        "fixation_count_std": float(replayed.lengths.std()),
        "fixation_count_median": float(np.median(replayed.lengths)),
        "target_true_value": float(np.mean([row["true_value"] for row in event_rows])) if event_rows else np.nan,
        "target_belief_mean": float(np.mean([row["belief_mean"] for row in event_rows])) if event_rows else np.nan,
        "target_belief_entropy": float(np.mean([row["belief_entropy"] for row in event_rows])) if event_rows else np.nan,
        "target_path_gain": float(np.mean([row["path_gain"] for row in event_rows])) if event_rows else np.nan,
        "target_in_best_path_rate": float(np.mean([row["in_best_path"] for row in event_rows])) if event_rows else np.nan,
        "stop_choice_margin": float(choice_margin.mean()),
        "stop_choice_entropy": float(choice_entropy.mean()),
        "stop_choice_confidence": float(choice_confidence.mean()),
    }

    count_values, count_counts = np.unique(replayed.lengths, return_counts=True)
    count_frame = pd.DataFrame({
        "dataset": dataset,
        "monkey": monkey,
        "condition": condition,
        "source": source,
        "fixation_count": count_values.astype(int),
        "trial_count": count_counts.astype(int),
        "probability": count_counts / count_counts.sum(),
    })

    transition_rows = []
    for previous in range(15):
        total = transition[previous].sum()
        for target in range(14):
            transition_rows.append({
                "dataset": dataset,
                "monkey": monkey,
                "condition": condition,
                "source": source,
                "from_node": previous,
                "to_node": target + 1,
                "count": int(transition[previous, target]),
                "probability": float(transition[previous, target] / total) if total else np.nan,
            })

    events = pd.DataFrame(event_rows)
    transition_frame = pd.DataFrame(transition_rows)
    return summary, count_frame, transition_frame, events


def compute_dataset(dataset: str, fit_dir: Path, simulation_dir: Path, device: str, batch_size: int,
                    fit_seed: int = 1234) -> dict:
    fit_path = fit_dir / "data" / dataset / f"{dataset}_seed-{fit_seed}.joblib"
    real_path = DATASET_PATHS[dataset]
    simulated_path = simulation_dir / "data" / dataset / f"{dataset}.joblib"
    model, geometry, _ = load_fitted_model(fit_path, device=device)
    real = legal_trials(joblib.load(real_path))
    simulated = joblib.load(simulated_path)
    simulated = simulated.loc[simulated.trial_uid.isin(real.trial_uid)].copy()
    simulated = simulated.set_index("trial_uid").loc[real.trial_uid].reset_index()
    real_replay = replay(real, model, geometry, device, batch_size)
    simulated_replay = replay(simulated, model, geometry, device, batch_size)
    real_summary, real_counts, real_transitions, real_events = summarize_source(
        dataset, "real", real, real_replay, model, geometry)
    sim_summary, sim_counts, sim_transitions, sim_events = summarize_source(
        dataset, "model", simulated, simulated_replay, model, geometry)
    return {
        "summary": [real_summary, sim_summary],
        "fixation_counts": [real_counts, sim_counts],
        "transitions": [real_transitions, sim_transitions],
        "events": [real_events, sim_events],
    }


def collect_dataset(result: dict) -> dict:
    return {
        "summary": pd.DataFrame(result["summary"]),
        "fixation_counts": pd.concat(result["fixation_counts"], ignore_index=True),
        "transitions": pd.concat(result["transitions"], ignore_index=True),
        "events": pd.concat(result["events"], ignore_index=True),
    }


def write_dataset(dataset: str, metrics: dict, output_dir: Path) -> None:
    dataset_dir = output_dir / "data" / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    save_result(dataset_dir / "mechanism_metrics.joblib", metrics)
    for name, frame in metrics.items():
        frame.to_csv(dataset_dir / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--fit-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision_linear")
    parser.add_argument("--simulation-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision_linear" / "simulations" / "stochastic_maxfix-30_seed-1234")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision_linear" / "mechanism_comparison")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--fit-seed", type=int, default=1234)
    args = parser.parse_args(argv)

    for dataset in dict.fromkeys(args.datasets):
        print(f"compute {dataset}", flush=True)
        metrics = collect_dataset(compute_dataset(dataset, args.fit_dir, args.simulation_dir,
                                                  args.device, args.batch_size, args.fit_seed))
        write_dataset(dataset, metrics, args.output_dir)
    print(args.output_dir / "data", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
