#!/usr/bin/env python
"""Plot per-dataset real-vs-model mechanism statistics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



COLORS = {"real": "#222222", "model": "#1f77b4"}
SOURCE_LABELS = {"real": "Real", "model": "Model"}
METRICS = [
    ("optimal_rate", "Optimal choice rate", (0, 1)),
    ("fixation_count_mean", "Mean fixation count", None),
    ("target_belief_entropy", "Fixated-node uncertainty", None),
    ("target_path_gain", "Fixated-node path gain", None),
    ("stop_choice_margin", "Stop-state choice margin", None),
]


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def load_metrics(metrics_dir: Path, dataset: str) -> dict:
    return joblib.load(metrics_dir / dataset / "mechanism_metrics.joblib")


def plot_summary(summary: pd.DataFrame, dataset: str, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(METRICS), figsize=(18, 3.8))
    for ax, (metric, title, ylim) in zip(axes, METRICS):
        values = [summary.loc[summary.source == source, metric].iloc[0] for source in ("real", "model")]
        ax.bar([0, 1], values, color=[COLORS["real"], COLORS["model"]], width=0.62)
        ax.set_title(title)
        ax.set_xticks([0, 1], [SOURCE_LABELS["real"], SOURCE_LABELS["model"]])
        ax.grid(axis="y", alpha=0.25)
        if ylim is not None:
            ax.set_ylim(*ylim)
        for index, value in enumerate(values):
            if np.isfinite(value):
                ax.text(index, value, f"{value:.3g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(dataset)
    savefig(output_dir / dataset / "1_summary_metrics.png")


def plot_fixation_counts(counts: pd.DataFrame, dataset: str, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for source in ("real", "model"):
        part = counts.loc[counts.source == source]
        ax.plot(part.fixation_count, part.probability, marker="o", color=COLORS[source], label=SOURCE_LABELS[source])
    ax.set_title(f"Fixation count distribution: {dataset}")
    ax.set_xlabel("Fixation count")
    ax.set_ylabel("Probability")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    savefig(output_dir / dataset / "2_fixation_count_distribution.png")


def transition_matrix(transitions: pd.DataFrame, source: str) -> np.ndarray:
    part = transitions.loc[transitions.source == source]
    matrix = np.full((15, 14), np.nan, dtype=float)
    for row in part.itertuples(index=False):
        matrix[int(row.from_node), int(row.to_node) - 1] = row.probability
    return matrix


def plot_transitions(transitions: pd.DataFrame, dataset: str, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    real = transition_matrix(transitions, "real")
    model = transition_matrix(transitions, "model")
    diff = model - real
    vmax = max(float(np.nanmax(np.abs(diff))), 1e-9)
    matrices = [(real, "Real", "viridis", 0.0, 1.0),
                (model, "Model", "viridis", 0.0, 1.0),
                (diff, "Model - real", "coolwarm", -vmax, vmax)]
    for ax, (matrix, title, cmap, vmin, vmax_value) in zip(axes, matrices):
        image = ax.imshow(matrix, aspect="auto", vmin=vmin, vmax=vmax_value, cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("Next node")
        ax.set_xticks(range(14), range(1, 15), fontsize=7)
        ax.set_yticks(range(15), range(15), fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("Previous node, 0=center")
    fig.suptitle(f"Transition matrix: {dataset}")
    savefig(output_dir / dataset / "3_transition_matrix.png")


def plot_event_features(events: pd.DataFrame, dataset: str, output_dir: Path) -> None:
    features = [
        ("true_value", "True value"),
        ("belief_entropy", "Belief uncertainty"),
        ("path_gain", "Path gain"),
        ("in_best_path", "In current best path"),
    ]
    max_step = min(12, int(events.step.max()))
    part = events.loc[events.step <= max_step].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, (feature, title) in zip(axes.ravel(), features):
        for source in ("real", "model"):
            grouped = part.loc[part.source == source].groupby("step")[feature].mean()
            ax.plot(grouped.index, grouped.values, marker="o", color=COLORS[source], label=SOURCE_LABELS[source])
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("Fixation step")
    fig.suptitle(f"Fixated-node features: {dataset}")
    savefig(output_dir / dataset / "4_fixated_node_features.png")


def plot_dataset(metrics: dict, dataset: str, output_dir: Path) -> None:
    plot_summary(metrics["summary"], dataset, output_dir)
    plot_fixation_counts(metrics["fixation_counts"], dataset, output_dir)
    plot_transitions(metrics["transitions"], dataset, output_dir)
    plot_event_features(metrics["events"], dataset, output_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision" / "mechanism_comparison" / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision" / "mechanism_comparison" / "figs")
    args = parser.parse_args(argv)
    if args.datasets is None:
        args.datasets = sorted(path.name for path in (args.metrics_dir).iterdir() if path.is_dir())
    for dataset in dict.fromkeys(args.datasets):
        print(f"plot {dataset}", flush=True)
        plot_dataset(load_metrics(args.metrics_dir, dataset), dataset, args.output_dir)
    print(args.output_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
