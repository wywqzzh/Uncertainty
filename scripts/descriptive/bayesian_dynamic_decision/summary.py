#!/usr/bin/env python
"""Summarize the final model across subjects and contrast conditions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, FIGURE_DIR, fit_path, load_result
from scripts.descriptive.bayesian_dynamic_decision.plot import observation_accuracy, parameters, row_normalized

SUBJECTS = ("Xixi", "Yaya")
CONDITIONS = ("pooled", "1", "0.25", "0.125", "0.0625")
ALPHAS = {"pooled": 1., "1": .78, "0.25": .60, "0.125": .43, "0.0625": .28}
COLOR = "#315b8a"
ACCURACIES = {
    "fixation_top1": ("Fixation top-1 accuracy", "1.2_overall_fixation_accuracy.png", .8, 1 / 14),
    "fixation_top2": ("Fixation top-2 accuracy", "1.3_overall_fixation_top2_accuracy.png", 1., 2 / 14),
    "stop_top1": ("STOP accuracy", "1.4_overall_stop_accuracy.png", 1., None),
    "choice_top1": ("Choice accuracy", "1.5_overall_choice_accuracy.png", 1., None),
    "terminal_stop_top1": ("Terminal STOP accuracy", "1.6_terminal_stop_accuracy.png", 1., None),
}


def dataset_name(subject, condition):
    if condition == "pooled":
        return {"Xixi": "Xixi15_dedup", "Yaya": "Yaya20_dedup"}[subject]
    return f"{subject}_mask_bhv-c{condition}_dedup"


def label(subject, condition):
    return subject if condition == "pooled" else f"{subject}-{condition}"


def load_results(result_dir, seed):
    results = {}
    for subject in SUBJECTS:
        for condition in CONDITIONS:
            name = dataset_name(subject, condition)
            path = fit_path(result_dir, name, seed)
            if path.exists():
                results[subject, condition] = load_result(path)
    return results


def save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def style(axes):
    for axis in np.ravel(axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)


def accuracy_interval(metrics, target, seed=1234):
    """Pooled accuracy with a pointwise 95% session-bootstrap interval."""
    parts = {
        "fixation_top1": ("fixation", 1), "fixation_top2": ("fixation", 2),
        "stop_top1": ("stop", 1), "terminal_stop_top1": ("terminal_stop", 1),
        "choice_top1": ("choice", 1),
    }
    part, rank = parts[target]
    hits = np.asarray(metrics[f"trial_{part}_hits{rank}"], dtype=float)
    counts = np.ones_like(hits) if part == "choice" else np.asarray(metrics[f"trial_{part}_count"], dtype=float)
    sessions, index = np.unique(metrics["sessions"], return_inverse=True)
    totals = np.bincount(index, weights=counts)
    successes = np.bincount(index, weights=hits)
    weights = np.random.default_rng(seed).multinomial(len(sessions), np.full(len(sessions), 1 / len(sessions)), size=1000)
    denominator = weights @ totals
    boot = np.divide(weights @ successes, denominator, out=np.full(1000, np.nan), where=denominator > 0)
    lower, upper = np.nanquantile(boot, [.025, .975])
    return float(hits.sum() / counts.sum()), float(lower), float(upper)


def plot_event_accuracy(results, output):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
    for axis, subject in zip(axes, SUBJECTS):
        for condition in CONDITIONS:
            result = results.get((subject, condition))
            if result is None:
                continue
            values = result["test"]["fixation_step_top1"][:10]
            axis.plot(np.arange(1, len(values) + 1), values, marker="o", markersize=3,
                      color=COLOR, alpha=ALPHAS[condition], label=label(subject, condition))
        axis.set(title=subject, xlabel="Fixation event", ylabel="Accuracy", ylim=(0, 1), xlim=(.5, 10.5))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if axis.lines:
            axis.legend(frameon=False, fontsize=9)
    figure.suptitle("Fixation top-1 accuracy")
    style(axes)
    save(figure, output / "1.1_fixation_accuracy_by_event.png")


def plot_accuracy(results, output, target, seed):
    title, filename, maximum, baseline = ACCURACIES[target]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
    for axis, subject in zip(axes, SUBJECTS):
        conditions = [condition for condition in CONDITIONS if (subject, condition) in results]
        for index, condition in enumerate(conditions):
            mean, lower, upper = accuracy_interval(results[subject, condition]["test"], target, seed)
            axis.bar(index, mean, color=COLOR, alpha=ALPHAS[condition], width=.65)
            axis.vlines(index, lower, upper, color="#222222", linewidth=1.)
            axis.hlines([lower, upper], index - .06, index + .06, color="#222222", linewidth=1.)
            axis.text(index, max(mean, upper) + .015, f"{100 * mean:.1f}", ha="center", va="bottom", fontsize=9)
        ticks = [subject if c == "pooled" else f"c={c}" for c in conditions]
        axis.set(title=subject, xticks=np.arange(len(ticks)), xticklabels=ticks, ylabel="Accuracy", ylim=(0, maximum))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        if baseline is not None:
            axis.axhline(baseline, color="#666666", linestyle=":", linewidth=1.)
    figure.suptitle(title)
    figure.supxlabel("Error bars: 95% TEST session-bootstrap intervals.", fontsize=9)
    style(axes)
    save(figure, output / filename)


def plot_observation(results, output):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained", sharey=True)
    for axis, subject in zip(axes, SUBJECTS):
        for condition in CONDITIONS:
            result = results.get((subject, condition))
            if result is None:
                continue
            geometry = make_geometry(**result["config"]["task"])
            maximum = float(geometry.distances.max())
            distance = np.linspace(0, maximum, 301)
            axis.plot(distance, observation_accuracy(distance, maximum, **parameters(result)),
                      color=COLOR, alpha=ALPHAS[condition], label=label(subject, condition))
        axis.axhline(1 / 6, color="#777777", linestyle=":", linewidth=1.)
        axis.set(title=subject, xlabel="Task distance", ylabel="q(d)", ylim=(0, 1.1))
        axis.set_yticks(np.linspace(0, 1, 6))
        if axis.get_legend_handles_labels()[0]:
            axis.legend(frameon=False, fontsize=9)
    figure.suptitle("Observation function")
    style(axes)
    save(figure, output / "2.1_observation_qd.png")


def plot_heatmaps(results, subject, target, output):
    conditions = [condition for condition in CONDITIONS if (subject, condition) in results]
    if not conditions:
        return
    figure, axes = plt.subplots(1, len(conditions), figsize=(3.5 * len(conditions), 4),
                                layout="constrained", squeeze=False)
    size = {"fixation": 14, "stop": 2, "choice": 8}[target]
    labels = ["Continue", "Stop"] if target == "stop" else np.arange(1, size + 1)
    for axis, condition in zip(axes[0], conditions):
        rgb = np.asarray(to_rgb(COLOR))
        pale = 1 - ALPHAS[condition] * (1 - rgb)
        cmap = LinearSegmentedColormap.from_list("condition", [(1, 1, 1), tuple(pale), tuple(rgb)])
        values = row_normalized(results[subject, condition]["test"][f"{target}_confusion"])
        image = axis.imshow(values, vmin=0, vmax=1, cmap=cmap)
        axis.set(title=subject if condition == "pooled" else f"c={condition}", xlabel="Predicted")
        axis.set_xticks(np.arange(size), labels, fontsize=6 if size > 2 else 8)
        axis.set_yticks(np.arange(size), labels, fontsize=6 if size > 2 else 8)
        axis.tick_params(length=0)
        figure.colorbar(image, ax=axis, shrink=.7, ticks=[0, .5, 1])
    axes[0, 0].set_ylabel("True")
    figure.suptitle(f"{subject}: {target} prediction")
    index = {"fixation": 7, "stop": 9, "choice": 11}[target] + SUBJECTS.index(subject)
    save(figure, output / f"1.{index}_{subject}_{target}_prediction_heatmaps.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR / "summary")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    output = args.output_dir
    results = load_results(args.result_dir, args.seed)
    rows = []
    for (subject, condition), result in results.items():
        row = dict(subject=subject, condition=condition, dataset=result["dataset"],
                   seed=result["fit_seed"], device=result["device"], parameters=result["parameter_count"],
                   best_epoch=result["best_epoch"], epochs=result["epochs"],
                   validation_score=result["validation"]["selection_score"])
        for key in (*ACCURACIES, "fixation_nll_mean", "stopping_time_nll_mean", "choice_nll_mean"):
            row[key] = result["test"][key]
        rows.append(row)
    summary_dir = args.result_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summary_dir / "summary.csv", index=False)
    plot_event_accuracy(results, output)
    for target in ACCURACIES:
        plot_accuracy(results, output, target, args.seed)
    plot_observation(results, output)
    for subject in SUBJECTS:
        for target in ("fixation", "stop", "choice"):
            plot_heatmaps(results, subject, target, output)
    print(output)


if __name__ == "__main__":
    main()
