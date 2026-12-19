#!/usr/bin/env python
"""Compare Xixi BHV, Yaya BHV and Yaya MVB across contrast conditions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analysis.prediction.baseline import (
    check_subset,
    observation_accuracy,
    parameters,
    row_normalized,
)
from uncertainty.paths import (
    BASELINE_DIR,
    FIGURES,
    ensure_writable_destination,
    fit_path,
)
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import load_result

GROUPS = {"Xixi BHV": ("Xixi", "bhv"), "Yaya BHV": ("Yaya", "bhv"), "Yaya MVB": ("Yaya", "mvb")}
CONDITIONS = ("pooled", "1", "0.25", "0.125", "0.0625")
ALPHAS = {"pooled": 1.0, "1": 0.78, "0.25": 0.60, "0.125": 0.43, "0.0625": 0.28}
COLOR = "#315b8a"
OBSERVATION_STYLES = {
    "pooled": ("#444444", "-", None),
    "1": ("#315b8a", "-", "o"),
    "0.25": ("#c07927", "--", "s"),
    "0.125": ("#8b5aa0", "-.", "^"),
    "0.0625": ("#14867d", ":", "D"),
}
ACCURACIES = {
    "fixation_top1": ("Fixation top-1 accuracy", "1.2_overall_fixation_accuracy.png", 0.8, 1 / 14),
    "fixation_top2": ("Fixation top-2 accuracy", "1.3_overall_fixation_top2_accuracy.png", 1.0, 2 / 14),
    "stop_top1": ("STOP accuracy", "1.4_overall_stop_accuracy.png", 1.0, None),
    "choice_top1": ("Choice accuracy", "1.5_overall_choice_accuracy.png", 1.0, None),
    "terminal_stop_top1": ("Terminal STOP accuracy", "1.6_terminal_stop_accuracy.png", 1.0, None),
}


def dataset_name(group, condition, xixi_reference="Xixi5_dedup"):
    subject, batch = GROUPS[group]
    if condition == "pooled":
        return {"Xixi": xixi_reference, "Yaya": "Yaya20_dedup"}[subject]
    return f"{subject}_mask_{batch}-c{condition}_dedup"


def label(group, condition, dataset=None):
    return (
        (dataset or dataset_name(group, condition)).removesuffix("_dedup")
        if condition == "pooled"
        else f"c={condition}"
    )


def condition_label(group, condition, dataset=None):
    return label(group, condition, dataset)


def load_results(result_dir, seed, xixi_reference="Xixi5_dedup", *, datasets=None):
    results = {}
    for group in GROUPS:
        for condition in CONDITIONS:
            name = dataset_name(group, condition, xixi_reference)
            path = fit_path(result_dir, name, seed)
            if path.exists() and (datasets is None or name in datasets):
                result = load_result(path)
                results[group, condition] = result
    return results


def save(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def style(axes):
    for axis in np.ravel(axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)


def accuracy_interval(metrics, target, seed=1234):
    """Pooled accuracy with a pointwise 95% session-bootstrap interval."""
    parts = {
        "fixation_top1": ("fixation", 1),
        "fixation_top2": ("fixation", 2),
        "stop_top1": ("stop", 1),
        "terminal_stop_top1": ("terminal_stop", 1),
        "choice_top1": ("choice", 1),
    }
    part, rank = parts[target]
    hits = np.asarray(metrics[f"trial_{part}_hits{rank}"], dtype=float)
    counts = (
        np.ones_like(hits)
        if part == "choice"
        else np.asarray(metrics[f"trial_{part}_count"], dtype=float)
    )
    sessions, index = np.unique(metrics["sessions"], return_inverse=True)
    totals = np.bincount(index, weights=counts)
    successes = np.bincount(index, weights=hits)
    weights = np.random.default_rng(seed).multinomial(
        len(sessions), np.full(len(sessions), 1 / len(sessions)), size=1000
    )
    denominator = weights @ totals
    boot = np.divide(weights @ successes, denominator, out=np.full(1000, np.nan), where=denominator > 0)
    lower, upper = np.nanquantile(boot, [0.025, 0.975])
    return float(hits.sum() / counts.sum()), float(lower), float(upper)


def plot_event_accuracy(results, output, subset):
    figure, axes = plt.subplots(1, 3, figsize=(19, 5), layout="constrained", sharey=True)
    for axis, group in zip(axes, GROUPS):
        for condition in CONDITIONS:
            result = results.get((group, condition))
            if result is None:
                continue
            values = result[subset]["fixation_step_top1"][:10]
            axis.plot(
                np.arange(1, len(values) + 1),
                values,
                marker="o",
                markersize=3,
                color=COLOR,
                alpha=ALPHAS[condition],
                label=label(group, condition, result["dataset"]),
            )
        axis.set(title=group, xlabel="Fixation event", ylabel="Accuracy", ylim=(0, 1), xlim=(0.5, 10.5))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        if axis.lines:
            axis.legend(frameon=False, fontsize=9)
    figure.suptitle(f"Fixation top-1 accuracy · {subset}")
    style(axes)
    save(figure, output / "1.1_fixation_accuracy_by_event.png")


def plot_accuracy(results, output, target, seed, subset):
    title, filename, maximum, baseline = ACCURACIES[target]
    figure, axes = plt.subplots(1, 3, figsize=(19, 5), layout="constrained", sharey=True)
    for axis, group in zip(axes, GROUPS):
        conditions = [condition for condition in CONDITIONS if (group, condition) in results]
        for index, condition in enumerate(conditions):
            mean, lower, upper = accuracy_interval(results[group, condition][subset], target, seed)
            axis.bar(index, mean, color=COLOR, alpha=ALPHAS[condition], width=0.65)
            axis.vlines(index, lower, upper, color="#222222", linewidth=1.0)
            axis.hlines([lower, upper], index - 0.06, index + 0.06, color="#222222", linewidth=1.0)
            axis.text(
                index,
                max(mean, upper) + 0.015,
                f"{100 * mean:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ticks = [condition_label(group, c, results[group, c]["dataset"]) for c in conditions]
        axis.set(
            title=group,
            xticks=np.arange(len(ticks)),
            xticklabels=ticks,
            ylabel="Accuracy",
            ylim=(0, maximum),
        )
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        if baseline is not None:
            axis.axhline(baseline, color="#666666", linestyle=":", linewidth=1.0)
    figure.suptitle(title)
    figure.supxlabel(f"95% session-bootstrap intervals · {subset}", fontsize=9)
    style(axes)
    save(figure, output / filename)


def plot_observation(results, output):
    figure, axes = plt.subplots(1, 3, figsize=(19, 5), layout="constrained", sharey=True)
    for axis, group in zip(axes, GROUPS):
        for index, condition in enumerate(CONDITIONS):
            result = results.get((group, condition))
            if result is None:
                continue
            geometry = make_geometry(**result["config"]["task"])
            maximum = float(geometry.distances.max())
            distance = np.linspace(0, maximum, 301)
            color, line, marker = OBSERVATION_STYLES[condition]
            curve_label = (
                f"{label(group, condition, result['dataset'])} (reference)"
                if condition == "pooled"
                else f"c={condition}"
            )
            axis.plot(
                distance,
                observation_accuracy(distance, maximum, **parameters(result)),
                color=color,
                linestyle=line,
                linewidth=1.9,
                marker=marker,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.1,
                markevery=(12 * index, 65),
                label=curve_label,
            )
        axis.axhline(1 / 6, color="#777777", linestyle=":", linewidth=1.0)
        axis.set(title=group, xlabel="Task distance", ylabel="q(d)", ylim=(0, 1.1))
        axis.set_yticks(np.linspace(0, 1, 6))
        if axis.get_legend_handles_labels()[0]:
            axis.legend(frameon=False, fontsize=9, handlelength=3.2)
    figure.suptitle("Observation function")
    style(axes)
    save(figure, output / "2.1_observation_qd.png")


def plot_heatmaps(results, target, output, xixi_reference, subset):
    figure, axes = plt.subplots(
        3, len(CONDITIONS), figsize=(18, 11), layout="constrained", squeeze=False
    )
    size = {"fixation": 14, "stop": 2, "choice": 8}[target]
    labels = ["Continue", "Stop"] if target == "stop" else np.arange(1, size + 1)
    for row, group in enumerate(GROUPS):
        for column, condition in enumerate(CONDITIONS):
            axis = axes[row, column]
            result = results.get((group, condition))
            if result is None:
                axis.text(
                    0.5, 0.5, "No fitted result", ha="center", va="center", transform=axis.transAxes
                )
                axis.set_xticks([])
                axis.set_yticks([])
            else:
                rgb = np.asarray(to_rgb(COLOR))
                pale = 1 - ALPHAS[condition] * (1 - rgb)
                cmap = LinearSegmentedColormap.from_list(
                    "condition", [(1, 1, 1), tuple(pale), tuple(rgb)]
                )
                values = row_normalized(result[subset][f"{target}_confusion"])
                image = axis.imshow(values, vmin=0, vmax=1, cmap=cmap)
                axis.set_xticks(np.arange(size), labels, fontsize=7 if size > 2 else 9)
                axis.set_yticks(np.arange(size), labels, fontsize=7 if size > 2 else 9)
                axis.tick_params(length=0)
                figure.colorbar(image, ax=axis, shrink=0.7, ticks=[0, 0.5, 1])
            if row == 0:
                axis.set_title("Reference" if condition == "pooled" else f"c={condition}")
            if column == 0:
                axis.set_ylabel(f"{group}\nTrue")
            if row == len(GROUPS) - 1:
                axis.set_xlabel("Predicted")
    figure.suptitle(f"{target.capitalize()} prediction · {subset}")
    reference = xixi_reference.removesuffix("_dedup")
    figure.supxlabel(
        f"Reference column: {reference} for Xixi; the same Yaya20 reference for both Yaya batches.",
        fontsize=9,
    )
    index = {"fixation": 7, "stop": 8, "choice": 9}[target]
    save(figure, output / f"1.{index}_{target}_prediction_heatmaps.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIGURES / "baseline" / "summary")
    parser.add_argument("--subset", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--xixi-reference", choices=("Xixi5_dedup", "Xixi15_dedup"), default="Xixi5_dedup"
    )
    args = parser.parse_args()
    subset = args.subset
    output = args.output_dir / subset
    ensure_writable_destination(output)
    results = load_results(args.result_dir, args.seed, args.xixi_reference, datasets=args.datasets)
    if not results:
        parser.error("No matching baseline results")
    missing = set(args.datasets or ()) - {r["dataset"] for r in results.values()}
    if missing:
        parser.error(f"Missing results for {sorted(missing)}")
    rows = []
    for (group, condition), result in results.items():
        subject, batch = GROUPS[group]
        check_subset(result, dataset_name(group, condition, args.xixi_reference), subset, args.seed)
        row = dict(
            group=group,
            subset=subset,
            subject=subject,
            batch=batch,
            condition=condition,
            dataset=result["dataset"],
            seed=result["fit_seed"],
            device=result["device"],
            parameters=result["parameter_count"],
            best_epoch=result["best_epoch"],
            epochs=result["epochs"],
            validation_score=result["validation"]["selection_score"],
        )
        for key in (*ACCURACIES, "fixation_nll_mean", "stopping_time_nll_mean", "choice_nll_mean"):
            row[key] = result[subset][key]
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)
    plot_event_accuracy(results, output, subset)
    for target in ACCURACIES:
        plot_accuracy(results, output, target, args.seed, subset)
    plot_observation(results, output)
    for target in ("fixation", "stop", "choice"):
        plot_heatmaps(results, target, output, args.xixi_reference, subset)
    print(output)


if __name__ == "__main__":
    main()
