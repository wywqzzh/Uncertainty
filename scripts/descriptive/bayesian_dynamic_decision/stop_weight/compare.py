#!/usr/bin/env python
"""Compare held-out predictions and stochastic fixation counts across STOP weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.common import (
    load_dataset, load_result, make_tensors, predict, restore_model,
)


def load_item(directory: Path, dataset: str, seed: int) -> dict:
    result = load_result(directory / "data" / dataset / f"{dataset}_seed-{seed}.joblib")
    mechanism = joblib.load(directory / "mechanism_comparison" / "data" / dataset / "mechanism_metrics.joblib")
    return {"result": result, "mechanism": mechanism,
            "alpha": result["config"]["training"].get("stop_continue_weight", 0.5)}


def probabilities(item: dict, source: str, maximum: int) -> np.ndarray:
    counts = item["mechanism"]["fixation_counts"]
    counts = counts.loc[counts.source == source].set_index("fixation_count")
    return counts.probability.reindex(range(maximum + 1), fill_value=0.).to_numpy()


def input_label(result: dict) -> str:
    model = result["config"]["model"]
    return "path" if model.get("path_features", False) else model.get("stop_input", "state")


def summarize(items: list[dict]) -> pd.DataFrame:
    rows = []
    for item in items:
        result = item["result"]
        summaries = item["mechanism"]["summary"].set_index("source")
        maximum = int(item["mechanism"]["fixation_counts"].fixation_count.max())
        real = probabilities(item, "real", maximum)
        simulated = probabilities(item, "model", maximum)
        rows.append({
            "alpha": item["alpha"],
            "stop_input": result["config"]["model"].get("stop_input", "state"),
            "input_features": input_label(result),
            "best_epoch": result["best_epoch"],
            "epochs": result["epochs"],
            "test_fixation_top1": result["test"]["fixation_top1"],
            "test_stop_top1": result["test"]["stop_top1"],
            "test_continue_top1": result["test"]["continue_top1"],
            "test_terminal_stop_top1": result["test"]["terminal_stop_top1"],
            "test_choice_top1": result["test"]["choice_top1"],
            "test_stopping_time_nll": result["test"]["stop_nll"] / result["test"]["trial_count"],
            "validation_stop_nll_mean": result["validation"]["stop_nll_mean"],
            "real_mean": summaries.loc["real", "fixation_count_mean"],
            "real_std": summaries.loc["real", "fixation_count_std"],
            "real_zero_fraction": real[0],
            "real_one_fraction": real[1],
            "simulated_mean": summaries.loc["model", "fixation_count_mean"],
            "simulated_std": summaries.loc["model", "fixation_count_std"],
            "simulated_zero_fraction": simulated[0],
            "simulated_one_fraction": simulated[1],
            "simulated_mode": int(simulated.argmax()),
            "simulated_tail_ge10": simulated[10:].sum(),
            "real_tail_ge10": real[10:].sum(),
            "simulated_cap30_fraction": simulated[30:].sum(),
            "wasserstein_distance": np.abs(np.cumsum(real) - np.cumsum(simulated)).sum(),
            "total_variation_distance": 0.5 * np.abs(real - simulated).sum(),
        })
    return pd.DataFrame(rows)


def plot_accuracy(summary: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained", sharey=True)
    metrics = (
        ("test_fixation_top1", "Exploration: fixation top1"),
        ("test_stop_top1", "Exploration: stop top1"),
        ("test_terminal_stop_top1", "Exploration: terminal stop top1"),
        ("test_choice_top1", "Choice: top1"),
    )
    labels = [f"{row.input_features}\nα={row.alpha:g}" for row in summary.itertuples()]
    colors = plt.get_cmap("tab10")(np.arange(len(summary)))
    for axis, (key, title) in zip(axes, metrics):
        bars = axis.bar(labels, summary[key], color=colors)
        axis.bar_label(bars, labels=[f"{value * 100:.1f}" for value in summary[key]], padding=3, fontsize=8)
        axis.tick_params(axis="x", labelsize=8)
        axis.set(title=title, ylim=(0, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Test accuracy")
    figure.savefig(output / "1_test_accuracy.png", dpi=180)
    plt.close(figure)


def plot_counts(items: list[dict], output: Path) -> None:
    maximum = max(int(item["mechanism"]["fixation_counts"].fixation_count.max()) for item in items)
    steps = np.arange(maximum + 1)
    figure, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    axis.plot(steps, probabilities(items[0], "real", maximum), "o-", color="#222222", label="Real")
    colors = plt.get_cmap("tab10")(np.arange(len(items)))
    for item, color in zip(items, colors):
        axis.plot(steps, probabilities(item, "model", maximum), "o-", color=color,
                  label=f"{input_label(item['result'])}, α={item['alpha']:g}", markersize=4)
    axis.set(title="Fixation count distribution", xlabel="Fixation count", ylabel="Probability")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=.2)
    axis.legend(frameon=False)
    figure.savefig(output / "2_fixation_count_distribution.png", dpi=180)
    plt.close(figure)


def plot_count_panels(items: list[dict], output: Path) -> None:
    maximum = max(int(item["mechanism"]["fixation_counts"].fixation_count.max()) for item in items)
    steps = np.arange(maximum + 1)
    candidates = items[1:]
    rows = (len(candidates) + 2) // 3
    figure, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows), sharex=True, sharey=True,
                                squeeze=False, layout="constrained")
    for axis, item in zip(axes.flat, candidates):
        axis.plot(steps, probabilities(item, "real", maximum), "o-", color="#222222", label="Real", markersize=3)
        axis.plot(steps, probabilities(items[0], "model", maximum), "--", color="#999999", label="Previous model")
        label = "Path features" if input_label(item["result"]) == "path" else "Belief-only STOP"
        axis.plot(steps, probabilities(item, "model", maximum), "o-", color="#315b8a", label=label, markersize=3)
        axis.set_title(f"α={item['alpha']:g}")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=.2)
    for axis in axes.flat[len(candidates):]:
        axis.axis("off")
    axes[0, 0].legend(frameon=False, fontsize=9)
    figure.supxlabel("Fixation count")
    figure.supylabel("Probability")
    figure.suptitle("Fixation count distribution")
    figure.savefig(output / "4_fixation_count_by_alpha.png", dpi=180)
    plt.close(figure)


def summarize_early_stop(items: list[dict]) -> pd.DataFrame:
    """Use true held-out histories to separate early hazard from simulation error."""
    rows = []
    for item in items:
        result = item["result"]
        config = result["config"]
        prepared = load_dataset(result["dataset"], config, split=result["split"])
        tensors = make_tensors(prepared, config, "cpu")["test"]
        model = restore_model(result)
        prediction = predict(model, tensors, config["training"]["batch_size"])
        lengths = tensors.lengths.numpy()
        for step in range(min(11, prediction.stop_probabilities.shape[1])):
            active = lengths >= step
            rows.append({
                "stop_input": config["model"].get("stop_input", "state"),
                "input_features": input_label(result),
                "alpha": item["alpha"],
                "fixation_count": step,
                "state_count": int(active.sum()),
                "empirical_stop_probability": float((lengths[active] == step).mean()),
                "mean_predicted_stop_probability": float(prediction.stop_probabilities[active, step, 1].mean()),
            })
    return pd.DataFrame(rows)


def plot_early_stop(summary: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5.5), layout="constrained")
    groups = summary.groupby(["input_features", "alpha"], sort=False)
    colors = plt.get_cmap("tab10")(np.arange(len(groups)))
    first = next(iter(groups))[1]
    axis.plot(first.fixation_count, first.empirical_stop_probability, "o-", color="#222222", label="Real")
    for ((stop_input, alpha), group), color in zip(groups, colors):
        axis.plot(group.fixation_count, group.mean_predicted_stop_probability, "o-", color=color,
                  label=f"{stop_input}, α={alpha:g}")
    axis.set(title="Stop probability on true histories", xlabel="Completed fixations", ylabel="Stop probability")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(alpha=.2)
    axis.legend(frameon=False)
    figure.savefig(output / "3_early_stop_probability.png", dpi=180)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_bhv-c0.0625_dedup")
    parser.add_argument("--result-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_belief_stop")
    parser.add_argument("--baseline-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_linear")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.7, 0.74, 0.78, 0.82, 0.86, 0.9])
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    items = [load_item(args.baseline_dir, args.dataset, args.seed)]
    items.extend(load_item(args.result_dir / f"alpha-{weight:g}", args.dataset, args.seed) for weight in args.weights)
    summary = summarize(items)
    data = args.result_dir / "comparison" / "data" / args.dataset
    figures = args.result_dir / "comparison" / "figs" / args.dataset
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(data / "summary.csv", index=False)
    plot_accuracy(summary, figures)
    plot_counts(items, figures)
    plot_count_panels(items, figures)
    early_stop = summarize_early_stop(items)
    early_stop.to_csv(data / "early_stop_probability.csv", index=False)
    plot_early_stop(early_stop, figures)
    print(summary.to_string(index=False), flush=True)
    print(figures, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
