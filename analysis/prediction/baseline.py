#!/usr/bin/env python
"""Plot prediction, belief, observation and readout diagnostics for the final model."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import SubFigure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.data.splits import check_inputs
from uncertainty.experiments.registry import ensure_writable_destination
from uncertainty.experiments.integrity import check_state
from uncertainty.paths import FIGURES
from uncertainty.task import make_geometry
from uncertainty.data.datasets import load_dataset, make_tensors
from uncertainty.evaluation.metrics import evaluate_prediction
from uncertainty.evaluation.prediction import predict
from uncertainty.experiments.artifacts import (
    DATA_DIR,
    fit_path,
    fitted_datasets,
    load_result,
    restore_model,
)


def subplots(*args, figure=None, **kwargs):
    """Draw a standalone chart or embed the same axes in a comparison figure."""
    if figure is None:
        return plt.subplots(*args, **kwargs)
    kwargs.pop('figsize', None)
    kwargs.pop('layout', None)
    return figure, figure.subplots(*args, **kwargs)


def save(figure, path: Path, note: str = "") -> None:
    if note:
        figure.supxlabel(note, fontsize=9)
    if isinstance(figure, SubFigure):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    print(f"saved {path}", flush=True)


def observation_accuracy(
    distance: np.ndarray, maximum: float, q_near: float, a_far: float, gamma: float
) -> np.ndarray:
    base = np.clip(1.0 - distance / maximum, 0.0, 1.0)
    weight = a_far + (1.0 - a_far) * base**gamma
    return weight * q_near + (1.0 - weight) / 6.0


def observation_matrix(
    distance: float, maximum: float, confusion: np.ndarray, q_near: float, a_far: float, gamma: float
) -> np.ndarray:
    weight = a_far + (1.0 - a_far) * max(1.0 - distance / maximum, 0.0) ** gamma
    near = q_near * np.eye(6) + (1.0 - q_near) * confusion
    return weight * near + (1.0 - weight) / 6.0


def row_normalized(counts: np.ndarray) -> np.ndarray:
    denominator = counts.sum(axis=1, keepdims=True)
    return np.divide(
        counts, denominator, out=np.full(counts.shape, np.nan, dtype=float), where=denominator > 0
    )


def matrix(axis, values, title: str, xlabel: str, ylabel: str, labels=None) -> None:
    image = axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.set_xticks(
        np.arange(values.shape[1]), labels if labels is not None else np.arange(1, values.shape[1] + 1)
    )
    axis.set_yticks(
        np.arange(values.shape[0]), labels if labels is not None else np.arange(1, values.shape[0] + 1)
    )
    axis.figure.colorbar(image, ax=axis, shrink=0.78)
    if values.size <= 36:
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}" if np.isfinite(value) else "NA",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.55 else "#222222",
            )


def parameters(result: dict) -> dict:
    state = result["state_dict"]
    return {
        "q_near": float(state["belief.q_near"]),
        "a_far": float(state["belief.a_far"]),
        "gamma": float(np.exp(state["belief.log_gamma"])),
    }


def plot_parameters(result: dict, output: Path, *, subset, metrics) -> None:
    history = result["history"]
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(
        f"Selected-fit parameters\n{result['dataset']} | {subset} subset | seed {result['fit_seed']} | best epoch {result['best_epoch']}"
    )
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
    stop_loss_key = "stopping_time_nll_mean"
    curves = (
        ("selection_score", "#315b8a"),
        ("fixation_nll_mean", "#b54a3a"),
        (stop_loss_key, "#8f6bb1"),
        ("choice_nll_mean", "#42855b"),
    )
    for key, color in curves:
        axes[0, 0].plot(epochs, [row[f"validation_{key}"] for row in history], label=key, color=color)
    axes[0, 0].axvline(result["best_epoch"], color="gray", linestyle="--")
    axes[0, 0].set(title="Validation learning curves", xlabel="Epoch")
    axes[0, 0].legend(fontsize=8)

    values = parameters(result)
    axes[0, 1].barh(list(values), list(values.values()), color="#315b8a")
    axes[0, 1].set(title="Observation parameters", xlabel="Parameter value")

    accuracies = (
        ("fixation_top1", "#315b8a"),
        ("balanced_stop_top1", "#8f6bb1"),
        ("choice_top1", "#42855b"),
    )
    for key, color in accuracies:
        axes[1, 0].plot(epochs, [row[f"validation_{key}"] for row in history], label=key, color=color)
    axes[1, 0].axvline(result["best_epoch"], color="gray", linestyle="--")
    axes[1, 0].set(title="Validation accuracy", xlabel="Epoch", ylim=(0, 1))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].legend(fontsize=8)

    rows = [
        [f"{subset.title()} fixation top1", f"{metrics['fixation_top1']:.2%}"],
        [f"{subset.title()} balanced stop top1", f"{metrics['balanced_stop_top1']:.2%}"],
        [f"{subset.title()} terminal stop top1", f"{metrics['terminal_stop_top1']:.2%}"],
        [f"{subset.title()} choice top1", f"{metrics['choice_top1']:.2%}"],
        ["Stop", f"{result['stop_reason']} at {result['epochs']}"],
    ]
    axes[1, 1].axis("off")
    table = axes[1, 1].table(
        cellText=rows, cellLoc="left", bbox=[0.05, 0.12, 0.9, 0.76], colWidths=[0.55, 0.45]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    save(figure, output / "2.2_parameter_diagnostics.png", "Single seed; validation-selected epoch.")


def plot_predictions(metrics: dict, dataset: str, output: Path, *, subset, figure=None) -> None:
    figure, axes = subplots(2, 3, figsize=(16, 9), layout="constrained", figure=figure)
    figure.suptitle(f"Exploration prediction\n{dataset} | {subset} subset | teacher forcing")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)

    fixation_steps = np.arange(1, len(metrics["fixation_step_count"]) + 1)
    axes[0, 0].plot(
        fixation_steps,
        metrics["fixation_step_top1"],
        "o-",
        label=f"Top-1: {metrics['fixation_top1']:.2%}",
        color="#315b8a",
    )
    axes[0, 0].plot(
        fixation_steps,
        metrics["fixation_step_top2"],
        "o-",
        label=f"Top-2: {metrics['fixation_top2']:.2%}",
        color="#b54a3a",
    )
    axes[0, 0].axhline(1 / 14, color="#777777", linestyle=":", label="Chance: 1/14")
    axes[0, 0].set(
        xlabel="Actual fixation number", ylabel="Accuracy", ylim=(0, 1), title="Fixation prediction"
    )
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(fontsize=8)

    stop_steps = np.arange(len(metrics["stop_step_count"]))
    axes[0, 1].plot(
        stop_steps,
        metrics["stop_step_top1"],
        "o-",
        color="#8f6bb1",
        label=f"Balanced: {metrics['balanced_stop_top1']:.2%}",
    )
    axes[0, 1].set(xlabel="Belief state", ylabel="Accuracy", ylim=(0, 1), title="Stop prediction")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 1].legend(fontsize=8)

    axes[0, 2].bar(fixation_steps, metrics["fixation_step_count"], color="#315b8a", label="fixation")
    axes[0, 2].bar(stop_steps, metrics["stop_step_count"], color="#8f6bb1", alpha=0.5, label="stop")
    axes[0, 2].set(title="Prediction support", xlabel="Event / state", ylabel="Predictions")
    axes[0, 2].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 2].legend(fontsize=8)

    counts = metrics["fixation_confusion"].sum(axis=1)
    proportions = counts / counts.sum()
    bars = axes[1, 0].bar(np.arange(1, 15), proportions, color="#315b8a")
    axes[1, 0].bar_label(
        bars,
        labels=[f"{share:.1%}\n({count:,})" for share, count in zip(proportions, counts)],
        fontsize=7,
    )
    axes[1, 0].set(title="Observed fixations by node", xlabel="Node", ylabel="Share")
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_xticks(np.arange(1, 15))

    matrix(
        axes[1, 1],
        row_normalized(metrics["fixation_confusion"]),
        "Fixation top-1 predictions",
        "Predicted node",
        "Observed node",
    )
    matrix(
        axes[1, 2],
        row_normalized(metrics["stop_confusion"]),
        "Stop top-1 predictions",
        "Predicted",
        "Observed",
        labels=["Continue", "Stop"],
    )
    save(
        figure,
        output / "1.1_prediction_diagnostics.png",
        f"Validation-selected checkpoint · {subset} subset",
    )


def plot_stop_probabilities(prediction, trials, output: Path, *, subset, figure=None) -> None:
    lengths = trials.lengths
    probabilities = prediction.stop_probabilities[..., 1]
    steps = np.arange(probabilities.shape[1])
    empirical, predicted, terminal_accuracy = [], [], []
    for step in steps:
        active = lengths >= step
        terminal = lengths == step
        empirical.append(float(terminal.sum() / active.sum()))
        predicted.append(float(probabilities[active, step].mean()))
        terminal_accuracy.append(
            float((probabilities[terminal, step] > 0.5).mean()) if terminal.any() else np.nan
        )
    figure, axes = subplots(1, 2, figsize=(13, 5), layout="constrained", figure=figure)
    axes[0].plot(steps, empirical, "ko-", label="Observed stop frequency")
    axes[0].plot(steps, predicted, "o-", color="#315b8a", label="Mean predicted probability")
    axes[0].set(title="Exploration: stop probability", ylabel="Probability")
    axes[0].legend(fontsize=8)
    axes[1].plot(steps, terminal_accuracy, "o-", color="#8f6bb1")
    axes[1].set(title="Exploration: terminal stop top1", ylabel="Accuracy")
    for axis in axes:
        axis.set(xlabel="Completed fixations", ylim=(0, 1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.2)
    save(
        figure, output / "1.2_stop_probability_diagnostics.png", f"Observed histories · {subset} subset"
    )


def bootstrap_mean(values: np.ndarray, rng, draws: int = 1000):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    samples = np.empty((draws, values.shape[1]), dtype=float)
    for start in range(0, draws, 200):
        stop = min(start + 200, draws)
        index = rng.integers(0, len(values), size=(stop - start, len(values)))
        samples[start:stop] = values[index].mean(axis=1)
    return values.mean(axis=0), *np.quantile(samples, (0.025, 0.975), axis=0)


def belief_metrics(prediction, trials) -> dict:
    rng = np.random.default_rng(20260914)
    beliefs = prediction.beliefs
    entropy = -(beliefs * np.log(np.maximum(beliefs, 1e-300))).sum(-1) / math.log(6)
    states = trials.max_fixations + 1
    overall, low, high, node_mean, count = [], [], [], [], []
    for state in range(states):
        present = np.ones(trials.trial_count, dtype=bool) if state < 1 else trials.lengths >= state
        sample = entropy[present, state]
        mean, lower, upper = bootstrap_mean(sample.mean(axis=1), rng)
        overall.append(mean[0])
        low.append(lower[0])
        high.append(upper[0])
        node_mean.append(sample.mean(axis=0))
        count.append(int(present.sum()))
    rows = np.flatnonzero(trials.lengths > 0)
    terminal = beliefs[rows, trials.lengths[rows]]
    truth = trials.node_values[rows].astype(int) - 1
    terminal_mean = np.full((6, 6), np.nan)
    terminal_std = np.full((6, 6), np.nan)
    for value in range(6):
        sample = terminal[truth == value]
        if len(sample):
            terminal_mean[value] = sample.mean(axis=0)
            terminal_std[value] = sample.std(axis=0)
    return {
        "overall_mean": np.asarray(overall),
        "overall_low": np.asarray(low),
        "overall_high": np.asarray(high),
        "node_mean": np.asarray(node_mean),
        "state_count": np.asarray(count),
        "terminal_mean": terminal_mean,
        "terminal_std": terminal_std,
    }


def plot_beliefs(values: dict, dataset: str, output: Path, *, subset) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(f"Categorical belief dynamics\n{dataset} | {subset} subset")
    states = np.arange(len(values["overall_mean"]))
    labels = ["Center"] + [f"F{i}" for i in range(1, len(states))]
    axes[0, 0].plot(states, values["overall_mean"], "o-", color="#315b8a")
    axes[0, 0].fill_between(
        states, values["overall_low"], values["overall_high"], color="#315b8a", alpha=0.18
    )
    axes[0, 0].set(title="Mean entropy across all 14 nodes", ylabel="Entropy / log(6)", ylim=(0, 1.02))
    axes[0, 0].set_xticks(states, labels, rotation=45)
    image = axes[0, 1].imshow(values["node_mean"].T, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    axes[0, 1].set(title="Mean entropy at each node", ylabel="Node ID", xlabel="Belief state")
    axes[0, 1].set_yticks(np.arange(14), np.arange(1, 15))
    axes[0, 1].set_xticks(states, labels, rotation=45)
    figure.colorbar(image, ax=axes[0, 1], shrink=0.8)
    matrix(
        axes[1, 0],
        values["terminal_mean"],
        "Belief after trial's last fixation",
        "Belief value",
        "True value",
        labels=np.arange(1, 7),
    )
    axes[1, 1].bar(states, values["state_count"], color="#315b8a")
    axes[1, 1].set(title="Trial support at each belief state", xlabel="Belief state", ylabel="Trials")
    axes[1, 1].set_xticks(states, labels, rotation=45)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, output / "4.1_belief_diagnostics.png", "Shading is a 95% trial-bootstrap interval.")


def plot_observation(result: dict, output: Path, *, figure=None) -> None:
    p = parameters(result)
    confusion = np.asarray(result["config"]["model"]["belief"]["confusion"], dtype=float)
    figure, axes = subplots(2, 2, figsize=(13, 9), layout="constrained", figure=figure)
    figure.suptitle(f"Categorical observation model\n{result['dataset']} | seed {result['fit_seed']}")
    maximum = float(make_geometry(**result["config"]["task"]).distances.max())
    distances = np.linspace(0, maximum, 201)
    axes[0, 0].plot(distances, observation_accuracy(distances, maximum, **p), color="#315b8a")
    axes[0, 0].axhline(1 / 6, color="#777777", linestyle=":")
    axes[0, 0].set(
        title="Probability of perceiving the correct value",
        xlabel="Task distance",
        ylabel="q(d)",
        ylim=(0, 1),
    )
    for axis, distance, title in zip(
        axes.flat[1:],
        (0, maximum / 2, maximum),
        ("At fixation", "Half maximum distance", "Maximum distance"),
    ):
        matrix(
            axis,
            observation_matrix(distance, maximum, confusion, **p),
            f"{title}: d={distance:.3f}",
            "True value",
            "Perceived value",
            labels=np.arange(1, 7),
        )
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, output / "2.1_observation_diagnostics.png", "Single validation-selected checkpoint.")


GLOBAL_BLOCKS = (
    ("value", slice(0, 14), np.arange(1, 15)),
    ("uncertainty", slice(14, 28), np.arange(1, 15)),
    ("previous fixation", slice(28, 43), np.arange(0, 15)),
)


def heatmap_weights(axis, values: np.ndarray, title: str, xlabels, ylabels, limit: float):
    image = axis.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("output")
    axis.set_ylabel("input")
    axis.set_xticks(np.arange(len(xlabels)), xlabels, fontsize=7, rotation=90 if len(xlabels) > 8 else 0)
    axis.set_yticks(np.arange(len(ylabels)), ylabels, fontsize=7)
    axis.tick_params(length=0)
    return image


def plot_input_weights(result: dict, output: Path) -> None:
    state = result["state_dict"]
    matrices = [("fixation", state["fixation_head.weight"].T), ("choice", state["choice_head.weight"].T)]
    figure, axes = plt.subplots(
        3, len(matrices), figsize=(5 * len(matrices), 11), layout="constrained", squeeze=False
    )
    figure.suptitle(f"Decision input weights\n{result['dataset']} | seed {result['fit_seed']}")
    for column, (name, weights) in enumerate(matrices):
        limit = max(float(np.abs(weights).max()), 1e-12)
        labels = np.arange(1, weights.shape[1] + 1)
        for row, (block_name, block, ylabels) in enumerate(GLOBAL_BLOCKS):
            if block.start >= weights.shape[0]:
                axes[row, column].set_axis_off()
                continue
            image = heatmap_weights(
                axes[row, column],
                weights[block],
                f"{block_name}: {name}",
                labels,
                ylabels,
                limit,
            )
            figure.colorbar(image, ax=axes[row, column], shrink=0.75)
    save(figure, output / "2.3_readout_weights.png")


def plot_stop_weights(result: dict, output: Path) -> None:
    state = result["state_dict"]
    inputs = state["stop_encoder.0.weight"].T
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    limit = max(float(np.abs(inputs).max()), 1e-12)
    for axis, weights, title in (
        (axes[0, 0], inputs[:14], "STOP: node value weights"),
        (axes[0, 1], inputs[14:], "STOP: node entropy weights"),
    ):
        image = heatmap_weights(axis, weights, title, np.arange(1, 17), np.arange(1, 15), limit)
        axis.set(xlabel="Hidden unit", ylabel="Node")
        figure.colorbar(image, ax=axis, shrink=0.8)
    output_difference = state["stop_head.weight"][1] - state["stop_head.weight"][0]
    for axis, values, title in (
        (axes[1, 0], state["stop_encoder.0.bias"], "Hidden biases"),
        (axes[1, 1], output_difference, "STOP minus CONTINUE output weights"),
    ):
        axis.bar(np.arange(1, 17), values, color="#315b8a")
        axis.axhline(0, color="#777777", linewidth=0.7)
        axis.set(title=title, xlabel="Hidden unit", ylabel="Weight")
        axis.set_xticks(np.arange(1, 17))
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, output / "2.4_stop_weights.png")


def plot_readout(result: dict, output: Path) -> None:
    plot_input_weights(result, output)
    plot_stop_weights(result, output)


def check_subset(result, dataset, subset, seed):
    if result["dataset"] != dataset or result["fit_seed"] != seed:
        raise ValueError("Unexpected baseline dataset or seed")
    if subset not in ("train", "validation", "test") or subset not in result:
        raise ValueError(f"No saved {subset} metrics for {dataset}")
    if subset == "test" and result.get("evaluation_stage", "test_finalized") != "test_finalized":
        raise ValueError("Held-out evaluation has not been finalized")


def plot_one(
    result_dir: Path, figure_dir: Path, dataset: str, device: str, subset: str, fit_seed: int = 1234
) -> dict:
    result = load_result(fit_path(result_dir, dataset, fit_seed))
    check_subset(result, dataset, subset, fit_seed)
    output = figure_dir / subset / dataset
    ensure_writable_destination(output)
    prepared = load_dataset(
        dataset, result["config"], split={subset: result["split"][subset]}, subsets_to_load=(subset,)
    )
    check_inputs(result, {dataset: prepared})
    part = prepared["subsets"][subset]
    np.testing.assert_array_equal(part["trials"].trial_ids, result[subset]["trial_ids"])
    model = restore_model(result, device)
    check_state(model, result["state_dict"], result.get("state_sha256"))
    tensors = make_tensors(prepared, result["config"], device)
    prediction = predict(model, tensors[subset], result["config"]["training"]["batch_size"])
    metrics = result[subset]
    if subset != "test":
        metrics = evaluate_prediction(prediction, part["trials"], prepared["geometry"], part["sessions"])
    plot_parameters(result, output, subset=subset, metrics=metrics)
    plot_predictions(metrics, dataset, output, subset=subset)
    plot_stop_probabilities(prediction, part["trials"], output, subset=subset)
    plot_beliefs(belief_metrics(prediction, part["trials"]), dataset, output, subset=subset)
    plot_observation(result, output)
    plot_readout(result, output)
    return {"dataset": dataset, "result": result, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--result-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURES / "baseline")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--subset", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--fit-seed", type=int, default=1234)
    args = parser.parse_args(argv)
    if args.datasets is None:
        args.datasets = fitted_datasets(args.result_dir, args.fit_seed)
    torch.set_num_threads(1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    for dataset in dict.fromkeys(args.datasets):
        plot_one(args.result_dir, args.figure_dir, dataset, args.device, args.subset, args.fit_seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
