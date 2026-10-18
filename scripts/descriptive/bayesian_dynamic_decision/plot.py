#!/usr/bin/env python
"""Plot static-raw-eye style diagnostics for Bayesian dynamic decision readout fits."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    RESULT_DIR,
    evaluate_prediction,
    load_dataset,
    load_result,
    make_tensors,
    predict,
    restore_model,
)


def save(figure, path: Path, note: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if note:
        figure.supxlabel(note, fontsize=9)
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)
    print(f"saved {path}", flush=True)


def best_result(result_dir: Path, dataset: str) -> dict:
    paths = sorted((result_dir / "data" / dataset).glob(f"{dataset}_seed-*.joblib"))
    results = [load_result(path) for path in paths]
    return min(results, key=lambda result: (result["validation"]["selection_score"], result["fit_seed"]))


def observation_accuracy(distance: np.ndarray, maximum: float, q_near: float, a_far: float, gamma: float) -> np.ndarray:
    base = np.clip(1.0 - distance / maximum, 0.0, 1.0)
    weight = a_far + (1.0 - a_far) * base ** gamma
    return weight * q_near + (1.0 - weight) / 6.0


def observation_matrix(distance: float, maximum: float, confusion: np.ndarray, q_near: float, a_far: float, gamma: float) -> np.ndarray:
    weight = a_far + (1.0 - a_far) * max(1.0 - distance / maximum, 0.0) ** gamma
    near = q_near * np.eye(6) + (1.0 - q_near) * confusion
    return weight * near + (1.0 - weight) / 6.0


def row_normalized(counts: np.ndarray) -> np.ndarray:
    denominator = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, denominator, out=np.full(counts.shape, np.nan, dtype=float), where=denominator > 0)


def matrix(axis, values, title: str, xlabel: str, ylabel: str, labels=None) -> None:
    image = axis.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.set_xticks(np.arange(values.shape[1]), labels if labels is not None else np.arange(1, values.shape[1] + 1))
    axis.set_yticks(np.arange(values.shape[0]), labels if labels is not None else np.arange(1, values.shape[0] + 1))
    axis.figure.colorbar(image, ax=axis, shrink=.78)
    if values.size <= 36:
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            axis.text(column, row, f"{value:.2f}" if np.isfinite(value) else "NA",
                      ha="center", va="center", fontsize=8,
                      color="white" if value > .55 else "#222222")


def parameters(result: dict) -> dict:
    state = result["state_dict"]
    return {
        "q_near": float(state["belief.q_near"]),
        "a_far": float(state["belief.a_far"]),
        "gamma": float(np.exp(state["belief.log_gamma"])),
    }


def plot_parameters(result: dict, output: Path) -> None:
    history = result["history"]
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(f"Selected-fit parameters\n{result['dataset']} | seed {result['fit_seed']} | best epoch {result['best_epoch']}")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.2)
    stop_loss_key = "stopping_time_nll_mean"
    curves = (("selection_score", "#315b8a"), ("fixation_nll_mean", "#b54a3a"),
              (stop_loss_key, "#8f6bb1"), ("choice_nll_mean", "#42855b"))
    for key, color in curves:
        axes[0, 0].plot(epochs, [row[f"validation_{key}"] for row in history], label=key, color=color)
    axes[0, 0].axvline(result["best_epoch"], color="gray", linestyle="--")
    axes[0, 0].set(title="Validation learning curves", xlabel="Epoch")
    axes[0, 0].legend(fontsize=8)

    values = parameters(result)
    axes[0, 1].barh(list(values), list(values.values()), color="#315b8a")
    axes[0, 1].set(title="Observation parameters", xlabel="Parameter value")

    accuracies = (("fixation_top1", "#315b8a"), ("balanced_stop_top1", "#8f6bb1"), ("choice_top1", "#42855b"))
    for key, color in accuracies:
        axes[1, 0].plot(epochs, [row[f"validation_{key}"] for row in history], label=key, color=color)
    axes[1, 0].axvline(result["best_epoch"], color="gray", linestyle="--")
    axes[1, 0].set(title="Validation accuracy", xlabel="Epoch", ylim=(0, 1))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].legend(fontsize=8)

    rows = [
        ["Train fixation top1", f"{result['train']['fixation_top1']:.2%}"],
        ["Validation fixation top1", f"{result['validation']['fixation_top1']:.2%}"],
        ["Test fixation top1", f"{result['test']['fixation_top1']:.2%}"],
        ["Test balanced stop top1", f"{result['test']['balanced_stop_top1']:.2%}"],
        ["Test terminal stop top1", f"{result['test']['terminal_stop_top1']:.2%}"],
        ["Test choice top1", f"{result['test']['choice_top1']:.2%}"],
        ["Stop", f"{result['stop_reason']} at {result['epochs']}"],
    ]
    axes[1, 1].axis("off")
    table = axes[1, 1].table(cellText=rows, cellLoc="left", bbox=[.05, .12, .9, .76], colWidths=[.55, .45])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    save(figure, output / "parameter_diagnostics.png", "Single seed; validation-selected epoch.")


def plot_predictions(metrics: dict, dataset: str, output: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    figure.suptitle(f"Exploration prediction\n{dataset} | test subset | teacher forcing")
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)

    fixation_steps = np.arange(1, len(metrics["fixation_step_count"]) + 1)
    axes[0, 0].plot(fixation_steps, metrics["fixation_step_top1"], "o-",
                    label=f"Top-1: {metrics['fixation_top1']:.2%}", color="#315b8a")
    axes[0, 0].plot(fixation_steps, metrics["fixation_step_top2"], "o-",
                    label=f"Top-2: {metrics['fixation_top2']:.2%}", color="#b54a3a")
    axes[0, 0].axhline(1 / 14, color="#777777", linestyle=":", label="Chance: 1/14")
    axes[0, 0].set(xlabel="Actual fixation number", ylabel="Accuracy", ylim=(0, 1), title="Fixation prediction")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].legend(fontsize=8)

    stop_steps = np.arange(len(metrics["stop_step_count"]))
    axes[0, 1].plot(stop_steps, metrics["stop_step_top1"], "o-", color="#8f6bb1",
                    label=f"Balanced: {metrics['balanced_stop_top1']:.2%}")
    axes[0, 1].set(xlabel="Belief state", ylabel="Accuracy", ylim=(0, 1), title="Stop prediction")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 1].legend(fontsize=8)

    axes[0, 2].bar(fixation_steps, metrics["fixation_step_count"], color="#315b8a", label="fixation")
    axes[0, 2].bar(stop_steps, metrics["stop_step_count"], color="#8f6bb1", alpha=.5, label="stop")
    axes[0, 2].set(title="Prediction support", xlabel="Event / state", ylabel="Predictions")
    axes[0, 2].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 2].legend(fontsize=8)

    counts = metrics["fixation_confusion"].sum(axis=1)
    proportions = counts / counts.sum()
    bars = axes[1, 0].bar(np.arange(1, 15), proportions, color="#315b8a")
    axes[1, 0].bar_label(bars, labels=[f"{share:.1%}\n({count:,})" for share, count in zip(proportions, counts)], fontsize=7)
    axes[1, 0].set(title="Observed fixations by node", xlabel="Node", ylabel="Share")
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_xticks(np.arange(1, 15))

    matrix(axes[1, 1], row_normalized(metrics["fixation_confusion"]),
           "Fixation top-1 predictions", "Predicted node", "Observed node")
    matrix(axes[1, 2], row_normalized(metrics["stop_confusion"]),
           "Stop top-1 predictions", "Predicted", "Observed", labels=["Continue", "Stop"])
    save(figure, output / "prediction_diagnostics.png", "Single best checkpoint; test subset only.")


def plot_stop_probabilities(prediction, trials, output: Path) -> None:
    lengths = trials.lengths
    probabilities = prediction.stop_probabilities[..., 1]
    steps = np.arange(probabilities.shape[1])
    empirical, predicted, terminal_accuracy = [], [], []
    for step in steps:
        active = lengths >= step
        terminal = lengths == step
        empirical.append(float(terminal.sum() / active.sum()))
        predicted.append(float(probabilities[active, step].mean()))
        terminal_accuracy.append(float((probabilities[terminal, step] > .5).mean()) if terminal.any() else np.nan)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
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
        axis.grid(alpha=.2)
    save(figure, output / "stop_probability_diagnostics.png", "Actual histories; valid states only.")


def bootstrap_mean(values: np.ndarray, rng, draws: int = 1000):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    samples = np.empty((draws, values.shape[1]), dtype=float)
    for start in range(0, draws, 200):
        stop = min(start + 200, draws)
        index = rng.integers(0, len(values), size=(stop - start, len(values)))
        samples[start:stop] = values[index].mean(axis=1)
    return values.mean(axis=0), *np.quantile(samples, (.025, .975), axis=0)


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


def plot_beliefs(values: dict, dataset: str, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(f"Categorical belief dynamics\n{dataset} | test subset")
    states = np.arange(len(values["overall_mean"]))
    labels = ["Center"] + [f"F{i}" for i in range(1, len(states))]
    axes[0, 0].plot(states, values["overall_mean"], "o-", color="#315b8a")
    axes[0, 0].fill_between(states, values["overall_low"], values["overall_high"], color="#315b8a", alpha=.18)
    axes[0, 0].set(title="Mean entropy across all 14 nodes", ylabel="Entropy / log(6)", ylim=(0, 1.02))
    axes[0, 0].set_xticks(states, labels, rotation=45)
    image = axes[0, 1].imshow(values["node_mean"].T, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    axes[0, 1].set(title="Mean entropy at each node", ylabel="Node ID", xlabel="Belief state")
    axes[0, 1].set_yticks(np.arange(14), np.arange(1, 15))
    axes[0, 1].set_xticks(states, labels, rotation=45)
    figure.colorbar(image, ax=axes[0, 1], shrink=.8)
    matrix(axes[1, 0], values["terminal_mean"], "Belief after trial's last fixation", "Belief value", "True value", labels=np.arange(1, 7))
    axes[1, 1].bar(states, values["state_count"], color="#315b8a")
    axes[1, 1].set(title="Trial support at each belief state", xlabel="Belief state", ylabel="Trials")
    axes[1, 1].set_xticks(states, labels, rotation=45)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, output / "belief_diagnostics.png", "Shading is a 95% trial-bootstrap interval.")


def plot_observation(result: dict, output: Path) -> None:
    p = parameters(result)
    confusion = np.asarray(result["config"]["model"]["belief"]["confusion"], dtype=float)
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle(f"Categorical observation model\n{result['dataset']} | seed {result['fit_seed']}")
    maximum = float(load_dataset(result["dataset"], result["config"], trial_limit=1)["geometry"].distances.max())
    distances = np.linspace(0, maximum, 201)
    axes[0, 0].plot(distances, observation_accuracy(distances, maximum, **p), color="#315b8a")
    axes[0, 0].axhline(1 / 6, color="#777777", linestyle=":")
    axes[0, 0].set(title="Probability of perceiving the correct value", xlabel="Task distance", ylabel="q(d)", ylim=(0, 1))
    for axis, distance, title in zip(axes.flat[1:], (0, maximum / 2, maximum), ("At fixation", "Half maximum distance", "Maximum distance")):
        matrix(axis, observation_matrix(distance, maximum, confusion, **p), f"{title}: d={distance:.3f}", "True value", "Perceived value", labels=np.arange(1, 7))
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    save(figure, output / "observation_diagnostics.png", "Single validation-selected checkpoint.")


GLOBAL_BLOCKS = (
    ("value", slice(0, 14), np.arange(1, 15)),
    ("uncertainty", slice(14, 28), np.arange(1, 15)),
    ("previous fixation", slice(28, 43), np.arange(0, 15)),
)
LOCAL_FEATURES = (
    "value",
    "uncertainty",
    "-distance",
    "target side",
    "switch side",
    "class 0",
    "class 1",
    "class 2",
    "tree distance",
    "descendant",
    "ancestor",
    "same level",
    "vertical left",
    "vertical right",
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


def plot_global_linear_weights(result: dict, output: Path) -> None:
    state = result["state_dict"]
    names = ["fixation", "choice"] if result["config"]["model"].get("choice_readout", "shared") == "shared" else ["fixation"]
    matrices = [(name, state[f"{name}_head.weight"].T) for name in names]
    figure, axes = plt.subplots(3, len(matrices), figsize=(5 * len(matrices), 11), layout="constrained", squeeze=False)
    figure.suptitle(f"linear readout weights\n{result['dataset']} | seed {result['fit_seed']}")
    for column, (name, weights) in enumerate(matrices):
        limit = max(float(np.abs(weights).max()), 1e-12)
        labels = np.arange(1, weights.shape[1] + 1)
        for row, (block_name, block, ylabels) in enumerate(GLOBAL_BLOCKS):
            image = heatmap_weights(
                axes[row, column],
                weights[block],
                f"{block_name}: {name}",
                labels,
                ylabels,
                limit,
            )
            figure.colorbar(image, ax=axes[row, column], shrink=.75)
    save(figure, output / "readout_weights.png")


def plot_local_weights(result: dict, output: Path) -> None:
    state = result["state_dict"]
    local = state["fixation_head.weight"].reshape(-1)
    names = ["choice"] if result["config"]["model"].get("choice_readout", "shared") == "shared" else []
    matrices = [(name, state[f"{name}_head.weight"].T) for name in names]
    figure, axes = plt.subplots(3, len(matrices) + 1, figsize=(5 * (len(matrices) + 1), 11), layout="constrained", squeeze=False)
    figure.suptitle(f"local readout weights\n{result['dataset']} | seed {result['fit_seed']}")

    axis = axes[0, 0]
    colors = np.where(local >= 0, "#b54a3a", "#315b8a")
    axis.bar(np.arange(len(local)), local, color=colors)
    axis.axhline(0, color="#555555", linewidth=1)
    axis.set_title("fixation: local features", fontsize=10)
    axis.set_ylabel("weight")
    axis.set_xticks(np.arange(len(local)), LOCAL_FEATURES, rotation=75, ha="right", fontsize=7)
    for empty in axes[1:, 0]:
        empty.axis("off")

    for column, (name, weights) in enumerate(matrices, start=1):
        limit = max(float(np.abs(weights).max()), 1e-12)
        labels = np.arange(1, weights.shape[1] + 1)
        for row, (block_name, block, ylabels) in enumerate(GLOBAL_BLOCKS):
            image = heatmap_weights(
                axes[row, column],
                weights[block],
                f"{block_name}: {name}",
                labels,
                ylabels,
                limit,
            )
            figure.colorbar(image, ax=axes[row, column], shrink=.75)
    save(figure, output / "readout_weights.png")


def plot_mlp_weights(result: dict, output: Path) -> None:
    state = result["state_dict"]
    matrices = {
        "fixation_W1": state["encoder.0.weight"].T,
        "fixation_b1": state["encoder.0.bias"][None, :],
        "fixation_W2": state["fixation_head.weight"].T,
    }
    if result["config"]["model"].get("choice_readout", "shared") == "shared":
        matrices["choice_W2"] = state["choice_head.weight"].T
    figure, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 5), layout="constrained", squeeze=False)
    figure.suptitle(f"mlp readout weights\n{result['dataset']} | seed {result['fit_seed']}")
    for axis, (name, values) in zip(axes.flat, matrices.items()):
        limit = max(float(np.abs(values).max()), 1e-12)
        image = axis.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set(title=f"{name} {values.shape}", xlabel="Output / hidden unit", ylabel="Input / hidden unit")
        figure.colorbar(image, ax=axis, shrink=.7)
    save(figure, output / "readout_weights.png")


def plot_choice_mlp_weights(result: dict, output: Path) -> None:
    state = result["state_dict"]
    weights = state["choice_encoder.0.weight"].T
    hidden = np.arange(1, weights.shape[1] + 1)
    matrices = (
        ("Choice: node value weights", weights[:14], hidden, np.arange(1, 15)),
        ("Choice: node entropy weights", weights[14:], hidden, np.arange(1, 15)),
        ("Choice: hidden bias", state["choice_encoder.0.bias"][None, :], hidden, ["bias"]),
        ("Choice: output weights", state["choice_head.weight"].T, np.arange(1, 9), hidden),
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    for index, (axis, (title, values, xlabels, ylabels)) in enumerate(zip(axes.flat, matrices)):
        reference = weights if index < 2 else values
        limit = max(float(np.abs(reference).max()), 1e-12)
        image = heatmap_weights(axis, values, title, xlabels, ylabels, limit)
        figure.colorbar(image, ax=axis, shrink=.75)
    save(figure, output / "choice_weights.png")


def plot_choice_linear_weights(result: dict, output: Path) -> None:
    weights = result["state_dict"]["choice_head.weight"].T
    limit = max(float(np.abs(weights).max()), 1e-12)
    figure, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for axis, (title, values) in zip(axes, (("Choice: node value weights", weights[:14]),
                                          ("Choice: node entropy weights", weights[14:]))):
        image = heatmap_weights(axis, values, title, np.arange(1, 9), np.arange(1, 15), limit)
        figure.colorbar(image, ax=axis, shrink=.75)
    save(figure, output / "choice_weights.png")


def plot_time_stop(result: dict, output: Path) -> None:
    state = result["state_dict"]
    baseline = state["stop_baseline"]
    lengths = np.asarray(result["train"]["trial_fixation_count"], dtype=int)
    events = np.bincount(lengths, minlength=len(baseline))
    at_risk = events[::-1].cumsum()[::-1]
    figure, axes = plt.subplots(1, 3, figsize=(18, 5), layout="constrained", squeeze=False)
    axis = axes[0, 0]
    axis.plot(np.arange(len(baseline)), events / at_risk, "o-", color="#222222", label="TRAIN empirical hazard")
    axis.plot(np.arange(len(baseline)), 1 / (1 + np.exp(-baseline)), "o-", color="#315b8a",
              label="Learned baseline (zero belief residual)")
    axis.set(title="Time baseline", xlabel="Completed fixations", ylabel="Stop probability", ylim=(0, 1))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(fontsize=8)
    axis.grid(alpha=.2)
    matrices = (
        (state["stop_encoder.0.weight"].T, "Belief encoder weights"),
        ((state["stop_head.weight"][1] - state["stop_head.weight"][0])[:, None], "Belief hazard weights"),
    )
    for axis, (values, title) in zip(axes.flat[1:], matrices):
        limit = max(float(np.abs(values).max()), 1e-12)
        image = axis.imshow(values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set(title=title, xlabel="Hidden unit / hazard", ylabel="Belief feature / hidden unit")
        figure.colorbar(image, ax=axis, shrink=.8)
    save(figure, output / "stop_time_weights.png")


def plot_readout(result: dict, output: Path) -> None:
    readout = result["model"]
    if readout == "linear":
        plot_global_linear_weights(result, output)
    elif readout == "local":
        plot_local_weights(result, output)
    else:
        plot_mlp_weights(result, output)
    if result["config"]["model"].get("choice_readout") == "node_mlp":
        plot_choice_mlp_weights(result, output)
    elif result["config"]["model"].get("choice_readout") == "node_linear":
        plot_choice_linear_weights(result, output)
    plot_time_stop(result, output)


def plot_one(result_dir: Path, figure_dir: Path, dataset: str, device: str, subset: str) -> dict:
    result = best_result(result_dir, dataset)
    prepared = load_dataset(dataset, result["config"], split=result["split"])
    model = restore_model(result, device)
    tensors = make_tensors(prepared, result["config"], device)
    prediction = predict(model, tensors[subset], result["config"]["training"]["batch_size"])
    metrics = evaluate_prediction(prediction, prepared["subsets"][subset]["trials"], prepared["geometry"],
                                  prepared["subsets"][subset]["sessions"])
    output = figure_dir / dataset
    plot_parameters(result, output)
    plot_predictions(metrics, dataset, output)
    plot_stop_probabilities(prediction, prepared["subsets"][subset]["trials"], output)
    plot_beliefs(belief_metrics(prediction, prepared["subsets"][subset]["trials"]), dataset, output)
    plot_observation(result, output)
    plot_readout(result, output)
    return {"dataset": dataset, "result": result, "metrics": metrics}


def plot_comparison(items: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    labels = [item["dataset"].replace("_mask_bhv-", "\n") for item in items]
    x = np.arange(len(items))
    fixation = [item["metrics"]["fixation_top1"] for item in items]
    stop = [item["metrics"]["balanced_stop_top1"] for item in items]
    choice = [item["metrics"]["choice_top1"] for item in items]
    figure, axes = plt.subplots(3, 1, figsize=(14, 13), layout="constrained")
    axes[0].bar(x - .24, fixation, width=.24, label="Fixation top-1", color="#315b8a")
    axes[0].bar(x, stop, width=.24, label="Balanced stop top-1", color="#8f6bb1")
    axes[0].bar(x + .24, choice, width=.24, label="Choice top-1", color="#b54a3a")
    axes[0].set(xticks=x, xticklabels=labels, ylim=(0, 1), title="Test accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    axes[1].plot(x, [item["metrics"]["fixation_nll_mean"] for item in items], "o-", label="Fixation", color="#315b8a")
    axes[1].plot(x, [item["metrics"]["stopping_time_nll_mean"] for item in items], "o-", label="Stopping time", color="#8f6bb1")
    axes[1].plot(x, [item["metrics"]["choice_nll_mean"] for item in items], "o-", label="Choice", color="#b54a3a")
    axes[1].set(xticks=x, xticklabels=labels, title="Test NLL: fixation per event; STOP and choice per trial")
    axes[1].legend()
    axes[2].plot(x, [parameters(item["result"])["q_near"] for item in items], "o-", label="q_near")
    axes[2].plot(x, [parameters(item["result"])["a_far"] for item in items], "o-", label="a_far")
    axes[2].plot(x, [parameters(item["result"])["gamma"] for item in items], "o-", label="gamma")
    axes[2].set(xticks=x, xticklabels=labels, title="Observation parameters")
    axes[2].legend()
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
    save(figure, output / "prediction_comparison.png", "Validation-selected checkpoint per dataset; metrics on held-out test sessions.")

    columns = len(items)
    figure, axes = plt.subplots(1, columns, figsize=(4 * columns, 4), layout="constrained", squeeze=False)
    figure.suptitle("Test row-normalized fixation prediction confusion")
    for axis, item in zip(axes.flat, items):
        matrix(axis, row_normalized(item["metrics"]["fixation_confusion"]), item["dataset"].replace("_mask_bhv-", "\n"), "Predicted", "Observed")
    save(figure, output / "fixation_confusion_comparison.png")

    figure, axes = plt.subplots(1, columns, figsize=(3.5 * columns, 4), layout="constrained", squeeze=False)
    figure.suptitle("Test row-normalized stop prediction confusion")
    for axis, item in zip(axes.flat, items):
        matrix(axis, row_normalized(item["metrics"]["stop_confusion"]), item["dataset"].replace("_mask_bhv-", "\n"),
               "Predicted", "Observed", labels=["Continue", "Stop"])
    save(figure, output / "stop_confusion_comparison.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--subset", choices=("train", "validation", "test"), default="test")
    args = parser.parse_args(argv)
    if args.figure_dir is None:
        args.figure_dir = args.result_dir / "figs"
    if args.datasets is None:
        args.datasets = sorted(path.name for path in (args.result_dir / "data").iterdir() if path.is_dir())
    torch.set_num_threads(1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    items = [plot_one(args.result_dir, args.figure_dir, dataset, args.device, args.subset) for dataset in dict.fromkeys(args.datasets)]
    plot_comparison(items, args.figure_dir / "comparison")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
