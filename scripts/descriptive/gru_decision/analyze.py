"""Replay and simulate a frozen GRU checkpoint; VALIDATION is the default."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
import torch

from uncertainty.gru_decision import simulate_batch
from scripts.descriptive.gru_decision.common import (
    CONDITIONS, METRICS, evaluate_prediction, file_hash, load_checkpoint,
    predict, prepare, save_json,
)


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_prediction(metrics, destination):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    steps = np.arange(1, len(metrics["fixation_step_top1"]) + 1)
    for key, label in (("fixation_step_top1", "Top-1"), ("fixation_step_top2", "Top-2")):
        axes[0].plot(steps, metrics[key], "o-", ms=3, label=label)
    axes[0].axhline(1 / 14, color=".6", ls=":", lw=1)
    axes[0].set(xlabel="Fixation", ylabel="Accuracy", title="Fixation prediction")
    axes[0].legend(loc="best", frameon=False)
    axes[1].plot(np.arange(len(metrics["stop_step_top1"])), metrics["stop_step_top1"], "o-", ms=3)
    axes[1].set(xlabel="Completed fixations", title="STOP prediction")
    for ax in axes[:2]:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    keys = ("fixation_top1", "stop_top1", "terminal_stop_top1", "choice_top1")
    values = [metrics[key] for key in keys]
    bars = axes[2].bar(range(4), values, color=["#4477aa", "#228833", "#ccbb44", "#cc6677"])
    axes[2].bar_label(bars, labels=[f"{v:.1%}" for v in values], fontsize=8, padding=3)
    axes[2].set(xticks=range(4), xticklabels=["Fixation", "STOP", "Terminal", "Choice"], title="Top-1 accuracy")
    for ax in axes:
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, destination / "1.1_prediction.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    for ax, stage in zip(axes, ("fixation", "stop", "choice")):
        counts = metrics[f"{stage}_confusion"]
        totals = counts.sum(1, keepdims=True)
        normalized = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
        img = ax.imshow(normalized, vmin=0, vmax=1, cmap="Oranges")
        labels = ["Continue", "STOP"] if stage == "stop" else np.arange(1, len(counts) + 1)
        ax.set(xticks=range(len(counts)), yticks=range(len(counts)), xticklabels=labels,
               yticklabels=labels, xlabel="Predicted", ylabel="Actual", title=stage.capitalize())
    fig.colorbar(img, ax=list(axes), shrink=.8, label="Row probability")
    save_figure(fig, destination / "1.2_confusion.png")


def plot_history(record, destination):
    history = record["history"]
    validation = [row for row in history if "validation" in row]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    axes[0].plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Train objective")
    axes[0].plot([r["epoch"] for r in validation],
                 [r["validation"]["mean"]["selection_score"] for r in validation], label="Validation score")
    axes[0].set(xlabel="Epoch", ylabel="Loss")
    for key, label in (("fixation_top1", "Fixation"), ("stop_top1", "STOP"),
                       ("terminal_stop_top1", "Terminal STOP"), ("choice_top1", "Choice")):
        axes[1].plot([r["epoch"] for r in validation],
                     [r["validation"]["mean"][key] for r in validation], label=label)
    axes[1].set(xlabel="Epoch", ylabel="Validation accuracy", ylim=(0, 1))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.axvline(record["best_epoch"], color=".5", ls=":", lw=1)
        ax.legend(loc="best", frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, destination / "1.1_training.png")


def simulation_frame(trials, result, geometry):
    """Save only simulated behavior and shared tasks, never copy real durations/outcomes."""
    rows = []
    for i, length in enumerate(result.lengths):
        values = trials.node_values[i]
        path_values = values[geometry.paths - 1].sum(-1)
        chosen = int(result.choices[i])
        best = int(path_values.argmax())
        rows.append(dict(trial_uid=int(trials.trial_ids[i]), node_values=values.copy(),
                         fixation_seq=tuple(result.fixations[i, :length].tolist()),
                         chosen_path=tuple(geometry.paths[chosen].tolist()),
                         optimal_path=tuple(geometry.paths[best].tolist()),
                         chosen_path_value=float(path_values[chosen]),
                         optimal_path_value=float(path_values[best]),
                         is_optimal=bool(path_values[chosen] == path_values[best]), choice_valid=True))
    return pd.DataFrame(rows)


def simulate_condition(model, batch, trials, geometry, directory, checkpoint_hash,
                       seeds, max_fixations, batch_size):
    directory.mkdir(parents=True, exist_ok=True)
    simulations = []
    for seed in seeds:
        path = directory / f"stochastic_maxfix-{max_fixations}_seed-{seed}.joblib"
        state_path = path.with_name(path.stem + "_state.joblib")
        provenance = dict(checkpoint_sha256=checkpoint_hash, seed=seed,
                          max_fixations=max_fixations, batch_size=batch_size,
                          device=str(batch.value_indices.device), trial_ids=trials.trial_ids)
        if state_path.exists():
            saved = joblib.load(state_path)
            for key in ("checkpoint_sha256", "seed", "max_fixations", "batch_size", "device"):
                if saved["provenance"][key] != provenance[key]:
                    raise ValueError(f"Simulation cache differs in {key}: {state_path}")
            if not np.array_equal(saved["provenance"]["trial_ids"], trials.trial_ids):
                raise ValueError(f"Simulation task order changed: {state_path}")
            result = saved["simulation"]
        else:
            pieces = []
            for start in range(0, len(batch.lengths), batch_size):
                subset = batch.select(slice(start, start + batch_size))
                pieces.append(simulate_batch(model, subset.value_indices, subset.conditions,
                                              max_fixations=max_fixations, seed=seed + start))
            from uncertainty.gru_decision import SimulationResult
            from dataclasses import fields
            result = SimulationResult(**{
                f.name: np.concatenate([getattr(piece, f.name) for piece in pieces])
                for f in fields(SimulationResult)})
            joblib.dump(dict(provenance=provenance, simulation=result), state_path, compress=3)
        if not path.exists():
            joblib.dump(simulation_frame(trials, result, geometry), path, compress=3)
        simulations.append(result)
    return simulations


def plot_counts(trials, simulations, seeds, destination):
    last = max(int(trials.lengths.max()), *[int(s.lengths.max()) for s in simulations])
    counts = np.arange(last + 1)
    real = np.bincount(trials.lengths, minlength=last + 1) / len(trials.lengths)
    probabilities, rows = [], []
    for seed, sim in zip(seeds, simulations):
        probability = np.bincount(sim.lengths, minlength=last + 1) / len(sim.lengths)
        probabilities.append(probability)
        rows.append(dict(seed=seed, trials=len(sim.lengths), real_mean=float(trials.lengths.mean()),
                         simulated_mean=float(sim.lengths.mean()),
                         wasserstein=float(wasserstein_distance(trials.lengths, sim.lengths)),
                         total_variation=float(np.abs(real - probability).sum() / 2),
                         truncated_rate=float(sim.truncated.mean())))
    fig, ax = plt.subplots(figsize=(6, 3.8), constrained_layout=True)
    ax.plot(counts, real, "o-", ms=3, color=".15", label="Monkey")
    ax.plot(counts, np.mean(probabilities, axis=0), "o-", ms=3, color="#4477aa", label="GRU")
    for probability in probabilities:
        ax.plot(counts, probability, color="#4477aa", alpha=.2, lw=.7)
    ax.set(xlabel="Fixation count", ylabel="Trial proportion", ylim=(0, None))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="best", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, destination / "3.1_fixation_count.png")
    pd.DataFrame(dict(fixations=counts, real=real, simulated=np.mean(probabilities, axis=0))).to_csv(
        destination / "fixation_count.csv", index=False)
    return rows


def analyze(args):
    torch.set_num_threads(args.threads)
    model, record = load_checkpoint(args.checkpoint, args.device)
    if args.subset == "test" and not record["training_complete"]:
        raise ValueError("TEST requires a completed, validation-selected checkpoint.")
    destination = args.output or args.checkpoint.parent / args.subset
    destination.mkdir(parents=True, exist_ok=True)
    fingerprint = file_hash(args.checkpoint)
    provenance = destination / "provenance.json"
    if provenance.exists():
        import json
        previous = json.loads(provenance.read_text())
        if previous["checkpoint_sha256"] != fingerprint or previous["subset"] != args.subset:
            raise ValueError("This analysis directory belongs to a different checkpoint/subset.")
    save_json(provenance, dict(checkpoint=str(args.checkpoint.resolve()),
                              checkpoint_sha256=fingerprint, subset=args.subset,
                              best_epoch=record["best_epoch"], parameter_count=record["parameter_count"]))
    prepared, tensors = prepare(record, (args.subset,), args.device)
    rows, simulation_rows = [], []
    for condition, dataset in zip(CONDITIONS, record["datasets"]):
        data = prepared[dataset]
        part = data["subsets"][args.subset]
        batch = tensors[dataset][args.subset]
        prediction = predict(model, batch)
        metrics = evaluate_prediction(prediction, part["trials"], data["geometry"], part["sessions"])
        folder = destination / dataset
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(prediction=prediction, metrics=metrics, trial_ids=part["trials"].trial_ids),
                    folder / "prediction.joblib", compress=3)
        row = dict(dataset=dataset, condition=condition, trials=part["trials"].trial_count,
                   fit_seed=record["fit_seed"], parameters=record["parameter_count"])
        row.update({key: float(metrics[key]) for key in METRICS})
        rows.append(row)
        plot_prediction(metrics, folder / "figs")
        if args.simulate:
            simulations = simulate_condition(
                model, batch, part["trials"], data["geometry"], folder / "simulation", fingerprint,
                args.simulation_seeds, args.max_fixations, args.batch_size)
            for stats in plot_counts(part["trials"], simulations, args.simulation_seeds, folder / "figs"):
                simulation_rows.append(dict(dataset=dataset, condition=condition, **stats))
    summary = destination / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(summary / "metrics.csv", index=False)
    if simulation_rows:
        pd.DataFrame(simulation_rows).to_csv(summary / "simulation.csv", index=False)
    plot_history(record, summary)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), constrained_layout=True)
    for ax, key, label in zip(axes, ("fixation_top1", "stop_top1", "terminal_stop_top1", "choice_top1"),
                              ("Fixation", "STOP", "Terminal STOP", "Choice")):
        ax.plot(range(5), [row[key] for row in rows], "o-", color="#4477aa")
        ax.set(xticks=range(5), xticklabels=CONDITIONS, ylim=(0, 1), title=label, ylabel="Accuracy")
        ax.tick_params(axis="x", rotation=35)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, summary / "1.2_accuracy.png")
    print(f"Saved {args.subset} analysis: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--subset", choices=("validation", "test"), default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--simulation-seeds", nargs="+", type=int, default=[1234, 1235, 1236])
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    analyze(parser.parse_args())


if __name__ == "__main__":
    main()
