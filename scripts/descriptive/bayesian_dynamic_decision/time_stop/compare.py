#!/usr/bin/env python
"""Compare time-based STOP with belief-only baselines on identical trials."""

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
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, load_dataset, make_tensors, predict, restore_model,
)
from scripts.descriptive.bayesian_dynamic_decision.stop_weight.compare import load_item, summarize


def count_summary(real: np.ndarray, simulated: np.ndarray, maximum: int) -> dict:
    real_p = np.bincount(real, minlength=maximum + 1) / len(real)
    sim_p = np.bincount(simulated, minlength=maximum + 1) / len(simulated)
    return {
        "real_mean": float(real.mean()), "real_std": float(real.std()),
        "simulated_mean": float(simulated.mean()), "simulated_std": float(simulated.std()),
        "real_one_fraction": float(real_p[1]), "simulated_one_fraction": float(sim_p[1]),
        "wasserstein_distance": float(np.abs(real_p.cumsum() - sim_p.cumsum()).sum()),
        "total_variation_distance": float(.5 * np.abs(real_p - sim_p).sum()),
        "simulated_cap_fraction": float((simulated >= maximum).mean()),
    }


def analyse(items: list[dict], args) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = summarize(items).drop(columns=["alpha"])
    summary.insert(0, "label", [item["label"] for item in items])
    profiles, counts = [], []
    real = joblib.load(DATASET_PATHS[args.dataset])
    real = real.loc[real.choice_valid].set_index("trial_uid")
    real_lengths = real.fixation_seq.map(len)
    steps = np.arange(args.max_fixations + 1)

    for row, item in enumerate(items):
        result, label = item["result"], item["label"]
        config = result["config"]
        prepared = load_dataset(args.dataset, config, split=result["split"])
        tensors = make_tensors(prepared, config, "cpu")["test"]
        prediction = predict(restore_model(result), tensors, config["training"]["batch_size"])
        lengths = tensors.lengths.numpy()
        times = np.arange(prediction.stop_probabilities.shape[1])[None, :]
        active = times <= lengths[:, None]
        targets = times == lengths[:, None]
        stop_probability = prediction.stop_probabilities[..., 1]
        summary.loc[row, "test_stop_brier"] = np.square(stop_probability - targets)[active].mean()
        summary.loc[row, "test_always_continue_accuracy"] = lengths.sum() / (lengths + 1).sum()
        for subset in ("validation", "test"):
            metrics = result[subset]
            stopping_nll = metrics["stop_nll"] / metrics["trial_count"]
            summary.loc[row, f"{subset}_stopping_time_nll"] = stopping_nll
            summary.loc[row, f"{subset}_comparable_score"] = (
                metrics["fixation_nll_mean"] + stopping_nll + metrics["choice_nll_mean"])
        for step in range(stop_probability.shape[1]):
            present = lengths >= step
            terminal = lengths == step
            values = stop_probability[present, step]
            profiles.append({
                "label": label, "fixation_count": step, "state_count": int(present.sum()),
                "terminal_count": int(terminal.sum()),
                "empirical_stop_probability": float(terminal.sum() / present.sum()),
                "mean_stop_probability": float(values.mean()),
                "std_stop_probability": float(values.std()),
                "terminal_stop_top1": float((stop_probability[terminal, step] > .5).mean()) if terminal.any() else np.nan,
            })

        simulation_path = (item["directory"] / "simulations"
                           / f"stochastic_maxfix-{args.max_fixations}_seed-{args.seed}"
                           / "data" / args.dataset / f"{args.dataset}.joblib")
        simulated = joblib.load(simulation_path).set_index("trial_uid").loc[real.index]
        simulated_lengths = simulated.fixation_seq.map(len)
        for subset in ("all", "test"):
            ids = real.index if subset == "all" else result["test"]["trial_ids"]
            real_t = real_lengths.loc[ids].to_numpy()
            sim_t = simulated_lengths.loc[ids].to_numpy()
            statistics = count_summary(real_t, sim_t, args.max_fixations)
            for key, value in statistics.items():
                summary.loc[row, f"{subset}_counts_{key}"] = value
            real_p = np.bincount(real_t, minlength=len(steps)) / len(real_t)
            sim_p = np.bincount(sim_t, minlength=len(steps)) / len(sim_t)
            for step in steps:
                counts.append({"label": label, "subset": subset, "fixation_count": step,
                               "real_probability": real_p[step], "simulated_probability": sim_p[step],
                               "trial_count": len(ids)})
    return summary, pd.DataFrame(profiles), pd.DataFrame(counts)


def plot_accuracy(summary: pd.DataFrame, output: Path) -> None:
    metrics = (("test_fixation_top1", "Exploration: fixation top1"),
               ("test_stop_top1", "Exploration: stop top1"),
               ("test_terminal_stop_top1", "Exploration: terminal stop top1"),
               ("test_choice_top1", "Choice: top1"))
    figure, axes = plt.subplots(1, 4, figsize=(17, 5), sharey=True, layout="constrained")
    colors = plt.get_cmap("tab10")(np.arange(len(summary)))
    for axis, (key, title) in zip(axes, metrics):
        bars = axis.bar(summary.label, summary[key], color=colors)
        axis.bar_label(bars, labels=[f"{100 * value:.1f}" for value in summary[key]], padding=3, fontsize=9)
        axis.set(title=title, ylim=(0, 1))
        axis.tick_params(axis="x", labelrotation=25, labelsize=8)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.2)
    axes[1].axhline(summary.test_always_continue_accuracy.iloc[0], color="gray", linestyle="--",
                   label="Always continue")
    axes[1].legend(fontsize=8)
    figure.savefig(output / "1_test_accuracy.png", dpi=180)
    plt.close(figure)


def plot_counts(counts: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True, layout="constrained")
    for axis, subset in zip(axes, ("all", "test")):
        groups = counts.loc[counts.subset == subset].groupby("label", sort=False)
        first = next(iter(groups))[1]
        axis.plot(first.fixation_count, first.real_probability, "o-", color="#222222", label="Real", markersize=4)
        for label, group in groups:
            axis.plot(group.fixation_count, group.simulated_probability, "o-", label=label, markersize=3)
        axis.set(title=f"Fixation count distribution: {subset} trials", xlabel="Fixation count", xlim=(0, 20))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Probability")
    figure.savefig(output / "2_fixation_count_distribution.png", dpi=180)
    plt.close(figure)


def plot_hazards(profiles: pd.DataFrame, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    groups = profiles.groupby("label", sort=False)
    first = next(iter(groups))[1]
    axes[0].plot(first.fixation_count, first.empirical_stop_probability, "ko-", label="Real", markersize=3)
    for label, group in groups:
        axes[0].plot(group.fixation_count, group.mean_stop_probability, "o-", label=label, markersize=3)
        axes[1].plot(group.fixation_count, group.terminal_stop_top1, "o-", label=label, markersize=3)
    for axis, title in zip(axes, ("Stop probability on true histories", "Terminal stop top1 by trial length")):
        axis.set(title=title, xlabel="Completed fixations", xlim=(0, 14), ylim=(0, 1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(output / "3_stop_probability.png", dpi=180)
    plt.close(figure)


def belief_gain(items: list[dict]) -> pd.DataFrame:
    """Paired session bootstrap; positive gain means lower NLL with belief."""
    time_only, time_belief = items[-2]["result"], items[-1]["result"]
    rng = np.random.default_rng(1234)
    rows = []
    for subset in ("validation", "test"):
        control, full = time_only[subset], time_belief[subset]
        np.testing.assert_array_equal(control["trial_ids"], full["trial_ids"])
        difference = control["trial_stop_nll"] - full["trial_stop_nll"]
        sessions = np.asarray(full["sessions"])
        unique = np.unique(sessions)
        totals = np.array([difference[sessions == session].sum() for session in unique])
        sizes = np.array([(sessions == session).sum() for session in unique])
        draws = rng.integers(0, len(unique), size=(2000, len(unique)))
        gains = totals[draws].sum(1) / sizes[draws].sum(1)
        low, high = np.quantile(gains, [.025, .975])
        rows.append({"subset": subset, "sessions": len(unique), "trials": len(difference),
                     "stopping_time_nll_gain": difference.mean(), "session_bootstrap_low": low,
                     "session_bootstrap_high": high})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_bhv-c0.0625_dedup")
    parser.add_argument("--result-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_time_stop")
    parser.add_argument("--baseline-root", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_belief_stop")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-fixations", type=int, default=30)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    configurations = [("Belief α=0.70", args.baseline_root / "alpha-0.7"),
                      ("Belief α=0.86", args.baseline_root / "alpha-0.86"),
                      ("Time only", args.result_dir / "time_only"),
                      ("Time + belief", args.result_dir / "time_belief")]
    items = []
    for label, directory in configurations:
        item = load_item(directory, args.dataset, args.seed)
        item.update(label=label, directory=directory)
        items.append(item)
    for item in items[1:]:
        assert item["result"]["split"] == items[0]["result"]["split"], "Session splits must match."
    summary, profiles, counts = analyse(items, args)
    gains = belief_gain(items)
    output = args.result_dir / "comparison"
    data, figures = output / "data" / args.dataset, output / "figs" / args.dataset
    data.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary.to_csv(data / "summary.csv", index=False)
    profiles.to_csv(data / "stop_probability.csv", index=False)
    counts.to_csv(data / "fixation_counts.csv", index=False)
    gains.to_csv(data / "belief_gain.csv", index=False)
    plot_accuracy(summary, figures)
    plot_counts(counts, figures)
    plot_hazards(profiles, figures)
    columns = ["label", "test_fixation_top1", "test_stop_top1", "test_terminal_stop_top1", "test_choice_top1",
               "validation_stopping_time_nll", "test_stopping_time_nll",
               "simulated_mean", "simulated_std", "simulated_one_fraction", "wasserstein_distance"]
    print(summary[columns].to_string(index=False), flush=True)
    print(gains.to_string(index=False), flush=True)
    print(figures, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
