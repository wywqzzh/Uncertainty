#!/usr/bin/env python
"""Compare saved local-information experiments and inspect optimization/features."""

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from uncertainty.differentiable import TrialTensors
from uncertainty.differentiable.path_information import PathInformation
from scripts.descriptive.differentiable.common import load_subset, restore_model
from scripts.descriptive.differentiable.evaluate import select_checkpoint
from scripts.descriptive.differentiable.plot import main as plot_fit, model_label
from scripts.descriptive.path_information.fit import MODES, OUTPUT
from scripts.descriptive.sequence.evaluation import paired_intervals

COLORS = {"baseline": "#555555", "voi": "#2878A0", "ig": "#B87921", "both": "#9273AC"}


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def plot_comparison(results, summaries, output):
    subsets = ["train", "validation"]
    if all("test" in parts for parts in summaries.values()):
        subsets.append("test")
    keys = ("eye_top1", "choice_top1", "eye_nll_mean", "choice_nll_mean")
    fig, axes = plt.subplots(len(subsets), 4, figsize=(15, 3.5*len(subsets)), squeeze=False, layout="constrained")
    names = list(results)
    for row, subset in enumerate(subsets):
        for axis, key in zip(axes[row], keys):
            values = [summaries[name][subset][key] for name in names]
            bars = axis.bar(names, values, color=[COLORS[name] for name in names])
            axis.set_title(f"{subset} | {key}")
            if key.endswith("top1"):
                axis.set_ylim(0, 1)
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                labels = [f"{value:.2%}" for value in values]
            else:
                labels = [f"{value:.3f}" for value in values]
                axis.set_ylim(0, max(values)*1.18)
            axis.bar_label(bars, labels=labels, padding=3, fontsize=9)
            axis.grid(axis="y", alpha=.2)
    fig.suptitle("Local target observation | exact VOI / IG | validation-selected checkpoints")
    save(fig, output / "model_comparison.png")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, key, label in zip(axes, ("fit_seconds", "parameter_count", "epochs"),
                                ("Fit time (seconds)", "Learned parameters", "Epochs executed")):
        axis.bar(names, [results[name][key] for name in names], color=[COLORS[name] for name in names])
        axis.set_title(label)
    fig.supxlabel("Wall time depends on concurrent load; historical baseline ran separately.", fontsize=9)
    save(fig, output / "compute_comparison.png")
    fig, axes = plt.subplots(1, len(subsets), figsize=(5*len(subsets), 4), squeeze=False, layout="constrained")
    for axis, subset in zip(axes[0], subsets):
        for name in names:
            part = summaries[name][subset]
            supported = part["step_count"] > 0
            steps = np.arange(1, len(supported)+1)[supported]
            axis.plot(steps, np.asarray(part["step_top1"])[supported], marker="o", label=name, color=COLORS[name])
        axis.set(xlabel="Fixation step", ylabel="Eye Top-1", title=subset, ylim=(0, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.2)
    axes[0, 0].legend()
    save(fig, output / "accuracy_by_step.png")


def plot_optimization(results, output):
    if not any("gradient_norm_mean" in result["history"][0] for result in results.values()):
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    keys = ("gradient_norm_mean", "gradient_norm_max", "gradient_clip_fraction",
            "q_near_gradient_mean", "a_far_gradient_mean", "log_gamma_gradient_mean")
    for mode, result in results.items():
        history = result["history"]
        if "gradient_norm_mean" not in history[0]:
            print(f"{mode}: historical checkpoint has no gradient records; omitted from gradient curves.")
            continue
        epochs = [row["epoch"] for row in history]
        for axis, key in zip(axes.flat, keys):
            axis.plot(epochs, [row[key] for row in history], label=mode, color=COLORS[mode])
            axis.set(xlabel="Epoch", title=key)
            axis.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle("Pre-clipping gradients | historical baseline has no gradient records")
    save(fig, output / "optimization.png")


def plot_paired(summaries, output):
    names = [name for name in summaries if name != "baseline"]
    if not names or "baseline" not in summaries or not all("test" in part for part in summaries.values()):
        return
    comparisons = {name: paired_intervals(summaries["baseline"]["test"], summaries[name]["test"]) for name in names}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    keys = ("eye_top1", "choice_top1", "eye_nll_mean")
    for axis, key in zip(axes, keys):
        scale = 100 if key.endswith("top1") else 1
        for position, name in enumerate(names):
            item = comparisons[name][key]
            value, lower, upper = [scale*item[field] for field in ("difference", "lower", "upper")]
            axis.plot([lower, upper], [position, position], color=COLORS[name], linewidth=2)
            axis.scatter(value, position, color=COLORS[name], s=35)
            print(name, key, item)
        axis.axvline(0, color="#555555", linestyle="--", linewidth=1)
        axis.set_yticks(range(len(names)), names)
        axis.set_xlabel("Percentage points (higher is better)" if scale == 100 else "NLL / fixation (lower is better)")
        axis.set_title(key.replace("_", " "))
        axis.grid(axis="x", alpha=.2)
    fig.suptitle("Test: candidate minus historical MLP")
    fig.supxlabel("95% paired trial bootstrap within sessions; single seed; conditional on these sessions", fontsize=9)
    save(fig, output / "paired_test_differences.png")


@torch.no_grad()
def plot_information(result, output, device):
    config = result["config"]
    prepared = load_subset(config, "validation")
    values = TrialTensors.from_trials(prepared["trials"], prepared["geometry"], range(1, 7)).to(device)
    model = restore_model(result, device).eval()
    module = PathInformation(prepared["geometry"].paths, range(1, 7), "both").to(device)
    information, targets = [], []
    for start in range(0, len(values.lengths), config["training"]["batch_size"]):
        batch = values.select(slice(start, start + config["training"]["batch_size"]))
        beliefs = model.belief(batch.value_indices, batch.fixations, batch.lengths)[:, :-1]
        active = torch.arange(beliefs.shape[1], device=device)[None] < batch.lengths[:, None]
        information.append(module(beliefs[active], model.belief.foveal_kernel()).cpu().numpy())
        targets.append((batch.fixations[active]-1).cpu().numpy())
    information = np.concatenate(information)
    targets = np.concatenate(targets)
    voi, ig = information[:, :14], information[:, 14:]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for axis, feature, label in zip(axes[:2], (voi, ig), ("VOI (reward units)", "IG (nats)")):
        bins = np.histogram_bin_edges(feature.ravel(), bins=40)
        axis.hist(feature.ravel(), bins=bins, density=True, alpha=.5, color="#2878A0", label="All candidate nodes")
        axis.hist(feature[np.arange(len(targets)), targets], bins=bins, density=True, alpha=.5,
                  color="#B87921", label="Observed target")
        axis.set_xlabel(label)
        axis.set_ylabel("Density")
    stride = max(1, voi.size // 5000)
    axes[2].scatter(voi.ravel()[::stride], ig.ravel()[::stride], s=3, alpha=.15, color="#2878A0")
    axes[2].set(xlabel="VOI", ylabel="IG")
    axes[0].legend()
    fig.suptitle(f"{model_label(result)} | validation states before each fixation | raw local information")
    save(fig, output / "information_features.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=OUTPUT)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--baseline-dir", type=Path, help="Read a historical MLP baseline without refitting or changing it")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--features", action="store_true", help="Replay validation for raw VOI/IG diagnostics")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    results, summaries = {}, {}
    for mode in args.modes:
        directory = args.result_dir / mode
        if mode == "baseline" and args.baseline_dir is not None:
            directory = args.baseline_dir
        path, result, _ = select_checkpoint(directory)
        results[mode] = result
        summaries[mode] = {name: result[name] for name in ("train", "validation")}
        final_path = directory / "final/evaluation.joblib"
        if final_path.exists():
            final = joblib.load(final_path)
            if final["checkpoint"]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Final evaluation differs from selected checkpoint: {mode}")
            summaries[mode]["test"] = final["subsets"]["test"]
        figure_dir = args.result_dir / mode / "figs"
        plot_fit(["--result-dir", str(directory), "--output-dir", str(figure_dir / result["dataset"])])
        if args.features:
            plot_information(result, figure_dir, args.device)
        for subset, metrics in summaries[mode].items():
            print(mode, subset, {key: metrics[key] for key in ("eye_top1", "choice_top1", "selection_score")})
    first = results[args.modes[0]]["config"]["split"]
    if any(result["config"]["split"] != first for result in results.values()):
        raise ValueError("Comparison requires identical data and session splits.")
    output = args.result_dir / "figs"
    output.mkdir(parents=True, exist_ok=True)
    plot_comparison(results, summaries, output)
    plot_optimization(results, output)
    plot_paired(summaries, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
