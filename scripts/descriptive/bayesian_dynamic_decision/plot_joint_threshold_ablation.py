#!/usr/bin/env python
"""Compare learned path acceptability with its 43-feature ablation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    JOINT_SOFT_SCHEMA, load_dataset, load_result, make_tensors, restore_model,
)
from scripts.descriptive.bayesian_dynamic_decision.fit_joint import DATASET
from scripts.descriptive.bayesian_dynamic_decision.fit_joint_threshold_ablation import result_path


LABELS = {"full": "Learned acceptability (51)", "ablation": "No acceptability (43)"}
COLORS = {"full": "#326a9c", "ablation": "#d07835"}


def plot_comparison(results: dict, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for variant, result in results.items():
        history = result["history"]
        axes[0, 0].plot([row["epoch"] for row in history],
                        [row["validation_score"] for row in history],
                        color=COLORS[variant], label=LABELS[variant])
    axes[0, 0].set(xlabel="Epoch", ylabel="Validation predictive loss",
                   title="Validation after epoch 80", xlim=(80, None), ylim=(3.55, 3.9))
    axes[0, 0].legend(frameon=False)

    full = results["full"]
    axes[0, 1].plot([row["epoch"] for row in full["history"]],
                    [row["threshold"] for row in full["history"]], color=COLORS["full"])
    axes[0, 1].axvline(full["best_epoch"], linestyle="--", color="black", linewidth=1)
    axes[0, 1].set(xlabel="Epoch", ylabel="Reward threshold", title="Learned aspiration threshold",
                   ylim=(4, 18))

    keys = ("fixation_top1", "terminal_stop_top1", "choice_top1")
    x = np.arange(3)
    for offset, variant in ((-.18, "full"), (.18, "ablation")):
        axes[1, 0].bar(x + offset, [results[variant]["test"][key] for key in keys],
                       width=.34, color=COLORS[variant], label=LABELS[variant])
    axes[1, 0].set(xticks=x, xticklabels=("Fixation", "Terminal stop", "Choice"),
                   ylabel="Test top1 accuracy", title="Held-out predictions", ylim=(0, 1))
    axes[1, 0].legend(frameon=False)

    components = (
        ("Fixation", "fixation_nll", "#90b6cc"),
        ("Stopping time", "stop_time_nll_mean", "#709881"),
        ("Choice", "choice_nll_mean", "#bc9390"),
    )
    bottom = np.zeros(2)
    for label, key, color in components:
        values = []
        for variant in ("full", "ablation"):
            result = results[variant]
            metric = result["test"][key]
            if key == "fixation_nll":
                metric /= result["test"]["trial_count"] * result["train_mean_length"]
            values.append(metric)
        axes[1, 1].bar((0, 1), values, bottom=bottom, color=color, label=label)
        bottom += values
    axes[1, 1].set(xticks=(0, 1), xticklabels=("51 features", "43 features"),
                   ylabel="Test predictive loss", title="Loss components", ylim=(0, 4.))
    for index, total in enumerate(bottom):
        axes[1, 1].text(index, total + .04, f"{total:.3f}", ha="center")
    axes[1, 1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.))

    figure.savefig(output / "1_comparison.png", dpi=180)
    plt.close(figure)


@torch.no_grad()
def plot_acceptability(result: dict, output: Path) -> None:
    model = restore_model(result)
    prepared = load_dataset(DATASET, result["config"])
    tensors = make_tensors(prepared, result["config"], "cpu")["test"]
    maxima = []
    all_paths = []
    for start in range(0, len(tensors.lengths), 128):
        batch = tensors.select(slice(start, start + 128))
        _, _, _, beliefs = model(batch.value_indices, batch.fixations, batch.lengths)
        acceptance = model.acceptability(beliefs)
        active = torch.arange(acceptance.shape[1])[None, :] <= batch.lengths[:, None]
        values = acceptance[active].numpy()
        all_paths.append(values.ravel())
        maxima.append(values.max(axis=-1))
    maxima = np.concatenate(maxima)
    all_paths = np.concatenate(all_paths)
    pd.DataFrame([{
        "threshold": result["learned_threshold"],
        "max_acceptability_mean": maxima.mean(),
        "max_acceptability_std": maxima.std(),
        "max_acceptability_above_0p9": (maxima > .9).mean(),
        "max_acceptability_below_minus_0p9": (maxima < -.9).mean(),
    }]).to_csv(output / "acceptability_diagnostics.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    bins = np.linspace(-1, 1, 51)
    axis.hist(all_paths, bins=bins, density=True, histtype="step", linewidth=1.6,
              label="All paths")
    axis.hist(maxima, bins=bins, density=True, histtype="step", linewidth=2,
              label="Highest path per state")
    axis.set(xlabel="Path acceptability", ylabel="Density",
             title=f"Held-out acceptability; learned threshold={result['learned_threshold']:.2f}")
    axis.legend(frameon=False)
    figure.savefig(output / "2_acceptability_distribution.png", dpi=180)
    plt.close(figure)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_joint_threshold_ablation")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    results = {variant: load_result(result_path(args.result_dir, variant, args.seed),
                                    JOINT_SOFT_SCHEMA)
               for variant in LABELS}
    if results["full"]["split"] != results["ablation"]["split"]:
        raise ValueError("Both fits must use the same session split.")
    output = args.result_dir / "figs"
    output.mkdir(parents=True, exist_ok=True)
    plot_comparison(results, output)
    plot_acceptability(results["full"], output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
