#!/usr/bin/env python
"""Plot saved joint-training curves, learned observation parameters and predictions."""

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

from uncertainty.task import make_geometry
from scripts.descriptive.differentiable.evaluate import select_checkpoint
from scripts.descriptive.sequence.baseline.plot import plot_prediction_diagnostics


def model_label(result):
    label = result["model"]
    information = result["config"]["model"].get("path_information")
    if information is not None:
        mode = information["mode"]
        label += " + " + ("VOI+IG" if mode == "both" else mode.upper())
    return label


def plot_learning(result, output):
    history = result["history"]
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    keys = ("objective", "selection_score", "eye_nll_mean", "choice_nll_mean", "eye_top1", "choice_top1")
    for axis, key in zip(axes.flat, keys):
        for subset in ("train", "validation"):
            axis.plot(epochs, [row[f"{subset}_{key}"] for row in history], label=subset)
        axis.set_title(key.replace("_", " "))
    for axis, key in zip(axes[2], ("q_near", "a_far", "gamma")):
        axis.plot(epochs, [row[key] for row in history])
        axis.axhline(result["config"]["model"]["belief"]["initial"][key], color="gray", linestyle=":")
        axis.set_title(key)
    for axis in axes.flat:
        axis.axvline(result["best_epoch"], color="gray", linestyle="--")
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle(f"Joint {model_label(result)} | seed {result['fit_seed']} | dashed: saved epoch\n"
                 "Objective includes gamma regularization; dotted: initial observation parameter")
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def plot_seeds(results, selected, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for axis, key in zip(axes, ("selection_score", "eye_top1", "choice_top1")):
        axis.scatter([r["fit_seed"] for r in results], [r["validation"][key] for r in results])
        axis.scatter(selected["fit_seed"], selected["validation"][key], color="black", marker="*", s=120)
        axis.set(xlabel="Seed", title="Validation " + key.replace("_", " "))
        axis.grid(alpha=.2)
    fig.suptitle("Optimization variability across seeds; star: validation-selected checkpoint")
    fig.savefig(output / "seed_spread.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Save plots outside the source result directory")
    args = parser.parse_args(argv)
    path, result, results = select_checkpoint(args.result_dir)
    output = args.output_dir if args.output_dir is not None else args.result_dir / "figs" / result["dataset"]
    output.mkdir(parents=True, exist_ok=True)
    plot_learning(result, output)
    plot_seeds(results, result, output)
    summaries = {name: result[name] for name in ("train", "validation")}
    final = args.result_dir / "final/evaluation.joblib"
    if final.exists():
        evaluation = joblib.load(final)
        if evaluation["checkpoint"]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Final evaluation belongs to a different checkpoint.")
        summaries["test"] = evaluation["subsets"]["test"]
    paths = make_geometry(result["config"]["task"]["scale"]).paths
    for subset, values in summaries.items():
        title = f"Joint {model_label(result)} | {subset} | seed {result['fit_seed']} | epoch {result['best_epoch']}"
        plot_prediction_diagnostics(values, paths, title, output / subset)
    print(f"Saved figures under {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
