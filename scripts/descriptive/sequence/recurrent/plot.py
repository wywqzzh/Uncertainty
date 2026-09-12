#!/usr/bin/env python
"""Plot all network starts and the validation-selected checkpoints; never load test."""

import argparse
import hashlib
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root), str(root / "src")]

import joblib
import numpy as np
from scripts.descriptive.sequence.evaluation import select_main, paired_intervals
from scripts.descriptive.sequence.joint import plot as joint
from scripts.descriptive.sequence.attention.plot import plot_attention_error_types
from uncertainty.task.geometry import make_geometry


def plot_learning(main, output):
    fig, axes = joint.plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    keys = ("objective_per_training_prediction", "selection_score", "eye_nll_mean",
            "choice_nll_mean", "eye_top1", "choice_top1")
    for axis, key in zip(axes.flat, keys):
        for subset, color in zip(("train", "validation"), joint.COLORS):
            axis.plot([r["epoch"] for r in main["history"]], [r[f"{subset}_{key}"] for r in main["history"]],
                      color=color, label=subset.upper())
        axis.axvline(main["best_epoch"], color="#555555", linestyle="--", label="Saved epoch")
        axis.set(title=key.replace("_", " "), xlabel="Epoch")
        axis.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle(f"{main['model']} | {main['dataset']} | seed {main['fit_seed']}\n"
                 "Checkpoint selected only by validation eye NLL/fixation + choice NLL/trial")
    joint.save_figure(fig, output / "recurrent_learning_curves.png",
                      "Objective uses fixed TRAIN mean length; frozen gamma regularization constant omitted in curves.")


def plot_spread(groups, selected, output):
    fig, axes = joint.plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    names = list(groups)
    for axis, key in zip(axes.flat, ("eye_top1", "eye_top2", "choice_top1", "choice_top2", "selection_score", "eye_nll_mean")):
        for index, name in enumerate(names):
            results = groups[name]
            offset = np.linspace(-.16, .16, len(results))
            axis.scatter(index + offset, [r["validation"][key] for r in results], color=joint.COLORS[index], s=15, alpha=.6)
            axis.scatter(index, selected[name]["validation"][key], color="black", marker="*", s=150, zorder=4)
        axis.set_xticks(range(len(names)), names)
        axis.set(title="Validation " + key.replace("_", " "))
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("All network initializations; stars are validation-selected checkpoints")
    joint.save_figure(fig, output / "recurrent_seed_spread.png",
                      "Initialization spread is optimization variability, not independent behavioral samples.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=root / "exploration/categorical_sequence/04_recurrent")
    args = parser.parse_args(argv)
    groups = {}
    for path in sorted(args.result_dir.glob("*/data/*/*.joblib")):
        result = joblib.load(path)
        if result["schema_version"] != "sequence-recurrent-v1":
            raise ValueError(f"Unexpected schema: {path}")
        groups.setdefault(result["model"], []).append(result)
    if not groups:
        raise ValueError("No network fit results")
    selected = {name: select_main(results) for name, results in groups.items()}
    reference = next(iter(selected.values()))
    for results in groups.values():
        for result in results:
            if any(result[key] != reference[key] for key in ("config", "split", "anchor_sha256", "feature_schema")):
                raise ValueError("Mixed network configurations or feature sources")
    anchor_path = root / reference["config"]["anchor"]
    if hashlib.sha256(anchor_path.read_bytes()).hexdigest() != reference["anchor_sha256"]:
        raise ValueError("Frozen belief anchor has changed")
    anchor = joblib.load(anchor_path)
    ordered = {"joint-c03": anchor, **selected}
    output = args.result_dir / "figs/comparison"
    dataset = anchor["dataset"]
    paths = make_geometry(1.).paths
    for name, result in selected.items():
        print(f"{name}: seeds={len(groups[name])}; main={result['fit_seed']}; epoch={result['best_epoch']}/{result['epochs']}; "
              f"parameters={result['parameter_count']}; stopped_by_patience={sum(r['stop_reason']=='patience' for r in groups[name])}")
        for subset in ("train", "validation"):
            values = result[subset]
            print(subset, {key: values[key] for key in joint.METRICS + ("selection_score",)})
            title = f"{name} | {dataset} | {subset.upper()} | seed {result['fit_seed']} epoch {result['best_epoch']}"
            joint.plot_prediction_diagnostics(values, paths, title, args.result_dir / name / "figs" / dataset / subset)
        plot_learning(result, args.result_dir / name / "figs" / dataset)
        print("validation paired versus joint-c03", paired_intervals(anchor["validation"], result["validation"]))
    plot_spread(groups, selected, output)
    joint.plot_tradeoff(ordered, output, dataset)
    (output / "joint_tradeoff.png").replace(output / "recurrent_comparison.png")
    joint.plot_step_comparison(ordered, dataset, output)
    plot_attention_error_types(ordered, dataset, output, title="Recurrent benchmark error types", filename="recurrent_error_types.png")
    for name in ("gru16", "gru16-time"):
        if name in selected and "mlp16" in selected:
            print(name, "paired versus mlp16", paired_intervals(selected["mlp16"]["validation"], selected[name]["validation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
