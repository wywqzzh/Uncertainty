#!/usr/bin/env python
"""Plot all network starts and the validation-selected checkpoints; never load test."""

import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root), str(root / "src")]

import joblib
import numpy as np
from scripts.descriptive.sequence.evaluation import select_main, paired_intervals
from scripts.descriptive.sequence.baseline import plot as baseline
from scripts.descriptive.sequence.recurrent.data import load_anchor
from uncertainty.task.geometry import make_geometry


def plot_learning(main, output):
    fig, axes = baseline.plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    keys = ("objective_per_training_prediction", "selection_score", "eye_nll_mean",
            "choice_nll_mean", "eye_top1", "choice_top1")
    for axis, key in zip(axes.flat, keys):
        for subset, color in zip(("train", "validation"), baseline.COLORS):
            axis.plot([r["epoch"] for r in main["history"]], [r[f"{subset}_{key}"] for r in main["history"]],
                      color=color, label=subset.upper())
        axis.axvline(main["best_epoch"], color="#555555", linestyle="--", label="Saved epoch")
        axis.set(title=key.replace("_", " "), xlabel="Epoch")
        axis.grid(alpha=.2)
    axes[0, 0].legend()
    fig.suptitle(f"{main['model']} | {main['dataset']} | seed {main['fit_seed']}\n"
                 "Checkpoint selected only by validation eye NLL/fixation + choice NLL/trial")
    baseline.save_figure(fig, output / "recurrent_learning_curves.png",
                      "Objective uses fixed TRAIN mean length; frozen gamma regularization constant omitted in curves.")


def plot_spread(groups, selected, output):
    fig, axes = baseline.plt.subplots(2, 3, figsize=(18, 9), layout="constrained")
    names = list(groups)
    for axis, key in zip(axes.flat, ("eye_top1", "eye_top2", "choice_top1", "choice_top2", "selection_score", "eye_nll_mean")):
        for index, name in enumerate(names):
            results = groups[name]
            offset = np.linspace(-.16, .16, len(results))
            axis.scatter(index + offset, [r["validation"][key] for r in results], color=baseline.COLORS[index], s=15, alpha=.6)
            axis.scatter(index, selected[name]["validation"][key], color="black", marker="*", s=150, zorder=4)
        axis.set_xticks(range(len(names)), names)
        axis.set(title="Validation " + key.replace("_", " "))
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("All network initializations; stars are validation-selected checkpoints")
    baseline.save_figure(fig, output / "recurrent_seed_spread.png",
                      "Initialization spread is optimization variability, not independent behavioral samples.")


def plot_error_types(selected, dataset, output):
    """Compare saved second-fixation accuracy and all-step conditional errors."""
    pairs = ((3, 4), (5, 6), (10, 9))
    titles = ("Second fixation | Top-1", "Second fixation | Top-2",
              *(f"Observed {observed} -> predicted {predicted}\nAll fixation steps"
                for observed, predicted in pairs))
    figure, axes = baseline.plt.subplots(2, 5, figsize=(23, 9), layout="constrained")
    figure.suptitle(f"Recurrent benchmark error types | {dataset}\n{baseline.CRITERION}\n{baseline.SAME_PARAMS}", fontsize=12)
    labels = [f"{name}\nseed={main['fit_seed']}" for name, main in selected.items()]
    for row, subset in enumerate(baseline.SUBSETS):
        for index, main in enumerate(selected.values()):
            values = main[subset]
            counts = values["step_count"]
            second_n = int(counts[1]) if len(counts) > 1 else 0
            rates = [values[key][1] if second_n else np.nan for key in ("step_top1", "step_top2")]
            normalized, support = baseline.row_normalize(values["confusion"])
            rates.extend(normalized[observed - 1, predicted - 1] for observed, predicted in pairs)
            denominators = [second_n, second_n, *(int(support[observed - 1]) for observed, _ in pairs)]
            for axis, rate, n in zip(axes[row], rates, denominators):
                axis.bar(index, rate, width=.65, color=baseline.COLORS[index % len(baseline.COLORS)])
                label = f"{rate:.1%}\nn={n}" if n else "N/A\nn=0"
                axis.text(index, (rate if n else 0.) + .025, label, ha="center", va="bottom", fontsize=9)
        for column, axis in enumerate(axes[row]):
            axis.set(title=f"{subset.upper()}\n{titles[column]}", ylim=(0, 1.17))
            axis.set_xticks(np.arange(len(labels)), labels, fontsize=9)
            axis.set_yticks(np.linspace(0, 1, 5))
            axis.yaxis.set_major_formatter(baseline.PercentFormatter(1))
            axis.set_ylabel("Accuracy" if column < 2 else "Conditional error rate")
            axis.grid(axis="y", alpha=.2)
    baseline.save_figure(figure, output / "recurrent_error_types.png",
                      "n: trials with a second fixation for Top-1/Top-2; all occurrences of the observed node for errors.\n"
                      "Error rate = specified confusion cell / full observed-node row sum, not a share of errors. "
                      "N/A: no support. Saved train/validation summaries only; no replay.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=root / "exploration/categorical_sequence/04_recurrent")
    parser.add_argument("--belief-snapshot", type=Path, help="Explicit belief YAML for saved checkpoints")
    parser.add_argument("--flat-output", action="store_true", help="Read data/<dataset> and write figs/ under result root")
    args = parser.parse_args(argv)
    groups = {}
    pattern = "data/*/*.joblib" if args.flat_output else "*/data/*/*.joblib"
    for path in sorted(args.result_dir.glob(pattern)):
        result = joblib.load(path)
        if result["schema_version"] != "sequence-recurrent-v1":
            raise ValueError(f"Unexpected schema: {path}")
        load_anchor(result, args.belief_snapshot)
        groups.setdefault(result["model"], []).append(result)
    if not groups:
        raise ValueError("No network fit results")
    selected = {name: select_main(results) for name, results in groups.items()}
    reference = next(iter(selected.values()))
    reference_config = {key: value for key, value in reference["config"].items() if key != "anchor"}
    for results in groups.values():
        for result in results:
            config = {key: value for key, value in result["config"].items() if key != "anchor"}
            if config != reference_config or any(result[key] != reference[key]
                    for key in ("split", "anchor_sha256", "feature_schema")):
                raise ValueError("Mixed network configurations or feature sources")
    output = args.result_dir / "figs/comparison"
    dataset = reference["dataset"]
    paths = make_geometry(1.).paths
    for name, result in selected.items():
        model_dir = args.result_dir if args.flat_output else args.result_dir / name
        print(f"{name}: seeds={len(groups[name])}; main={result['fit_seed']}; epoch={result['best_epoch']}/{result['epochs']}; "
              f"parameters={result['parameter_count']}; stopped_by_patience={sum(r['stop_reason']=='patience' for r in groups[name])}")
        for subset in ("train", "validation"):
            values = result[subset]
            print(subset, {key: values[key] for key in baseline.METRICS + ("selection_score",)})
            title = f"{name} | {dataset} | {subset.upper()} | seed {result['fit_seed']} epoch {result['best_epoch']}"
            baseline.plot_prediction_diagnostics(values, paths, title, model_dir / "figs" / dataset / subset)
        plot_learning(result, model_dir / "figs" / dataset)
    plot_spread(groups, selected, output)
    baseline.plot_tradeoff(selected, output, dataset)
    (output / "prediction_tradeoff.png").replace(output / "recurrent_comparison.png")
    baseline.plot_step_comparison(selected, dataset, output)
    plot_error_types(selected, dataset, output)
    for name in ("linear43", "gru16", "gru16-time"):
        if name in selected and "mlp16" in selected:
            print(name, "paired versus mlp16", paired_intervals(selected["mlp16"]["validation"], selected[name]["validation"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
