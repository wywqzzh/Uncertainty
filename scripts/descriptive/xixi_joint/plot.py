#!/usr/bin/env python
"""Plot Xixi joint fits and paired comparisons against the saved fixed-belief results."""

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

from scripts.descriptive.differentiable.plot import main as plot_fit
from scripts.descriptive.differentiable.evaluate import select_checkpoint
from scripts.descriptive.sequence.evaluation import paired_intervals


DEFAULT_OUTPUT = ROOT / "exploration/categorical_differentiable_xixi"
REFERENCES = {
    "linear": (ROOT / "exploration/categorical_sequence_linear_eye/final/evaluation.joblib", "linear43"),
    "mlp": (ROOT / "exploration/categorical_sequence/final/evaluation.joblib", "mlp16"),
}
COLORS = {"Fixed linear43": "#326b9b", "Joint linear43": "#c05b40",
          "Fixed MLP16": "#6889a6", "Joint MLP16": "#dba080",
          "Joint local V/U/bias": "#5f8a5f"}
JOINT_LABELS = {
    "linear": "Joint linear43",
    "mlp": "Joint MLP16",
    "local": "Joint local V/U/bias",
}
NOTE = "Same sessions. Fixed MLP: 300 epochs / patience 30; other fits: 1500 / 100. Selection uses validation only."


def load_comparison(result_dir):
    """Use saved test evaluations; check checkpoint and trial alignment before pairing."""
    candidates = {}
    selected = {}
    intervals = {}
    for kind, (reference_path, reference_name) in REFERENCES.items():
        directory = result_dir / kind
        checkpoint, selected[kind], _ = select_checkpoint(directory)
        current = joblib.load(directory / "final/evaluation.joblib")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if current["checkpoint"]["sha256"] != digest:
            raise ValueError(f"Final evaluation does not match the selected checkpoint: {kind}")
        reference = joblib.load(reference_path)
        if reference["split"] != current["config"]["split"]:
            raise ValueError("Historical comparison must use the same dataset and session split.")
        old = reference["candidates"][reference_name]
        label = "linear43" if kind == "linear" else "MLP16"
        candidates[f"Fixed {label}"] = old
        candidates[f"Joint {label}"] = current["subsets"]
        intervals[kind] = {}
        for subset in ("train", "validation", "test"):
            intervals[kind][subset] = paired_intervals(old[subset], current["subsets"][subset])
    return candidates, selected, intervals


def load_joint_readouts(result_dir):
    candidates = {}
    selected = {}
    for kind, label in JOINT_LABELS.items():
        directory = result_dir / kind
        final = directory / "final/evaluation.joblib"
        if not final.exists():
            continue
        checkpoint, selected[kind], _ = select_checkpoint(directory)
        current = joblib.load(final)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if current["checkpoint"]["sha256"] != digest:
            raise ValueError(f"Final evaluation does not match the selected checkpoint: {kind}")
        candidates[label] = current["subsets"]
    return candidates, selected


def save_figure(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_metrics(candidates, output, note):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    names = list(candidates)
    labels = [name.replace(" ", "\n", 1) for name in names]
    measures = (("eye_top1", "Eye Top-1"), ("choice_top1", "Choice Top-1"), ("eye_nll_mean", "Eye NLL / fixation"))
    for row, subset in enumerate(("validation", "test")):
        for column, (key, title) in enumerate(measures):
            axis = axes[row, column]
            values = [candidates[name][subset][key] for name in names]
            for index, name in enumerate(names):
                hatch = "//" if name.startswith("Fixed") else None
                axis.bar(index, values[index], color=COLORS[name], edgecolor="white", hatch=hatch)
            if key.endswith("top1"):
                axis.set_ylim(0, 1)
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                annotations = [f"{value:.2%}" for value in values]
            else:
                axis.set_ylim(0, max(values) * 1.25)
                annotations = [f"{value:.4f}" for value in values]
            for index, text in enumerate(annotations):
                axis.annotate(text, (index, values[index]), xytext=(0, 5), textcoords="offset points", ha="center")
            axis.set_xticks(range(len(names)), labels)
            axis.set_title(f"{subset.upper()} | {title}")
            axis.set_axisbelow(True)
            axis.grid(axis="y", alpha=.2)
    fig.suptitle("Xixi c0.0625 | fixed-belief versus joint optimization", fontsize=15)
    fig.supxlabel(note, fontsize=9)
    save_figure(fig, output / "prediction_comparison.png")


def plot_joint_metrics(candidates, output, note):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    names = list(candidates)
    labels = [name.replace(" ", "\n", 1).replace(" V/U/bias", "\nV/U/bias") for name in names]
    measures = (("eye_top1", "Eye Top-1"), ("choice_top1", "Choice Top-1"), ("eye_nll_mean", "Eye NLL / fixation"))
    for row, subset in enumerate(("validation", "test")):
        for column, (key, title) in enumerate(measures):
            axis = axes[row, column]
            values = [candidates[name][subset][key] for name in names]
            for index, name in enumerate(names):
                axis.bar(index, values[index], color=COLORS[name], edgecolor="white")
            if key.endswith("top1"):
                axis.set_ylim(0, 1)
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                annotations = [f"{value:.2%}" for value in values]
            else:
                axis.set_ylim(0, max(values) * 1.25)
                annotations = [f"{value:.4f}" for value in values]
            for index, text in enumerate(annotations):
                axis.annotate(text, (index, values[index]), xytext=(0, 5), textcoords="offset points", ha="center")
            axis.set_xticks(range(len(names)), labels)
            axis.set_title(f"{subset.upper()} | {title}")
            axis.set_axisbelow(True)
            axis.grid(axis="y", alpha=.2)
    fig.suptitle("Xixi c0.0625 | joint optimization readout comparison", fontsize=15)
    fig.supxlabel(note, fontsize=9)
    save_figure(fig, output / "joint_readout_comparison.png")


def plot_local_differences(candidates, output):
    local = "Joint local V/U/bias"
    if local not in candidates:
        return
    references = [name for name in ("Joint linear43", "Joint MLP16") if name in candidates]
    if not references:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    measures = (("eye_top1", "Eye Top-1 change (percentage points)", 100),
                ("choice_top1", "Choice Top-1 change (percentage points)", 100),
                ("eye_nll_mean", "Eye NLL change (lower is better)", 1))
    intervals = {name: paired_intervals(candidates[name]["test"], candidates[local]["test"])
                 for name in references}
    for axis, (key, title, scale) in zip(axes, measures):
        for row, name in enumerate(references):
            result = intervals[name][key]
            center = scale * result["difference"]
            lower = scale * result["lower"]
            upper = scale * result["upper"]
            axis.hlines(row, lower, upper, color=COLORS[local], linewidth=2)
            axis.plot(center, row, "o", color=COLORS[local])
            axis.annotate(f"{center:+.3f} [{lower:+.3f}, {upper:+.3f}]", (center, row),
                          xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9)
        axis.axvline(0, color="#555555", linestyle="--")
        axis.set_yticks(range(len(references)), [name.replace("Joint ", "") for name in references])
        axis.set_ylim(-.5, len(references) - .4)
        axis.margins(x=.3)
        axis.set_xlabel(title)
        axis.grid(axis="x", alpha=.2)
    fig.suptitle("Test: local V/U/bias minus previous joint readouts | paired trial bootstrap, 95% intervals")
    fig.supxlabel("2,000 resamples within each observed session; intervals condition on these sessions.", fontsize=9)
    save_figure(fig, output / "local_minus_previous_readouts.png")


def plot_differences(intervals, output, note):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    measures = (("eye_top1", "Eye Top-1 change (percentage points)", 100),
                ("choice_top1", "Choice Top-1 change (percentage points)", 100),
                ("eye_nll_mean", "Eye NLL change (lower is better)", 1))
    for axis, (key, title, scale) in zip(axes, measures):
        for row, kind in enumerate(("linear", "mlp")):
            result = intervals[kind]["test"][key]
            center = scale * result["difference"]
            lower = scale * result["lower"]
            upper = scale * result["upper"]
            axis.hlines(row, lower, upper, color="#c05b40", linewidth=2)
            axis.plot(center, row, "o", color="#c05b40")
            axis.annotate(f"{center:+.3f} [{lower:+.3f}, {upper:+.3f}]", (center, row),
                          xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9)
        axis.axvline(0, color="#555555", linestyle="--")
        axis.set_yticks([0, 1], ["linear43", "MLP16"])
        axis.set_ylim(-.5, 1.6)
        axis.margins(x=.3)
        axis.set_xlabel(title)
        axis.grid(axis="x", alpha=.2)
    fig.suptitle("Test: joint minus fixed | paired trial bootstrap, 95% intervals")
    fig.supxlabel("2,000 resamples within each observed session; intervals condition on these sessions.\n" + note, fontsize=9)
    save_figure(fig, output / "paired_test_differences.png")


def plot_steps(candidates, output):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), layout="constrained")
    for axis, subset in zip(axes, ("validation", "test")):
        for name, result in candidates.items():
            values = result[subset]
            steps = np.arange(1, len(values["step_count"]) + 1)
            supported = values["step_count"] > 0
            style = "--" if name.startswith("Fixed") else "-"
            marker = "o" if "linear" in name else "s"
            axis.plot(steps[supported], values["step_top1"][supported], linestyle=style,
                      marker=marker, markersize=4, color=COLORS[name], label=name)
        support = next(iter(candidates.values()))[subset]["step_count"]
        axis.set_title(subset.upper())
        axis.set(xlabel="Fixation step", ylabel="Eye Top-1", ylim=(0, 1.05))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xticks(steps, [f"{step}\nn={count}" for step, count in zip(steps, support)], fontsize=8)
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=9)
    fig.suptitle("Accuracy by fixation step | n is the number of observed fixations")
    fig.supxlabel("Later steps may have very small support; consult n before interpreting differences.", fontsize=9)
    save_figure(fig, output / "accuracy_by_step.png")


def print_results(candidates, selected, intervals):
    print("\nModel                 subset       eye_top1 choice_top1 eye_NLL choice_NLL selection")
    for name, result in candidates.items():
        for subset in ("train", "validation", "test"):
            values = result[subset]
            print(f"{name:21} {subset:10} {values['eye_top1']:9.4%} {values['choice_top1']:11.4%} "
                  f"{values['eye_nll_mean']:7.4f} {values['choice_nll_mean']:10.4f} {values['selection_score']:9.4f}")
    for kind, result in selected.items():
        row = result["history"][result["best_epoch"] - 1]
        print(f"\n{kind}: seed={result['fit_seed']}, epoch={result['best_epoch']}/{result['epochs']}")
        for name in ("q_near", "a_far", "gamma"):
            print(f"  {name}: {result['config']['model']['belief']['initial'][name]:.6f} -> {row[name]:.6f}")
        print("  Test joint-minus-fixed intervals:", intervals[kind]["test"])
    print(NOTE)


def print_joint_results(candidates, selected):
    if not candidates:
        return
    print("\nJoint readout comparison")
    print("Model                 subset       eye_top1 choice_top1 eye_NLL choice_NLL selection")
    for name, result in candidates.items():
        for subset in ("train", "validation", "test"):
            values = result[subset]
            print(f"{name:21} {subset:10} {values['eye_top1']:9.4%} {values['choice_top1']:11.4%} "
                  f"{values['eye_nll_mean']:7.4f} {values['choice_nll_mean']:10.4f} {values['selection_score']:9.4f}")
    for kind, result in selected.items():
        row = result["history"][result["best_epoch"] - 1]
        print(f"\n{kind}: seed={result['fit_seed']}, epoch={result['best_epoch']}/{result['epochs']}")
        for name in ("q_near", "a_far", "gamma"):
            print(f"  {name}: {result['config']['model']['belief']['initial'][name]:.6f} -> {row[name]:.6f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    candidates, selected, intervals = load_comparison(args.result_dir)
    for kind in JOINT_LABELS:
        if (args.result_dir / kind / "data").exists():
            plot_fit(["--result-dir", str(args.result_dir / kind)])
    output = args.result_dir / "figs"
    output.mkdir(parents=True, exist_ok=True)
    starts = []
    for kind, result in selected.items():
        starts.append(f"{kind}={result['config']['count']}")
    note = NOTE + "\nHistorical: 50 starts; joint: " + ", ".join(starts) + "."
    plot_metrics(candidates, output, note)
    plot_differences(intervals, output, note)
    plot_steps(candidates, output)
    print_results(candidates, selected, intervals)
    joint_candidates, joint_selected = load_joint_readouts(args.result_dir)
    if len(joint_candidates) >= 2:
        plot_joint_metrics(joint_candidates, output, "Selection uses validation only; each joint readout shown from one saved start.")
        plot_local_differences(joint_candidates, output)
        print_joint_results(joint_candidates, joint_selected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
