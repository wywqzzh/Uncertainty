#!/usr/bin/env python
"""Compare already frozen/evaluated candidates; this script never replays or fits."""

import argparse
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root), str(root / "src")]

import joblib
import numpy as np
from scripts.descriptive.sequence.evaluation import paired_intervals
from scripts.descriptive.sequence.baseline.plot import plt, save_figure
from matplotlib.ticker import PercentFormatter


def metric_bars(candidates, keys, filename, output):
    fig, axes = plt.subplots(1, len(keys), figsize=(8 * len(keys), 11), layout="constrained", squeeze=False)
    names = list(candidates)
    y = np.arange(len(names))
    for axis, key in zip(axes[0], keys):
        for index, (subset, color) in enumerate(zip(("train", "validation", "test"), ("#326b9b", "#c28c31", "#37836c"))):
            values = [candidates[name][subset][key] for name in names]
            bars = axis.barh(y + (index - 1) * .24, values, height=.22, label=subset.upper(), color=color)
            axis.bar_label(bars, labels=[f"{v:.1%}" if "top" in key else f"{v:.3f}" for v in values], fontsize=7, padding=2)
        axis.set_yticks(y, [name.replace("-", " ") for name in names])
        axis.invert_yaxis()
        axis.set(title=key.replace("_", " "), xlabel="Accuracy" if "top" in key else "Nats per prediction/trial")
        axis.grid(axis="x", alpha=.2)
        if "top" in key:
            axis.set_xlim(0, 1.03)
            axis.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            axis.set_xlim(0, max(candidates[n][s][key] for n in names for s in ("train", "validation", "test")) * 1.15)
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("Frozen candidates | identical checkpoint on all three subsets\n"
                 "One held-out evaluation after all training/validation selection")
    save_figure(fig, output / filename,
                "Sessions are chronological and disjoint. Historical whole-data experiments predate this holdout protocol.")


def plot_gaps(candidates, output):
    names = list(candidates)
    fig, axes = plt.subplots(1, 4, figsize=(24, 10), layout="constrained")
    for axis, key in zip(axes, ("eye_top1", "choice_top1", "eye_nll_mean", "choice_nll_mean")):
        values = [candidates[n]["train"][key] - candidates[n]["test"][key] for n in names]
        if "nll" in key:
            values = [-v for v in values]
        axis.barh(names, values, color=["#c05b40" if v > 0 else "#37836c" for v in values])
        axis.axvline(0, color="#555555", linewidth=1)
        axis.invert_yaxis()
        axis.set(title=key.replace("_", " "), xlabel="Train - test" if "top" in key else "Test - train")
        axis.grid(axis="x", alpha=.2)
    fig.suptitle("Generalization gap | positive values indicate worse test performance")
    save_figure(fig, output / "generalization_gap.png",
                "Different sessions may include behavioral drift; a gap alone does not identify overfitting.")


def session_metrics(values, session):
    mask = np.asarray(values["sessions"]) == session
    n = values["trial_prediction_count"][mask].sum()
    return {"eye_top1": float(values["trial_eye_hits1"][mask].sum() / n),
            "eye_top2": float(values["trial_eye_hits2"][mask].sum() / n),
            "choice_top1": float(values["trial_choice_hits1"][mask].mean()),
            "choice_top2": float(values["trial_choice_hits2"][mask].mean()),
            "eye_nll_mean": float(values["trial_eye_nll"][mask].sum() / n),
            "choice_nll_mean": float(values["trial_choice_nll"][mask].mean())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "exploration/categorical_sequence/final/evaluation.joblib")
    parser.add_argument("--output-dir", type=Path, default=root / "exploration/categorical_sequence/figs/retained_comparison")
    parser.add_argument("--models", nargs="+", default=["baseline", "mlp16", "gru16", "gru16-time"],
                        help="Retained candidates; use 'all' for the historical nine-model comparison")
    args = parser.parse_args(argv)
    result = joblib.load(args.input)
    if result["schema_version"] != "sequence-final-v1":
        raise ValueError("Expected the frozen final evaluation artifact")
    candidates = result["candidates"]
    if args.models != ["all"]:
        candidates = {name: candidates[name] for name in args.models}
    for keys, filename in ((("eye_top1", "eye_top2"), "train_test_fixation_accuracy.png"),
                           (("choice_top1", "choice_top2"), "train_test_choice_accuracy.png"),
                           (("eye_nll_mean", "choice_nll_mean"), "train_test_nll.png")):
        metric_bars(candidates, keys, filename, args.output_dir)
    plot_gaps(candidates, args.output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), layout="constrained")
    for name, row in candidates.items():
        values = row["test"]
        count = values["step_count"]
        for axis, key in zip(axes, ("step_top1", "step_top2")):
            axis.plot(np.arange(1, len(count) + 1), np.where(count > 0, values[key], np.nan), marker=".", label=name)
            axis.set(title="TEST " + key, xlabel="Fixation step", ylabel="Accuracy", ylim=(0, 1))
    axes[0].legend(fontsize=8)
    fig.suptitle("Teacher-forced test accuracy | selected only by validation")
    save_figure(fig, args.output_dir / "test_step_accuracy.png",
                "Later steps contain fewer trials; refer to support counts in the saved evaluation.")
    for name, row in candidates.items():
        print(name, "seed", row["fit_seed"], "epoch", row.get("best_epoch"))
        for subset in ("train", "validation", "test"):
            print(subset, {key: row[subset][key] for key in ("eye_top1", "eye_top2", "choice_top1", "choice_top2",
                                                            "eye_nll_mean", "choice_nll_mean", "selection_score")})
        print("test paired versus baseline", paired_intervals(candidates["baseline"]["test"], row["test"]))
        for session in result["split"]["test_sessions"]:
            print("test session", session, session_metrics(row["test"], session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
