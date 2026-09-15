#!/usr/bin/env python
"""Compare local, linear and MLP Bayesian dynamic decision readouts across contrasts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.descriptive.bayesian_dynamic_decision.common import DATASETS, load_result
from scripts.descriptive.bayesian_dynamic_decision.plot import observation_accuracy, parameters, row_normalized
from uncertainty.task import make_geometry


READOUTS = ("local", "linear", "mlp")
SUBJECTS = ("Xixi", "Yaya")
CONTRASTS = ("1", "0.25", "0.125", "0.0625")
CONDITIONS = ("pooled", "1", "0.25", "0.125", "0.0625")
COLORS = {"local": "#315b8a", "linear": "#c05843", "mlp": "#42855b"}
ALPHAS = {"pooled": 1.0, "1": 0.78, "0.25": 0.60, "0.125": 0.43, "0.0625": 0.28}
RESULT_DIRS = {
    "local": ROOT / "exploration" / "bayesian_dynamic_decision_local",
    "linear": ROOT / "exploration" / "bayesian_dynamic_decision_linear",
    "mlp": ROOT / "exploration" / "bayesian_dynamic_decision_mlp",
}


def dataset_name(subject: str, condition: str) -> str:
    if condition == "pooled":
        return {"Xixi": "Xixi15_dedup", "Yaya": "Yaya20_dedup"}[subject]
    return f"{subject}_mask_bhv-c{condition}_dedup"


def condition_label(subject: str, condition: str) -> str:
    return subject if condition == "pooled" else f"{subject}-{condition}"


def column_title(subject: str, condition: str) -> str:
    return subject if condition == "pooled" else f"c={condition}"


def load_results(result_dirs: dict[str, Path]) -> dict[tuple[str, str, str], dict]:
    return {
        (readout, subject, condition): load_result(
            result_dirs[readout] / "data" / dataset_name(subject, condition) / f"{dataset_name(subject, condition)}_seed-1234.joblib"
        )
        for readout in READOUTS
        for subject in SUBJECTS
        for condition in CONDITIONS
    }


def simple_axes(axes) -> None:
    for axis in np.ravel(axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.18)


def save(figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)
    print(f"saved {output}", flush=True)


def condition_legend(subject: str) -> list[Line2D]:
    return [
        Line2D([0], [0], color="black", lw=2.2, alpha=ALPHAS[condition], label=condition_label(subject, condition))
        for condition in CONDITIONS
    ]


def model_legend() -> list[Line2D]:
    return [Line2D([0], [0], color=COLORS[readout], lw=2.6, label=readout) for readout in READOUTS]


def plot_event_accuracy(results: dict, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained", sharey=True)
    figure.suptitle("Exploration Top-1 Accuracy")
    limit = 10
    for axis, subject in zip(axes, SUBJECTS):
        for readout in READOUTS:
            for condition in CONDITIONS:
                metrics = results[(readout, subject, condition)]["test"]
                values = metrics["step_top1"][:limit]
                steps = np.arange(1, len(values) + 1)
                axis.plot(
                    steps,
                    values,
                    color=COLORS[readout],
                    alpha=ALPHAS[condition],
                    lw=2.4 if condition in ("pooled", "1") else 2.0,
                    marker="o",
                    ms=3,
                )
        axis.set(xlabel="Fixation event", ylabel="Top-1 accuracy", ylim=(0, 1))
        axis.set_xlim(.5, limit + .5)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(handles=model_legend() + condition_legend(subject), fontsize=8, frameon=False, ncol=2)
    simple_axes(axes)
    save(figure, output_dir / "1.1_event_accuracy_by_fixation.png")


def accuracy_interval(metrics: dict, target: str, draws: int = 2000, seed: int = 20260914) -> tuple[float, float, float]:
    if target == "eye_top1":
        hits = np.asarray(metrics["trial_eye_hits1"], dtype=float)
        counts = np.asarray(metrics["trial_prediction_count"], dtype=float)
    elif target == "eye_top2":
        hits = np.asarray(metrics["trial_eye_hits2"], dtype=float)
        counts = np.asarray(metrics["trial_prediction_count"], dtype=float)
    else:
        hits = np.asarray(metrics["trial_choice_hits1"], dtype=float)
        counts = np.ones_like(hits)
    estimate = float(hits.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=float)
    for start in range(0, draws, 200):
        stop = min(start + 200, draws)
        index = rng.integers(0, len(hits), size=(stop - start, len(hits)))
        samples[start:stop] = hits[index].sum(axis=1) / counts[index].sum(axis=1)
    lower, upper = np.quantile(samples, (.025, .975))
    return estimate, float(lower), float(upper)


def plot_overall_accuracy(results: dict, output_dir: Path, target: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained", sharey=True)
    titles = {
        "eye_top1": "Exploration Top-1 Accuracy",
        "eye_top2": "Exploration Top-2 Accuracy",
        "choice_top1": "Choice Accuracy",
    }
    filenames = {
        "eye_top1": "1.2_overall_eye_accuracy.png",
        "eye_top2": "1.3_overall_eye_top2_accuracy.png",
        "choice_top1": "1.4_overall_choice_accuracy.png",
    }
    ylabels = {
        "eye_top1": "Top-1 accuracy",
        "eye_top2": "Top-2 accuracy",
        "choice_top1": "Top-1 accuracy",
    }
    baselines = {"eye_top1": 1 / 14, "eye_top2": 2 / 14}
    title = titles[target]
    filename = filenames[target]
    figure.suptitle(title)
    width = .17
    offsets = np.linspace(-2 * width, 2 * width, len(CONDITIONS))
    group_positions = np.arange(len(READOUTS))
    for axis, subject in zip(axes, SUBJECTS):
        for offset, condition in zip(offsets, CONDITIONS):
            values, lower, upper = [], [], []
            for readout in READOUTS:
                estimate, low, high = accuracy_interval(results[(readout, subject, condition)]["test"], target)
                values.append(estimate)
                lower.append(estimate - low)
                upper.append(high - estimate)
            axis.bar(
                group_positions + offset,
                values,
                width=width,
                color=[COLORS[readout] for readout in READOUTS],
                alpha=ALPHAS[condition],
                edgecolor="black" if condition in ("pooled", "1") else "none",
                linewidth=.5,
                yerr=np.vstack((lower, upper)),
                capsize=3,
                label=condition_label(subject, condition),
            )
            for x, value, high in zip(group_positions + offset, values, upper):
                axis.text(x, value + high + .02, f"{100 * value:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
        top = 1.0 if target in ("eye_top2", "choice_top1") else .8
        axis.set(xticks=group_positions, xticklabels=READOUTS,
                 xlabel="Readout", ylabel=ylabels[target], ylim=(0, top))
        if target in baselines:
            axis.axhline(baselines[target], color="#555555", linestyle=":", linewidth=1.2,
                         label=f"baseline {100 * baselines[target]:.1f}")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.legend(fontsize=8, frameon=False, ncol=2)
    simple_axes(axes)
    save(figure, output_dir / filename)


def plot_observation(results: dict, output_dir: Path) -> None:
    geometry = make_geometry(1.0)
    maximum = float(geometry.distances.max())
    distances = np.linspace(0, maximum, 301)
    figure, axes = plt.subplots(3, 2, figsize=(12, 11), layout="constrained", sharex=True, sharey=True)
    figure.suptitle("Observation Function")
    for row, readout in enumerate(READOUTS):
        for column, subject in enumerate(SUBJECTS):
            axis = axes[row, column]
            for condition in CONDITIONS:
                result = results[(readout, subject, condition)]
                axis.plot(
                    distances,
                    observation_accuracy(distances, maximum, **parameters(result)),
                    color=COLORS[readout],
                    alpha=ALPHAS[condition],
                    lw=2.5 if condition in ("pooled", "1") else 2.0,
                    label=condition_label(subject, condition),
                )
            axis.axhline(1 / 6, color="#777777", ls=":", lw=1)
            axis.set(xlabel="Task distance", ylabel="q(d)", ylim=(0, 1.1))
            axis.set_yticks(np.linspace(0, 1, 6))
            if row == 0:
                axis.legend(fontsize=8, frameon=False)
    simple_axes(axes)
    save(figure, output_dir / "2_observation_qd_by_readout.png")


def tinted_cmap(color: str, alpha: float):
    rgb = np.array(to_rgb(color))
    pale = 1.0 - alpha * (1.0 - rgb)
    return LinearSegmentedColormap.from_list("tint", [(1, 1, 1), tuple(pale), tuple(rgb)])


def heatmap(axis, matrix: np.ndarray, readout: str, condition: str) -> None:
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap=tinted_cmap(COLORS[readout], ALPHAS[condition]), aspect="equal")
    axis.set_xticks([])
    axis.set_yticks([])
    return image


def plot_heatmap_grid(results: dict, subject: str, key: str, size: int, output: Path) -> None:
    figure, axes = plt.subplots(3, 5, figsize=(16, 9), layout="constrained")
    label = "Exploration Prediction" if key == "confusion" else "Choice Prediction"
    figure.suptitle(f"{subject} {label} Heatmap")
    last_image = None
    for row, readout in enumerate(READOUTS):
        for column, condition in enumerate(CONDITIONS):
            result = results[(readout, subject, condition)]
            matrix = row_normalized(result["test"][key])
            axis = axes[row, column]
            last_image = heatmap(axis, matrix, readout, condition)
            if row == 0:
                axis.set_title(column_title(subject, condition), fontsize=10)
            if column == 0:
                axis.set_ylabel(f"{readout}\nTrue", fontsize=10)
            if row == len(READOUTS) - 1:
                axis.set_xlabel("Predicted", fontsize=10)
    for axis in axes.flat:
        ticks = np.arange(size)
        labels = np.arange(1, size + 1)
        axis.set_xticks(ticks, labels, fontsize=6)
        axis.set_yticks(ticks, labels, fontsize=6)
        axis.tick_params(length=0)
    figure.colorbar(last_image, ax=axes.ravel().tolist(), shrink=.75, label="Row-normalized probability")
    save(figure, output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision_readout_comparison")
    parser.add_argument("--local-dir", type=Path, default=RESULT_DIRS["local"])
    parser.add_argument("--linear-dir", type=Path, default=RESULT_DIRS["linear"])
    parser.add_argument("--mlp-dir", type=Path, default=RESULT_DIRS["mlp"])
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    result_dirs = {"local": args.local_dir, "linear": args.linear_dir, "mlp": args.mlp_dir}
    results = load_results(result_dirs)
    output = args.output_dir / "figs"
    plot_event_accuracy(results, output)
    plot_overall_accuracy(results, output, "eye_top1")
    plot_overall_accuracy(results, output, "eye_top2")
    plot_overall_accuracy(results, output, "choice_top1")
    plot_observation(results, output)
    for subject in SUBJECTS:
        eye_prefix = {"Xixi": "3.1", "Yaya": "3.2"}[subject]
        choice_prefix = {"Xixi": "4.1", "Yaya": "4.2"}[subject]
        plot_heatmap_grid(results, subject, "confusion", 14, output / f"{eye_prefix}_{subject}_eye_prediction_heatmaps.png")
        plot_heatmap_grid(results, subject, "choice_confusion", 8, output / f"{choice_prefix}_{subject}_path_choice_heatmaps.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
