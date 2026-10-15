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

from scripts.descriptive.bayesian_dynamic_decision.common import READOUT_DIRS, RESULT_DIR, load_result
from scripts.descriptive.bayesian_dynamic_decision.plot import observation_accuracy, parameters, row_normalized
from uncertainty.task import make_geometry


READOUTS = ("local", "linear", "mlp")
SUBJECTS = ("Xixi", "Yaya")
CONDITIONS = ("pooled", "1", "0.25", "0.125", "0.0625")
COLORS = {"local": "#315b8a", "linear": "#c05843", "mlp": "#42855b"}
ALPHAS = {"pooled": 1.0, "1": 0.78, "0.25": 0.60, "0.125": 0.43, "0.0625": 0.28}
RESULT_DIRS = READOUT_DIRS


def dataset_name(subject: str, condition: str) -> str:
    if condition == "pooled":
        return {"Xixi": "Xixi15_dedup", "Yaya": "Yaya20_dedup"}[subject]
    return f"{subject}_mask_bhv-c{condition}_dedup"


def condition_label(subject: str, condition: str) -> str:
    return subject if condition == "pooled" else f"{subject}-{condition}"


def column_title(subject: str, condition: str) -> str:
    return subject if condition == "pooled" else f"c={condition}"


def result_path(result_dir: Path, subject: str, condition: str) -> Path:
    dataset = dataset_name(subject, condition)
    return result_dir / "data" / dataset / f"{dataset}_seed-1234.joblib"


def available_readouts(result_dirs: dict[str, Path]) -> tuple[str, ...]:
    readouts = []
    for readout in READOUTS:
        present = any(
            result_path(result_dirs[readout], subject, condition).exists()
            for subject in SUBJECTS
            for condition in CONDITIONS
        )
        if present:
            readouts.append(readout)
        else:
            print(f"skip missing readout results: {readout}", flush=True)
    if not readouts:
        raise FileNotFoundError("No fitted readout results found.")
    return tuple(readouts)


def load_results(result_dirs: dict[str, Path]) -> dict[tuple[str, str, str], dict]:
    return {
        (readout, subject, condition): load_result(result_path(result_dirs[readout], subject, condition))
        for readout in READOUTS
        for subject in SUBJECTS
        for condition in CONDITIONS
        if result_path(result_dirs[readout], subject, condition).exists()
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
    figure.suptitle("Fixation Top-1 Accuracy")
    limit = 10
    for axis, subject in zip(axes, SUBJECTS):
        for readout in READOUTS:
            for condition in CONDITIONS:
                result = results.get((readout, subject, condition))
                if result is None:
                    continue
                metrics = result["test"]
                values = metrics["fixation_step_top1"][:limit]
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
    save(figure, output_dir / "1.1_fixation_accuracy_by_event.png")


def accuracy_interval(metrics: dict, target: str, draws: int = 2000, seed: int = 20260914) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    if target == "balanced_stop_top1":
        continue_hits = np.asarray(metrics["trial_continue_hits1"], dtype=float)
        continue_counts = np.asarray(metrics["trial_continue_count"], dtype=float)
        terminal_hits = np.asarray(metrics["trial_terminal_stop_hits1"], dtype=float)
        terminal_counts = np.asarray(metrics["trial_terminal_stop_count"], dtype=float)
        continue_score = continue_hits.sum() / continue_counts.sum() if continue_counts.sum() else 0.0
        terminal_score = terminal_hits.sum() / terminal_counts.sum()
        estimate = 0.5 * (continue_score + terminal_score)
        samples = np.empty(draws, dtype=float)
        for start in range(0, draws, 200):
            stop = min(start + 200, draws)
            index = rng.integers(0, len(terminal_hits), size=(stop - start, len(terminal_hits)))
            sampled_continue_count = continue_counts[index].sum(axis=1)
            sampled_continue = np.divide(
                continue_hits[index].sum(axis=1),
                sampled_continue_count,
                out=np.zeros(stop - start, dtype=float),
                where=sampled_continue_count > 0,
            )
            sampled_terminal = terminal_hits[index].sum(axis=1) / terminal_counts[index].sum(axis=1)
            samples[start:stop] = 0.5 * (sampled_continue + sampled_terminal)
        lower, upper = np.quantile(samples, (.025, .975))
        return float(estimate), float(lower), float(upper)

    if target == "fixation_top1":
        hits = np.asarray(metrics["trial_fixation_hits1"], dtype=float)
        counts = np.asarray(metrics["trial_fixation_count"], dtype=float)
    elif target == "fixation_top2":
        hits = np.asarray(metrics["trial_fixation_hits2"], dtype=float)
        counts = np.asarray(metrics["trial_fixation_count"], dtype=float)
    elif target == "stop_top1":
        hits = np.asarray(metrics["trial_stop_hits1"], dtype=float)
        counts = np.asarray(metrics["trial_stop_count"], dtype=float)
    else:
        hits = np.asarray(metrics["trial_choice_hits1"], dtype=float)
        counts = np.ones_like(hits)
    estimate = float(hits.sum() / counts.sum())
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
        "fixation_top1": "Fixation Top-1 Accuracy",
        "fixation_top2": "Fixation Top-2 Accuracy",
        "balanced_stop_top1": "Balanced Stop Accuracy",
        "choice_top1": "Choice Accuracy",
    }
    filenames = {
        "fixation_top1": "1.2_overall_fixation_accuracy.png",
        "fixation_top2": "1.3_overall_fixation_top2_accuracy.png",
        "balanced_stop_top1": "1.4_overall_stop_accuracy.png",
        "choice_top1": "1.5_overall_choice_accuracy.png",
    }
    baselines = {"fixation_top1": 1 / 14, "fixation_top2": 2 / 14, "balanced_stop_top1": .5}
    figure.suptitle(titles[target])
    width = .17
    offsets = np.linspace(-2 * width, 2 * width, len(CONDITIONS))
    group_positions = np.arange(len(READOUTS))
    for axis, subject in zip(axes, SUBJECTS):
        for offset, condition in zip(offsets, CONDITIONS):
            values, lower, upper = [], [], []
            for readout in READOUTS:
                result = results.get((readout, subject, condition))
                estimate, low, high = ((np.nan, np.nan, np.nan) if result is None
                                       else accuracy_interval(result["test"], target))
                values.append(estimate)
                lower.append(estimate - low)
                upper.append(high - estimate)
            if not np.isfinite(values).any():
                continue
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
                if np.isfinite(value):
                    axis.text(x, value + high + .02, f"{100 * value:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)
        axis.set(xticks=group_positions, xticklabels=READOUTS,
                 xlabel="Readout", ylabel="Top-1 accuracy", ylim=(0, 1))
        if target in baselines:
            axis.axhline(baselines[target], color="#555555", linestyle=":", linewidth=1.2,
                         label=f"baseline {100 * baselines[target]:.1f}")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8, frameon=False, ncol=2)
    simple_axes(axes)
    save(figure, output_dir / filenames[target])


def plot_observation(results: dict, output_dir: Path) -> None:
    figure, axes = plt.subplots(len(READOUTS), 2, figsize=(12, 3.8 * len(READOUTS)), layout="constrained", sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    figure.suptitle("Observation Function")
    for row, readout in enumerate(READOUTS):
        for column, subject in enumerate(SUBJECTS):
            axis = axes[row, column]
            for condition in CONDITIONS:
                result = results.get((readout, subject, condition))
                if result is None:
                    continue
                geometry = make_geometry(**result["config"]["task"])
                maximum = float(geometry.distances.max())
                distances = np.linspace(0, maximum, 301)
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
            if row == 0 and axis.get_legend_handles_labels()[0]:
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


def heatmap_settings(key: str):
    if key == "fixation_confusion":
        return "Fixation Prediction", np.arange(1, 15)
    if key == "stop_confusion":
        return "Stop Prediction", ["Continue", "Stop"]
    return "Choice Prediction", np.arange(1, 9)


def plot_heatmap_grid(results: dict, subject: str, key: str, output: Path) -> None:
    label, tick_labels = heatmap_settings(key)
    conditions = [condition for condition in CONDITIONS
                  if any((readout, subject, condition) in results for readout in READOUTS)]
    figure, axes = plt.subplots(len(READOUTS), len(conditions), figsize=(3.4 * len(conditions), 3.0 * len(READOUTS)),
                                layout="constrained", squeeze=False)
    figure.suptitle(f"{subject} {label} Heatmap")
    last_image = None
    for row, readout in enumerate(READOUTS):
        for column, condition in enumerate(conditions):
            axis = axes[row, column]
            result = results.get((readout, subject, condition))
            if result is None:
                axis.text(.5, .5, "Not fitted", ha="center", va="center", transform=axis.transAxes)
                axis.set_axis_off()
                continue
            matrix = row_normalized(result["test"][key])
            last_image = heatmap(axis, matrix, readout, condition)
            if row == 0:
                axis.set_title(column_title(subject, condition), fontsize=10)
            if column == 0:
                axis.set_ylabel(f"{readout}\nTrue", fontsize=10)
            if row == len(READOUTS) - 1:
                axis.set_xlabel("Predicted", fontsize=10)
    for axis in axes.flat:
        ticks = np.arange(len(tick_labels))
        axis.set_xticks(ticks, tick_labels, fontsize=6)
        axis.set_yticks(ticks, tick_labels, fontsize=6)
        axis.tick_params(length=0)
    figure.colorbar(last_image, ax=axes.ravel().tolist(), shrink=.75, label="Row-normalized probability")
    save(figure, output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR / "readout_comparison")
    parser.add_argument("--local-dir", type=Path, default=RESULT_DIRS["local"])
    parser.add_argument("--linear-dir", type=Path, default=RESULT_DIRS["linear"])
    parser.add_argument("--mlp-dir", type=Path, default=RESULT_DIRS["mlp"])
    args = parser.parse_args(argv)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    global READOUTS
    result_dirs = {"local": args.local_dir, "linear": args.linear_dir, "mlp": args.mlp_dir}
    READOUTS = available_readouts(result_dirs)
    results = load_results(result_dirs)
    output = args.output_dir / "figs"
    plot_event_accuracy(results, output)
    for target in ("fixation_top1", "fixation_top2", "balanced_stop_top1", "choice_top1"):
        plot_overall_accuracy(results, output, target)
    plot_observation(results, output)
    for subject in SUBJECTS:
        if not any(key[1] == subject for key in results):
            continue
        fixation_prefix = {"Xixi": "3.1", "Yaya": "3.2"}[subject]
        stop_prefix = {"Xixi": "4.1", "Yaya": "4.2"}[subject]
        choice_prefix = {"Xixi": "5.1", "Yaya": "5.2"}[subject]
        plot_heatmap_grid(results, subject, "fixation_confusion", output / f"{fixation_prefix}_{subject}_fixation_prediction_heatmaps.png")
        plot_heatmap_grid(results, subject, "stop_confusion", output / f"{stop_prefix}_{subject}_stop_prediction_heatmaps.png")
        plot_heatmap_grid(results, subject, "choice_confusion", output / f"{choice_prefix}_{subject}_path_choice_heatmaps.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
