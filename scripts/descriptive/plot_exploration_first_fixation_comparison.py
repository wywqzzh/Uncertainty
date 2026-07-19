#!/usr/bin/env python
"""Test whether single-mode fit loss is concentrated at the first fixation."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

for _thread_env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_env_name, "1")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.plot_exploration_multiseed_analysis import (  # noqa: E402
    DEFAULT_DATASETS,
    discover_result_paths,
    load_all_rank_scores,
    parse_datasets,
    parse_top_counts,
    select_top_scores,
    validate_score_update_mode,
)
from uncertainty.outputs import exploration_belief_payload, load_fit_result  # noqa: E402
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402
from uncertainty.plotting.descriptive_summary import compute_stepwise_top1_accuracy  # noqa: E402


DEFAULT_SINGLE_INPUT_DIR = exploration_data_dir("02_predict_single", "free")
DEFAULT_SEPARATE_INPUT_DIR = exploration_data_dir("01_predict_sep", "free")
DEFAULT_OUTPUT_DIR = exploration_comparison_dir("base")
DEFAULT_SINGLE_TOP_COUNTS = (52, 194, 199)
DEFAULT_SEPARATE_TOP_COUNTS = (195, 187, 98)
OUTPUT_FILENAME = "exploration_first_fixation_loss_comparison.png"
_DATAFRAME_CACHE: dict[str, object] = {}


@dataclass(frozen=True)
class StepFitMetrics:
    mode: str
    dataset: str
    fit_seed: int
    log_likelihood: float
    step_nll_sum: np.ndarray
    step_accuracy: np.ndarray
    first_accuracy: float
    later_accuracy: float


def load_step_fit_metrics(item: tuple[str, str, Path]) -> StepFitMetrics:
    mode, dataset, path = item
    result = load_fit_result(path, require_complete=False)
    source_path = str(result["dataset"]["source_path"])
    if source_path not in _DATAFRAME_CACHE:
        _DATAFRAME_CACHE[source_path] = joblib.load(source_path)
    metrics = compute_stepwise_top1_accuracy(
        exploration_belief_payload(result),
        _DATAFRAME_CACHE[source_path],
    )
    log_likelihood = float(result["exploration"]["ll"])
    recomputed_nll = float(metrics["overall_nll"])
    if not np.isclose(recomputed_nll, -log_likelihood, rtol=0.0, atol=1e-6):
        raise ValueError(
            f"Stepwise NLL does not reproduce saved likelihood for {path}: "
            f"{recomputed_nll} vs {-log_likelihood}."
        )
    step_accuracy = np.asarray(metrics["accuracy"], dtype=np.float64)
    return StepFitMetrics(
        mode=mode,
        dataset=dataset,
        fit_seed=int(result["run"]["seed"]),
        log_likelihood=log_likelihood,
        step_nll_sum=np.asarray(metrics["step_nll_sum"], dtype=np.float64),
        step_accuracy=step_accuracy,
        first_accuracy=float(step_accuracy[0]),
        later_accuracy=float(metrics["later_accuracy"]),
    )


def selected_step_metrics(
    single_input_dir: str | Path,
    separate_input_dir: str | Path,
    datasets: tuple[str, ...],
    single_top_counts: dict[str, int],
    separate_top_counts: dict[str, int],
    expected_count: int,
    workers: int,
) -> dict[str, dict[str, list[StepFitMetrics]]]:
    paths_by_mode = {
        "single": discover_result_paths(single_input_dir, datasets, expected_count),
        "separate": discover_result_paths(separate_input_dir, datasets, expected_count),
    }
    counts_by_mode = {"single": single_top_counts, "separate": separate_top_counts}
    tasks: list[tuple[str, str, Path]] = []
    for mode, paths_by_dataset in paths_by_mode.items():
        rank_scores = load_all_rank_scores(paths_by_dataset, workers)
        validate_score_update_mode(rank_scores, mode)
        for dataset in datasets:
            selected = select_top_scores(
                rank_scores[dataset],
                counts_by_mode[mode][dataset],
            )
            tasks.extend((mode, dataset, score.path) for score in selected)

    if int(workers) == 1:
        loaded = [load_step_fit_metrics(item) for item in tasks]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            loaded = list(executor.map(load_step_fit_metrics, tasks, chunksize=1))
    grouped = {
        dataset: {"single": [], "separate": []}
        for dataset in datasets
    }
    for metrics in loaded:
        grouped[metrics.dataset][metrics.mode].append(metrics)
    for mode_metrics in grouped.values():
        for values in mode_metrics.values():
            values.sort(key=lambda item: (-item.log_likelihood, item.fit_seed))
    return grouped


def accuracy_mean_std(
    metrics: list[StepFitMetrics],
    field: str,
) -> tuple[float, float]:
    values = np.asarray([getattr(item, field) for item in metrics], dtype=np.float64)
    return float(np.mean(values)), float(np.std(values, ddof=0))


def plot_first_fixation_comparison(
    metrics_by_dataset: dict[str, dict[str, list[StepFitMetrics]]],
    output_path: str | Path,
) -> Path:
    datasets = tuple(metrics_by_dataset)
    fig, axes = plt.subplots(2, len(datasets), figsize=(5.8 * len(datasets), 8.6), squeeze=False)
    colors = {"single": "#2F6B9A", "separate": "#B14E3A"}

    for col, dataset in enumerate(datasets):
        single_metrics = metrics_by_dataset[dataset]["single"]
        separate_metrics = metrics_by_dataset[dataset]["separate"]
        if not single_metrics or not separate_metrics:
            raise ValueError(f"Both modes require selected metrics for {dataset}.")
        single_best = single_metrics[0]
        separate_best = separate_metrics[0]
        if single_best.step_nll_sum.shape != separate_best.step_nll_sum.shape:
            raise ValueError(f"Stepwise NLL shapes differ for {dataset}.")

        delta_step_nll = single_best.step_nll_sum - separate_best.step_nll_sum
        total_delta = float(np.sum(delta_step_nll))
        first_delta = float(delta_step_nll[0])
        later_delta = float(np.sum(delta_step_nll[1:]))
        first_fraction = first_delta / total_delta if total_delta != 0.0 else np.nan
        steps = np.arange(1, delta_step_nll.size + 1, dtype=np.int64)

        ax_nll = axes[0, col]
        bar_colors = np.where(delta_step_nll >= 0.0, "#B14E3A", "#2F6B9A")
        ax_nll.bar(steps, delta_step_nll, color=bar_colors, width=0.76)
        ax_nll.axhline(0.0, color="#46515C", linewidth=0.8)
        ax_nll.text(
            0.97,
            0.95,
            f"Total penalty: {total_delta:,.1f}\n"
            f"Step 1: {first_delta:,.1f} ({first_fraction:.1%})\n"
            f"Steps 2+: {later_delta:,.1f}",
            transform=ax_nll.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax_nll.set_title(dataset, fontsize=11)
        ax_nll.set_xlabel("Actual fixation number")
        ax_nll.set_ylabel("Best-fit NLL difference\n(single - separate)")
        ax_nll.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        ax_nll.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_nll.spines["top"].set_visible(False)
        ax_nll.spines["right"].set_visible(False)

        ax_accuracy = axes[1, col]
        for mode, best in (("single", single_best), ("separate", separate_best)):
            ax_accuracy.plot(
                steps,
                best.step_accuracy,
                color=colors[mode],
                linewidth=1.8,
                marker="o",
                markersize=3.8,
                label=mode,
            )
        single_first = accuracy_mean_std(single_metrics, "first_accuracy")
        separate_first = accuracy_mean_std(separate_metrics, "first_accuracy")
        single_later = accuracy_mean_std(single_metrics, "later_accuracy")
        separate_later = accuracy_mean_std(separate_metrics, "later_accuracy")
        ax_accuracy.text(
            0.97,
            0.95,
            "Across high-quality fits\n"
            f"Step 1: single {single_first[0]:.1%}, separate {separate_first[0]:.1%}\n"
            f"Steps 2+: single {single_later[0]:.1%}, separate {separate_later[0]:.1%}",
            transform=ax_accuracy.transAxes,
            ha="right",
            va="top",
            fontsize=8.7,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax_accuracy.set_xlabel("Actual fixation number")
        ax_accuracy.set_ylabel("Top-1 accuracy")
        ax_accuracy.set_ylim(0.0, 1.0)
        ax_accuracy.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax_accuracy.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        ax_accuracy.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_accuracy.spines["top"].set_visible(False)
        ax_accuracy.spines["right"].set_visible(False)
        if col == 0:
            ax_accuracy.legend(frameon=False, fontsize=9, loc="lower left")

        print(
            f"{dataset}: total_delta_nll={total_delta:.9f} "
            f"first_delta_nll={first_delta:.9f} first_fraction={first_fraction:.9f} "
            f"later_delta_nll={later_delta:.9f} "
            f"single_first_accuracy_mean_std={single_first} "
            f"separate_first_accuracy_mean_std={separate_first} "
            f"single_later_accuracy_mean_std={single_later} "
            f"separate_later_accuracy_mean_std={separate_later}",
            flush=True,
        )

    fig.suptitle("Where single-mode predictive loss occurs", fontsize=14, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97), h_pad=2.0, w_pad=1.2)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-input-dir", type=Path, default=DEFAULT_SINGLE_INPUT_DIR)
    parser.add_argument("--separate-input-dir", type=Path, default=DEFAULT_SEPARATE_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument(
        "--single-top-counts",
        default=",".join(str(value) for value in DEFAULT_SINGLE_TOP_COUNTS),
    )
    parser.add_argument(
        "--separate-top-counts",
        default=",".join(str(value) for value in DEFAULT_SEPARATE_TOP_COUNTS),
    )
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=min(64, max(1, os.cpu_count() or 1)))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.expected_count < 1 or args.workers < 1:
        raise ValueError("--expected-count and --workers must both be >= 1.")
    datasets = parse_datasets(args.datasets)
    single_counts_tuple = parse_top_counts(args.single_top_counts, len(datasets))
    separate_counts_tuple = parse_top_counts(args.separate_top_counts, len(datasets))
    single_top_counts = dict(zip(datasets, single_counts_tuple, strict=True))
    separate_top_counts = dict(zip(datasets, separate_counts_tuple, strict=True))
    metrics = selected_step_metrics(
        args.single_input_dir,
        args.separate_input_dir,
        datasets,
        single_top_counts,
        separate_top_counts,
        args.expected_count,
        args.workers,
    )
    output = plot_first_fixation_comparison(metrics, args.output_dir / OUTPUT_FILENAME)
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
