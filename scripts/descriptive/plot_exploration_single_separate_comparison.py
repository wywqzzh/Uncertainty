#!/usr/bin/env python
"""Compare high-quality single and separate exploration fits."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

for _thread_env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_env_name, "1")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.plot_exploration_multiseed_analysis import (  # noqa: E402
    DEFAULT_DATASETS,
    FitScore,
    compensation_arrays,
    discover_result_paths,
    load_all_scores,
    log_log_relationship,
    parse_datasets,
    parse_top_counts,
    ranked_log_likelihoods,
    select_top_scores,
    validate_score_update_mode,
)
from uncertainty.paths import exploration_comparison_dir, exploration_data_dir  # noqa: E402


DEFAULT_SINGLE_INPUT_DIR = exploration_data_dir("02_predict_single", "free")
DEFAULT_SEPARATE_INPUT_DIR = exploration_data_dir("01_predict_sep", "free")
DEFAULT_OUTPUT_DIR = exploration_comparison_dir("base")
OUTPUT_FILENAME = "exploration_single_vs_separate_comparison.png"
DEFAULT_SINGLE_TOP_COUNTS = (52, 194, 199)
DEFAULT_SEPARATE_TOP_COUNTS = (195, 187, 98)
CV_FLOOR = 1e-6


def stability_metrics(scores: list[FitScore], count: int) -> tuple[np.ndarray, float, float]:
    selected = select_top_scores(scores, count)
    contrasts, beta_magnitudes, _, effective_scale = compensation_arrays(selected)
    arrays = (beta_magnitudes, contrasts, effective_scale)
    cvs = np.asarray(
        [float(np.std(values) / np.mean(values)) for values in arrays],
        dtype=np.float64,
    )
    rho, slope, _ = log_log_relationship(contrasts, beta_magnitudes)
    return cvs, rho, slope


def plot_comparison(
    single_scores: dict[str, list[FitScore]],
    separate_scores: dict[str, list[FitScore]],
    single_top_counts: dict[str, int],
    separate_top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(single_scores)
    expected = set(datasets)
    if set(separate_scores) != expected:
        raise ValueError("single and separate results must contain the same datasets.")
    if set(single_top_counts) != expected or set(separate_top_counts) != expected:
        raise ValueError("Top-count mappings must contain every dataset exactly once.")

    fig, axes = plt.subplots(2, len(datasets), figsize=(5.8 * len(datasets), 9.0), squeeze=False)
    colors = {"single": "#2F6B9A", "separate": "#B14E3A"}
    cv_labels = ("CV(|beta_u|)", "CV(C_s)", "CV(|beta_u| C_s)")
    positions = np.arange(len(cv_labels), dtype=np.float64)

    for col, dataset in enumerate(datasets):
        single_ranked = ranked_log_likelihoods(single_scores[dataset])
        separate_ranked = ranked_log_likelihoods(separate_scores[dataset])
        ax_rank = axes[0, col]
        for mode, values in (("single", single_ranked), ("separate", separate_ranked)):
            ranks = np.arange(1, values.size + 1, dtype=np.int64)
            ax_rank.plot(ranks, values, color=colors[mode], linewidth=1.4, label=mode)
            ax_rank.scatter(ranks, values, color=colors[mode], s=9, alpha=0.55, linewidths=0.0)
        best_nll_penalty = float(separate_ranked[0] - single_ranked[0])
        ax_rank.text(
            0.04,
            0.05,
            f"Best NLL penalty (single): {best_nll_penalty:,.2f}",
            transform=ax_rank.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax_rank.set_title(dataset, fontsize=11)
        ax_rank.set_xlabel("Fit rank")
        ax_rank.set_ylabel("Exploration log likelihood")
        ax_rank.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax_rank.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax_rank.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_rank.spines["top"].set_visible(False)
        ax_rank.spines["right"].set_visible(False)
        if col == 0:
            ax_rank.legend(frameon=False, fontsize=9, loc="best")

        single_cv, single_rho, single_slope = stability_metrics(
            single_scores[dataset], single_top_counts[dataset]
        )
        separate_cv, separate_rho, separate_slope = stability_metrics(
            separate_scores[dataset], separate_top_counts[dataset]
        )
        ax_cv = axes[1, col]
        width = 0.36
        ax_cv.bar(
            positions - width / 2,
            np.maximum(single_cv, CV_FLOOR),
            width,
            color=colors["single"],
            label=f"single (top {single_top_counts[dataset]})",
        )
        ax_cv.bar(
            positions + width / 2,
            np.maximum(separate_cv, CV_FLOOR),
            width,
            color=colors["separate"],
            label=f"separate (top {separate_top_counts[dataset]})",
        )
        ax_cv.text(
            0.04,
            0.96,
            f"single: r={single_rho:.3f}, slope={single_slope:.2f}\n"
            f"separate: r={separate_rho:.3f}, slope={separate_slope:.2f}",
            transform=ax_cv.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax_cv.set_yscale("log")
        ax_cv.set_xticks(positions)
        ax_cv.set_xticklabels(cv_labels, rotation=25, ha="right", fontsize=8.5)
        ax_cv.set_ylabel("Coefficient of variation")
        ax_cv.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_cv.spines["top"].set_visible(False)
        ax_cv.spines["right"].set_visible(False)
        if col == 0:
            ax_cv.legend(frameon=False, fontsize=8.5, loc="lower left")

        print(
            f"{dataset}: best_nll_penalty_single={best_nll_penalty:.9f} "
            f"single_cv={single_cv.tolist()} separate_cv={separate_cv.tolist()} "
            f"single_rho={single_rho:.6f} single_slope={single_slope:.6f} "
            f"separate_rho={separate_rho:.6f} separate_slope={separate_slope:.6f}",
            flush=True,
        )

    fig.suptitle("Single versus separate observation-noise fits", fontsize=14, y=0.99)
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
    single_paths = discover_result_paths(args.single_input_dir, datasets, args.expected_count)
    separate_paths = discover_result_paths(args.separate_input_dir, datasets, args.expected_count)

    print("Loading single fit diagnostics...", flush=True)
    single_scores = load_all_scores(single_paths, args.workers)
    validate_score_update_mode(single_scores, "single")
    print("Loading separate fit diagnostics...", flush=True)
    separate_scores = load_all_scores(separate_paths, args.workers)
    validate_score_update_mode(separate_scores, "separate")
    output = plot_comparison(
        single_scores,
        separate_scores,
        single_top_counts,
        separate_top_counts,
        args.output_dir / OUTPUT_FILENAME,
    )
    print(f"Wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
