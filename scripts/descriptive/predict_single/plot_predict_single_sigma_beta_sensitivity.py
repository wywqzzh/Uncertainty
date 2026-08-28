#!/usr/bin/env python
"""Plot Xixi_new sigma-cap and signed-beta sensitivity results."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.predict_single import (  # noqa: E402
    fit_predict_single_fixed_beta_forgetting as fixed,
)
from scripts.descriptive.predict_single import (  # noqa: E402
    fit_predict_single_sigma_beta_sensitivity as fits,
)
from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402


BASELINE_ROOT = fixed.OUTPUT_ROOT / "data"
SIGMA_CAPS = (200.0, 800.0, 1600.0, 3200.0)
MODEL_LABELS = {
    "all5": "All five",
    "no_side": "Without side",
    "no_switch": "Without switch",
    "no_side_switch": "Without side & switch",
}
SIGMA_FIGURE = "sigma_max_cap_sensitivity.png"
SIGNED_FIGURE = "signed_beta_sensitivity.png"
INK = "#263238"
GRID = "#D9DEE2"
BLUE = "#315E7D"
GOLD = "#C58A1A"
RED = "#A35D5D"
GREEN = "#4E8A71"


@dataclass(frozen=True)
class CellSummary:
    selected_count: int
    total_count: int
    best_log_likelihood: float
    accuracy: float
    accuracy_std: float
    sigma_boundary_rate: float
    sigma_max_median: float
    beta_v_median: float
    beta_d_median: float
    beta_v_outer_rate: float
    beta_d_outer_rate: float


def _load_cell(
    result_dir: Path,
    workers: int,
    *,
    allow_catalog: bool,
) -> tuple[list[analysis.FitScore], list[analysis.FitScore]]:
    ranked_by_dataset = (
        analysis.load_catalog_rank_scores(result_dir, (fits.DATASET,))
        if allow_catalog
        else None
    )
    if ranked_by_dataset is None:
        paths = analysis.discover_result_paths(result_dir, (fits.DATASET,), None)
        ranked_by_dataset = analysis.load_all_rank_scores(paths, workers)
    ranked = ranked_by_dataset[fits.DATASET]
    count, _, _, _ = analysis.detect_high_quality_count(ranked)
    selected_paths = [
        score.path for score in analysis.select_top_scores(ranked, count)
    ]
    selected = analysis.load_all_scores(
        {fits.DATASET: selected_paths}, workers
    )[fits.DATASET]
    return ranked, selected


def summarize_cell(
    ranked: list[analysis.FitScore],
    selected: list[analysis.FitScore],
) -> CellSummary:
    if not ranked or not selected:
        raise ValueError("ranked and selected scores must be non-empty.")
    _, _, accuracy, accuracy_std = analysis.prediction_accuracy_mean_std(selected)
    sigma_frac = np.asarray(
        [score.params["sigma_max_frac_obs"] for score in selected],
        dtype=np.float64,
    )
    sigma_max = np.asarray(
        [score.params["sigma_max_obs"] for score in selected],
        dtype=np.float64,
    )
    beta_v = np.asarray(
        [score.params["beta_v"] for score in selected], dtype=np.float64
    )
    beta_d = np.asarray(
        [score.params["beta_d"] for score in selected], dtype=np.float64
    )
    bounds = selected[0].optimizer_bounds or {}
    beta_v_bounds = bounds["beta_v"]
    beta_d_bounds = bounds["beta_d"]
    beta_v_tol = 0.001 * (beta_v_bounds[1] - beta_v_bounds[0])
    beta_d_tol = 0.001 * (beta_d_bounds[1] - beta_d_bounds[0])
    return CellSummary(
        selected_count=len(selected),
        total_count=len(ranked),
        best_log_likelihood=max(score.log_likelihood for score in ranked),
        accuracy=float(accuracy),
        accuracy_std=float(accuracy_std),
        sigma_boundary_rate=float(np.mean(sigma_frac >= 0.999)),
        sigma_max_median=float(np.median(sigma_max)),
        beta_v_median=float(np.median(beta_v)),
        beta_d_median=float(np.median(beta_d)),
        beta_v_outer_rate=float(
            np.mean(
                (beta_v <= beta_v_bounds[0] + beta_v_tol)
                | (beta_v >= beta_v_bounds[1] - beta_v_tol)
            )
        ),
        beta_d_outer_rate=float(
            np.mean(
                (beta_d <= beta_d_bounds[0] + beta_d_tol)
                | (beta_d >= beta_d_bounds[1] - beta_d_tol)
            )
        ),
    )


def load_sigma_summaries(
    variants: tuple[fixed.BiasVariant, ...],
    workers: int,
) -> dict[tuple[str, float], CellSummary]:
    summaries: dict[tuple[str, float], CellSummary] = {}
    for variant in variants:
        for cap in SIGMA_CAPS:
            result_dir = (
                BASELINE_ROOT / variant.model_id
                if cap == 200.0
                else (
                    fits.SIGMA_OUTPUT_ROOT
                    / "data"
                    / f"cap-{cap:g}"
                    / variant.model_id
                )
            )
            ranked, selected = _load_cell(
                result_dir, workers, allow_catalog=True
            )
            summaries[(variant.model_id, cap)] = summarize_cell(ranked, selected)
    return summaries


def plot_sigma_sensitivity(
    summaries: dict[tuple[str, float], CellSummary],
    variants: tuple[fixed.BiasVariant, ...],
    output_path: str | Path,
) -> Path:
    caps = np.asarray(SIGMA_CAPS, dtype=np.float64)
    fig, axes = plt.subplots(
        len(variants),
        4,
        figsize=(18.0, 3.8 * len(variants)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, variant in enumerate(variants):
        values = [summaries[(variant.model_id, cap)] for cap in SIGMA_CAPS]
        baseline = values[0]
        delta_nll = np.asarray(
            [
                1000.0
                * (-value.best_log_likelihood + baseline.best_log_likelihood)
                / 42584.0
                for value in values
            ]
        )
        delta_accuracy = np.asarray(
            [100.0 * (value.accuracy - baseline.accuracy) for value in values]
        )
        boundary = np.asarray(
            [100.0 * value.sigma_boundary_rate for value in values]
        )
        sigma_median = np.asarray([value.sigma_max_median for value in values])
        beta_v = np.asarray([value.beta_v_median for value in values])
        beta_d = np.asarray([value.beta_d_median for value in values])

        axes[row, 0].bar(caps.astype(str), delta_nll, color=RED)
        axes[row, 0].axhline(0.0, color=INK, linewidth=0.8)
        axes[row, 0].set_ylabel(
            f"{MODEL_LABELS[variant.model_id]}\nDelta NLL (millinats/pred)"
        )
        axes[row, 1].bar(caps.astype(str), delta_accuracy, color=BLUE)
        axes[row, 1].axhline(0.0, color=INK, linewidth=0.8)
        axes[row, 1].set_ylabel("Delta accuracy (pp)")
        axes[row, 2].bar(caps.astype(str), boundary, color=GOLD)
        axes[row, 2].set_ylim(0.0, 105.0)
        axes[row, 2].set_ylabel("sigma_max boundary (%)")
        axes[row, 2].plot(
            np.arange(len(caps)),
            100.0 * sigma_median / caps,
            color=INK,
            marker="o",
            linewidth=1.2,
            label="median/cap (%)",
        )
        axes[row, 3].plot(
            caps.astype(str), beta_v, marker="o", color=GREEN, label="beta_v"
        )
        axes[row, 3].plot(
            caps.astype(str), beta_d, marker="s", color=BLUE, label="beta_d"
        )
        axes[row, 3].set_ylabel("Median coefficient")
        for column in range(4):
            axes[row, column].grid(
                axis="y", color=GRID, linewidth=0.6, alpha=0.8
            )
            axes[row, column].spines[["top", "right"]].set_visible(False)
            axes[row, column].set_xlabel("sigma_max cap")
        axes[row, 0].text(
            0.02,
            0.96,
            " | ".join(
                f"{int(cap)}: n={value.selected_count}/{value.total_count}"
                for cap, value in zip(SIGMA_CAPS, values, strict=True)
            ),
            transform=axes[row, 0].transAxes,
            va="top",
            fontsize=7,
        )
    axes[0, 2].legend(frameon=False, fontsize=8)
    axes[0, 3].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Xixi_new observation-noise cap sensitivity with fixed beta_u",
        fontsize=15,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_signed_sensitivity(
    variants: tuple[fixed.BiasVariant, ...],
    workers: int,
    output_path: str | Path,
) -> Path:
    fig, axes = plt.subplots(
        len(variants),
        4,
        figsize=(17.0, 3.9 * len(variants)),
        squeeze=False,
        constrained_layout=True,
    )
    unsigned_root = fits.SIGMA_OUTPUT_ROOT / "data" / "cap-3200"
    signed_root = (
        fits.SIGNED_OUTPUT_ROOT / "data" / "cap-3200" / "bounds-1"
    )
    for row, variant in enumerate(variants):
        unsigned_ranked, unsigned_selected = _load_cell(
            unsigned_root / variant.model_id, workers, allow_catalog=True
        )
        signed_ranked, signed_selected = _load_cell(
            signed_root / variant.model_id, workers, allow_catalog=True
        )
        unsigned = summarize_cell(unsigned_ranked, unsigned_selected)
        signed = summarize_cell(signed_ranked, signed_selected)
        delta_nll = (
            1000.0
            * (-signed.best_log_likelihood + unsigned.best_log_likelihood)
            / 42584.0
        )
        delta_accuracy = 100.0 * (signed.accuracy - unsigned.accuracy)
        signed_beta_v = np.asarray(
            [score.params["beta_v"] for score in signed_selected]
        )
        signed_beta_d = np.asarray(
            [score.params["beta_d"] for score in signed_selected]
        )
        axes[row, 0].bar(("signed - unsigned",), (delta_nll,), color=RED)
        axes[row, 0].axhline(0.0, color=INK, linewidth=0.8)
        axes[row, 0].set_ylabel(
            f"{MODEL_LABELS[variant.model_id]}\nDelta NLL (millinats/pred)"
        )
        axes[row, 1].bar(("signed - unsigned",), (delta_accuracy,), color=BLUE)
        axes[row, 1].axhline(0.0, color=INK, linewidth=0.8)
        axes[row, 1].set_ylabel("Delta accuracy (pp)")
        axes[row, 2].boxplot(
            (signed_beta_v,),
            tick_labels=("beta_v",),
            showfliers=False,
        )
        axes[row, 2].axhline(0.0, color=INK, linewidth=0.8)
        axes[row, 2].set_ylabel("Signed coefficient")
        axes[row, 3].boxplot(
            (signed_beta_d,),
            tick_labels=("beta_d",),
            showfliers=False,
        )
        axes[row, 3].axhline(0.0, color=INK, linewidth=0.8)
        axes[row, 3].set_ylabel("Signed coefficient")
        axes[row, 0].text(
            0.03,
            0.96,
            f"unsigned n={unsigned.selected_count}/{unsigned.total_count}\n"
            f"signed n={signed.selected_count}/{signed.total_count}",
            transform=axes[row, 0].transAxes,
            va="top",
            fontsize=8,
        )
        for column in range(4):
            axes[row, column].grid(
                axis="y", color=GRID, linewidth=0.6, alpha=0.8
            )
            axes[row, column].spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Xixi_new signed beta_v/beta_d sensitivity at sigma_max cap 3200",
        fontsize=15,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, os.cpu_count() or 1)),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    summaries = load_sigma_summaries(fixed.VARIANTS, args.workers)
    sigma_output = plot_sigma_sensitivity(
        summaries,
        fixed.VARIANTS,
        fits.SIGMA_OUTPUT_ROOT / "figs" / SIGMA_FIGURE,
    )
    signed_variants = (
        fixed.VARIANT_BY_ID["no_switch"],
        fixed.VARIANT_BY_ID["no_side_switch"],
    )
    signed_output = plot_signed_sensitivity(
        signed_variants,
        args.workers,
        fits.SIGNED_OUTPUT_ROOT / "figs" / SIGNED_FIGURE,
    )
    print(f"Wrote {sigma_output}", flush=True)
    print(f"Wrote {signed_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
