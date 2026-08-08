#!/usr/bin/env python
"""Compare gamma=1 exploration fits with fixed beta_u=70 versus beta_u=1."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import plot_exploration_multiseed_analysis as multiseed  # noqa: E402
from scripts.descriptive import plot_fixed_gamma_analysis as common  # noqa: E402


BETA70_COLOR = "#C58A1A"
BETA1_COLOR = "#315E7D"
INK = "#263238"
GRID = "#D9DEE2"


def _validate_pair(
    beta70: dict[str, list[multiseed.FitScore]],
    beta1: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    for dataset in datasets:
        beta70_by_seed = {score.fit_seed: score for score in beta70[dataset]}
        beta1_by_seed = {score.fit_seed: score for score in beta1[dataset]}
        if beta70_by_seed.keys() != beta1_by_seed.keys():
            raise ValueError(f"Compared fits use different seed sets for {dataset}.")
        spec70 = dict(beta70[dataset][0].model_spec or {})
        spec1 = dict(beta1[dataset][0].model_spec or {})
        value70 = spec70.pop("fixed_beta_u", None)
        value1 = spec1.pop("fixed_beta_u", None)
        if value70 != 70.0 or value1 != 1.0 or spec70 != spec1:
            raise ValueError(f"Model specifications differ beyond fixed beta_u for {dataset}.")
        keys70 = tuple(beta70[dataset][0].optimizer_param_keys or ())
        keys1 = tuple(beta1[dataset][0].optimizer_param_keys or ())
        if keys70 != keys1 or "beta_u" in keys70:
            raise ValueError(f"Optimizer keys are incompatible for {dataset}.")


def _load_selected(
    ranked: dict[str, list[multiseed.FitScore]],
    datasets: tuple[str, ...],
    workers: int,
) -> tuple[dict[str, int], dict[str, list[multiseed.FitScore]]]:
    counts, paths = common._select_paths(ranked, datasets)
    return counts, multiseed.load_all_scores(paths, workers)


def plot_overview(
    beta70_ranked: dict[str, list[multiseed.FitScore]],
    beta1_ranked: dict[str, list[multiseed.FitScore]],
    beta70_selected: dict[str, list[multiseed.FitScore]],
    beta1_selected: dict[str, list[multiseed.FitScore]],
    beta70_counts: dict[str, int],
    beta1_counts: dict[str, int],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    x = np.arange(len(datasets), dtype=np.float64)
    width = 0.34
    labels = [common.DATASET_LABELS.get(dataset, dataset) for dataset in datasets]
    best_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_std = np.empty(len(datasets), dtype=np.float64)
    delta_bic = np.empty(len(datasets), dtype=np.float64)
    accuracy70 = np.empty(len(datasets), dtype=np.float64)
    accuracy1 = np.empty(len(datasets), dtype=np.float64)
    accuracy70_std = np.empty(len(datasets), dtype=np.float64)
    accuracy1_std = np.empty(len(datasets), dtype=np.float64)

    for index, dataset in enumerate(datasets):
        best70 = common._best(beta70_ranked[dataset])
        best1 = common._best(beta1_ranked[dataset])
        n_predictions = int(best70.n_predictions or 0)
        if n_predictions < 1 or best1.n_predictions != n_predictions:
            raise ValueError(f"Prediction counts differ for {dataset}.")
        delta_nll = -best1.log_likelihood + best70.log_likelihood
        best_delta_milli[index] = delta_nll / n_predictions * 1000.0
        by_seed70 = {score.fit_seed: score for score in beta70_ranked[dataset]}
        by_seed1 = {score.fit_seed: score for score in beta1_ranked[dataset]}
        paired = np.asarray(
            [
                -by_seed1[seed].log_likelihood + by_seed70[seed].log_likelihood
                for seed in by_seed70
            ],
            dtype=np.float64,
        )
        paired_delta_milli[index] = np.mean(paired) / n_predictions * 1000.0
        paired_delta_std[index] = np.std(paired) / n_predictions * 1000.0
        k70 = len(best70.optimizer_param_keys or ())
        k1 = len(best1.optimizer_param_keys or ())
        delta_bic[index] = 2.0 * delta_nll + (k1 - k70) * np.log(n_predictions)
        accuracy70[index], accuracy70_std[index] = common._overall_accuracy(
            beta70_selected[dataset]
        )
        accuracy1[index], accuracy1_std[index] = common._overall_accuracy(
            beta1_selected[dataset]
        )
        print(
            f"{dataset}: selected beta70={beta70_counts[dataset]} beta1={beta1_counts[dataset]} "
            f"best_delta_nll={delta_nll:.6f} delta_bic={delta_bic[index]:.6f} "
            f"accuracy_beta70={accuracy70[index]:.6f}+/-{accuracy70_std[index]:.6f} "
            f"accuracy_beta1={accuracy1[index]:.6f}+/-{accuracy1_std[index]:.6f}",
            flush=True,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    axes[0, 0].bar(x - width / 2, best_delta_milli, width, color=BETA1_COLOR, label="Best seed")
    axes[0, 0].bar(
        x + width / 2,
        paired_delta_milli,
        width,
        yerr=paired_delta_std,
        color="#7397B2",
        capsize=3,
        label="Paired seeds mean +/- SD",
    )
    axes[0, 0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 0].set_ylabel("beta_u=1 - beta_u=70 NLL (millinats/prediction)")
    axes[0, 0].set_title("A. Predictive loss cost")
    axes[0, 0].legend(frameon=False, fontsize=8)

    colors = [BETA1_COLOR if value < 0.0 else "#B85C4A" for value in delta_bic]
    axes[0, 1].bar(x, delta_bic, color=colors)
    axes[0, 1].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 1].set_ylabel("Delta BIC (beta_u=1 - beta_u=70)")
    axes[0, 1].set_title("B. Equal-complexity model comparison")

    axes[1, 0].bar(x - width / 2, accuracy70, width, yerr=accuracy70_std, color=BETA70_COLOR, capsize=3, label="beta_u=70")
    axes[1, 0].bar(x + width / 2, accuracy1, width, yerr=accuracy1_std, color=BETA1_COLOR, capsize=3, label="beta_u=1")
    axes[1, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_title("C. Selected-basin prediction accuracy")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].bar(
        x - width / 2,
        [beta70_counts[item] / len(beta70_ranked[item]) for item in datasets],
        width,
        color=BETA70_COLOR,
        label="beta_u=70",
    )
    axes[1, 1].bar(
        x + width / 2,
        [beta1_counts[item] / len(beta1_ranked[item]) for item in datasets],
        width,
        color=BETA1_COLOR,
        label="beta_u=1",
    )
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].set_ylabel("Fraction of seeds in leading basin")
    axes[1, 1].set_title("D. Optimization stability")

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fixed gamma=1 model: beta_u=70 versus beta_u=1", fontsize=14)
    common._save(fig, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--beta70-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main_gamma1/data",
    )
    parser.add_argument(
        "--beta1-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main_gamma1_beta1/data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/01_predict_sep/main_gamma1_beta1/figs",
    )
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument("--expected-count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 1))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = multiseed.parse_datasets(args.datasets)
    beta70_ranked = common._load_ranked(
        args.beta70_input_dir, datasets, args.expected_count, args.workers
    )
    beta1_ranked = common._load_ranked(
        args.beta1_input_dir, datasets, args.expected_count, args.workers
    )
    _validate_pair(beta70_ranked, beta1_ranked, datasets)
    beta70_counts, beta70_selected = _load_selected(beta70_ranked, datasets, args.workers)
    beta1_counts, beta1_selected = _load_selected(beta1_ranked, datasets, args.workers)
    plot_overview(
        beta70_ranked,
        beta1_ranked,
        beta70_selected,
        beta1_selected,
        beta70_counts,
        beta1_counts,
        datasets,
        args.output_dir / "beta70_vs_beta1_overview.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
