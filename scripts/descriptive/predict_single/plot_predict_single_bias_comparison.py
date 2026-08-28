#!/usr/bin/env python
"""Compare predict-single fits using side versus selected bias families."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import fit_exploration_multiseed as multiseed_fit  # noqa: E402
from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402


DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
BASELINE_COLOR = "#C58A1A"
SELECTED_COLOR = "#315E7D"
SELECTED_LIGHT = "#7397B2"
WORSE_COLOR = "#B85C4A"
INK = "#263238"
GRID = "#D9DEE2"


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}", flush=True)


def _load_ranked(
    root: Path,
    datasets: tuple[str, ...],
    expected_count: int,
    workers: int,
) -> dict[str, list[analysis.FitScore]]:
    paths = analysis.discover_result_paths(root, datasets, expected_count)
    return analysis.load_all_rank_scores(paths, workers)


def _restrict_paths(
    paths: dict[str, list[Path]],
    datasets: tuple[str, ...],
    seeds: tuple[int, ...],
) -> dict[str, list[Path]]:
    restricted: dict[str, list[Path]] = {}
    for dataset in datasets:
        by_seed: dict[int, Path] = {}
        for seed in seeds:
            suffix = f"_fit-seed-{seed}.joblib"
            matches = [path for path in paths[dataset] if path.name.endswith(suffix)]
            if len(matches) == 1:
                by_seed[seed] = matches[0]
            elif len(matches) > 1:
                raise ValueError(f"Duplicate fit seed {seed} for {dataset}.")
        missing = set(seeds).difference(by_seed)
        if missing:
            raise ValueError(
                f"Missing {len(missing)} requested fit seeds for {dataset}: "
                f"{sorted(missing)[:5]}"
            )
        restricted[dataset] = [by_seed[seed] for seed in seeds]
    return restricted


def _validate_pair(
    baseline: dict[str, list[analysis.FitScore]],
    selected: dict[str, list[analysis.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    for dataset in datasets:
        baseline_by_seed = {score.fit_seed: score for score in baseline[dataset]}
        selected_by_seed = {score.fit_seed: score for score in selected[dataset]}
        if baseline_by_seed.keys() != selected_by_seed.keys():
            raise ValueError(f"Compared fits do not use paired seeds for {dataset}.")

        baseline_spec = dict(baseline[dataset][0].model_spec or {})
        selected_spec = dict(selected[dataset][0].model_spec or {})
        baseline_biases = tuple(baseline_spec.pop("enabled_biases", ()))
        selected_biases = tuple(selected_spec.pop("enabled_biases", ()))
        if baseline_biases != ("side", "switch", "class"):
            raise ValueError(f"Unexpected baseline biases for {dataset}: {baseline_biases}")
        if selected_biases != ("switch", "class", "tree"):
            raise ValueError(f"Unexpected selected biases for {dataset}: {selected_biases}")
        if baseline_spec != selected_spec:
            raise ValueError(
                f"Compared model specifications differ beyond side/tree for {dataset}."
            )

        baseline_keys = tuple(baseline[dataset][0].optimizer_param_keys or ())
        selected_keys = tuple(selected[dataset][0].optimizer_param_keys or ())
        expected_selected = (set(baseline_keys) - {"beta_side"}) | {"beta_tree"}
        if len(selected_keys) != len(baseline_keys) or set(selected_keys) != expected_selected:
            raise ValueError(f"Optimizer keys differ beyond side/tree for {dataset}.")


def _select(
    ranked: dict[str, list[analysis.FitScore]],
    datasets: tuple[str, ...],
    workers: int,
) -> tuple[dict[str, int], dict[str, list[analysis.FitScore]]]:
    counts = analysis.resolve_top_count_mapping("auto", ranked, datasets)
    paths = {
        dataset: [
            score.path
            for score in analysis.select_top_scores(ranked[dataset], counts[dataset])
        ]
        for dataset in datasets
    }
    return counts, analysis.load_all_scores(paths, workers)


def _best(scores: list[analysis.FitScore]) -> analysis.FitScore:
    return analysis.select_top_scores(scores, 1)[0]


def _overall_accuracy(scores: list[analysis.FitScore]) -> tuple[float, float]:
    values = np.asarray([score.overall_accuracy for score in scores], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Selected scores must contain finite top-1 accuracy.")
    return float(np.mean(values)), float(np.std(values))


def plot_overview(
    baseline_ranked: dict[str, list[analysis.FitScore]],
    selected_ranked: dict[str, list[analysis.FitScore]],
    baseline_selected: dict[str, list[analysis.FitScore]],
    selected_selected: dict[str, list[analysis.FitScore]],
    baseline_counts: dict[str, int],
    selected_counts: dict[str, int],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    x = np.arange(len(datasets), dtype=np.float64)
    width = 0.34
    labels = [DATASET_LABELS.get(dataset, dataset) for dataset in datasets]
    n_paired = len(baseline_ranked[datasets[0]])
    if n_paired < 1 or any(
        len(baseline_ranked[dataset]) != n_paired
        or len(selected_ranked[dataset]) != n_paired
        for dataset in datasets
    ):
        raise ValueError("Compared datasets must contain the same positive seed count.")
    best_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_std = np.empty(len(datasets), dtype=np.float64)
    delta_bic = np.empty(len(datasets), dtype=np.float64)
    baseline_acc = np.empty(len(datasets), dtype=np.float64)
    selected_acc = np.empty(len(datasets), dtype=np.float64)
    baseline_acc_std = np.empty(len(datasets), dtype=np.float64)
    selected_acc_std = np.empty(len(datasets), dtype=np.float64)

    for index, dataset in enumerate(datasets):
        baseline_best = _best(baseline_ranked[dataset])
        selected_best = _best(selected_ranked[dataset])
        n_predictions = int(selected_best.n_predictions or 0)
        baseline_n_predictions = (
            n_predictions
            if baseline_best.n_predictions is None
            else int(baseline_best.n_predictions)
        )
        if n_predictions < 1 or baseline_n_predictions != n_predictions:
            raise ValueError(f"Prediction counts differ for {dataset}.")
        delta_nll = -selected_best.log_likelihood + baseline_best.log_likelihood
        best_delta_milli[index] = delta_nll / n_predictions * 1000.0

        baseline_by_seed = {score.fit_seed: score for score in baseline_ranked[dataset]}
        selected_by_seed = {score.fit_seed: score for score in selected_ranked[dataset]}
        paired = np.asarray(
            [
                -selected_by_seed[seed].log_likelihood
                + baseline_by_seed[seed].log_likelihood
                for seed in baseline_by_seed
            ],
            dtype=np.float64,
        )
        paired_delta_milli[index] = np.mean(paired) / n_predictions * 1000.0
        paired_delta_std[index] = np.std(paired) / n_predictions * 1000.0

        baseline_k = len(baseline_best.optimizer_param_keys or ())
        selected_k = len(selected_best.optimizer_param_keys or ())
        delta_bic[index] = (
            2.0 * delta_nll
            + (selected_k - baseline_k) * np.log(n_predictions)
        )
        baseline_acc[index], baseline_acc_std[index] = _overall_accuracy(
            baseline_selected[dataset]
        )
        selected_acc[index], selected_acc_std[index] = _overall_accuracy(
            selected_selected[dataset]
        )
        print(
            f"{dataset}: n={n_predictions} k={baseline_k} "
            f"selected baseline={baseline_counts[dataset]}/{n_paired} "
            f"bias4={selected_counts[dataset]}/{n_paired} "
            f"best_delta_nll={delta_nll:.8f} "
            f"best_delta_nll_per_prediction={delta_nll / n_predictions:.10f} "
            f"delta_bic={delta_bic[index]:.8f} "
            f"paired_delta_nll_mean={np.mean(paired):.8f} "
            f"paired_delta_nll_std={np.std(paired):.8f} "
            f"accuracy_baseline={baseline_acc[index]:.8f}+/-{baseline_acc_std[index]:.8f} "
            f"accuracy_bias4={selected_acc[index]:.8f}+/-{selected_acc_std[index]:.8f}",
            flush=True,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    axes[0, 0].bar(
        x - width / 2,
        best_delta_milli,
        width,
        color=SELECTED_COLOR,
        label="Best seed",
    )
    axes[0, 0].bar(
        x + width / 2,
        paired_delta_milli,
        width,
        yerr=paired_delta_std,
        color=SELECTED_LIGHT,
        capsize=3,
        label=f"Paired {n_paired} seeds: mean +/- SD",
    )
    axes[0, 0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 0].set_ylabel("Bias4 - baseline NLL (millinats/prediction)")
    axes[0, 0].set_title("A. Predictive loss difference")
    axes[0, 0].legend(frameon=False, fontsize=8)

    colors = [SELECTED_COLOR if value < 0.0 else WORSE_COLOR for value in delta_bic]
    axes[0, 1].bar(x, delta_bic, color=colors)
    axes[0, 1].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 1].set_ylabel("Delta BIC (bias4 - baseline)")
    axes[0, 1].set_title("B. Equal-complexity best-seed BIC")

    axes[1, 0].bar(
        x - width / 2,
        baseline_acc,
        width,
        yerr=baseline_acc_std,
        color=BASELINE_COLOR,
        capsize=3,
        label="side + switch + class + distance",
    )
    axes[1, 0].bar(
        x + width / 2,
        selected_acc,
        width,
        yerr=selected_acc_std,
        color=SELECTED_COLOR,
        capsize=3,
        label="switch + class + tree + distance",
    )
    axes[1, 0].set_ylim(0.0, 1.0)
    axes[1, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_title("C. Leading-basin prediction accuracy")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].bar(
        x - width / 2,
        [baseline_counts[item] / n_paired for item in datasets],
        width,
        color=BASELINE_COLOR,
        label="Baseline",
    )
    axes[1, 1].bar(
        x + width / 2,
        [selected_counts[item] / n_paired for item in datasets],
        width,
        color=SELECTED_COLOR,
        label="Bias4",
    )
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].set_ylabel("Fraction of seeds in leading basin")
    axes[1, 1].set_title("D. Optimization stability")

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Predict-single model: replacing side bias with tree bias (same {n_paired} seeds)",
        fontsize=14,
    )
    _save(fig, output)


def plot_trajectories(
    baseline_selected: dict[str, list[analysis.FitScore]],
    selected_selected: dict[str, list[analysis.FitScore]],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(4.4 * len(datasets), 7.0),
        sharey="row",
        constrained_layout=True,
    )
    for column, dataset in enumerate(datasets):
        for scores, label, color in (
            (baseline_selected[dataset], "Baseline", BASELINE_COLOR),
            (selected_selected[dataset], "Bias4", SELECTED_COLOR),
        ):
            accuracy_mean, accuracy_std, overall_mean, overall_std = (
                analysis.prediction_accuracy_mean_std(scores)
            )
            first = int(scores[0].first_predicted_fixation)
            fixation = np.arange(first, first + len(accuracy_mean))
            axes[0, column].plot(fixation, accuracy_mean, color=color, label=label)
            axes[0, column].fill_between(
                fixation,
                accuracy_mean - accuracy_std,
                accuracy_mean + accuracy_std,
                color=color,
                alpha=0.16,
            )
            axes[0, column].text(
                0.98,
                0.96 if label == "Baseline" else 0.84,
                f"{label}: {overall_mean:.3f} +/- {overall_std:.3f}",
                transform=axes[0, column].transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=color,
            )

            uncertainty_mean, uncertainty_std = analysis.uncertainty_mean_std(scores)
            state = np.arange(len(uncertainty_mean))
            axes[1, column].plot(state, uncertainty_mean, color=color, label=label)
            axes[1, column].fill_between(
                state,
                uncertainty_mean - uncertainty_std,
                uncertainty_mean + uncertainty_std,
                color=color,
                alpha=0.16,
            )

        axes[0, column].set_title(DATASET_LABELS.get(dataset, dataset))
        axes[0, column].set_xlabel("Actual fixation number predicted")
        axes[1, column].set_xlabel("Belief state (0 prior, 1 center, 2 after F1)")
        for row in (0, 1):
            axes[row, column].grid(color=GRID, linewidth=0.6)
            axes[row, column].spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylim(0.0, 1.0)
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_ylabel("Mean node uncertainty")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Leading-basin prediction and uncertainty trajectories", fontsize=14)
    _save(fig, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/02_predict_single/free/data",
    )
    parser.add_argument(
        "--selected-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/02_predict_single/bias4/data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/02_predict_single/bias4/figs",
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--baseline-expected-count", type=int, default=200)
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 1))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = analysis.parse_datasets(args.datasets)
    seeds = multiseed_fit.generate_fit_seeds(args.seed_root, args.n_seeds)

    baseline_paths = analysis.discover_result_paths(
        args.baseline_input_dir,
        datasets,
        args.baseline_expected_count,
    )
    baseline_ranked = analysis.load_all_rank_scores(
        _restrict_paths(baseline_paths, datasets, seeds), args.workers
    )
    selected_ranked = _load_ranked(
        args.selected_input_dir,
        datasets,
        args.n_seeds,
        args.workers,
    )
    _validate_pair(baseline_ranked, selected_ranked, datasets)

    baseline_counts, baseline_selected = _select(
        baseline_ranked, datasets, args.workers
    )
    selected_counts, selected_selected = _select(
        selected_ranked, datasets, args.workers
    )
    plot_overview(
        baseline_ranked,
        selected_ranked,
        baseline_selected,
        selected_selected,
        baseline_counts,
        selected_counts,
        datasets,
        args.output_dir / "side_vs_selected_biases_overview.png",
    )
    plot_trajectories(
        baseline_selected,
        selected_selected,
        datasets,
        args.output_dir / "side_vs_selected_biases_trajectories.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
