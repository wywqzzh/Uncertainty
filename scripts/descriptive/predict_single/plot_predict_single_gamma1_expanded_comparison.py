#!/usr/bin/env python
"""Compare free-gamma and gamma=1 expanded predict-single configurations."""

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

from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402


DATASETS = analysis.DEFAULT_DATASETS
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
OLD_COLOR = "#C58A1A"
NEW_COLOR = "#315E7D"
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
    expected_counts: int | dict[str, int],
    workers: int,
) -> dict[str, list[analysis.FitScore]]:
    paths = analysis.discover_result_paths(root, datasets, expected_counts)
    return analysis.load_all_rank_scores(paths, workers)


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


def _validate_configurations(
    old: dict[str, list[analysis.FitScore]],
    new: dict[str, list[analysis.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    for dataset in datasets:
        old_spec = dict(old[dataset][0].model_spec or {})
        new_spec = dict(new[dataset][0].model_spec or {})
        if old_spec.pop("fixed_gamma_obs", None) is not None:
            raise ValueError(f"Old configuration fixes gamma_obs for {dataset}.")
        if new_spec.pop("fixed_gamma_obs", None) != 1.0:
            raise ValueError(f"New configuration must fix gamma_obs=1 for {dataset}.")
        if old_spec.pop("sigma_max_cap", 30.0) != 30.0:
            raise ValueError(f"Old configuration must use sigma_max_cap=30 for {dataset}.")
        if new_spec.pop("sigma_max_cap", 30.0) != 60.0:
            raise ValueError(f"New configuration must use sigma_max_cap=60 for {dataset}.")
        if old_spec != new_spec:
            raise ValueError(
                f"Configurations differ beyond fixed gamma and sigma cap for {dataset}."
            )
        old_keys = tuple(old[dataset][0].optimizer_param_keys or ())
        new_keys = tuple(new[dataset][0].optimizer_param_keys or ())
        if "gamma_obs" not in old_keys or "gamma_obs" in new_keys:
            raise ValueError(f"Unexpected gamma optimizer keys for {dataset}.")
        if tuple(key for key in old_keys if key != "gamma_obs") != new_keys:
            raise ValueError(f"Optimizer keys differ beyond gamma_obs for {dataset}.")


def _best(scores: list[analysis.FitScore]) -> analysis.FitScore:
    return analysis.select_top_scores(scores, 1)[0]


def _accuracy(scores: list[analysis.FitScore]) -> tuple[float, float]:
    values = np.asarray([score.overall_accuracy for score in scores], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Selected scores must contain finite top-1 accuracy.")
    return float(np.mean(values)), float(np.std(values))


def _print_new_parameter_summary(
    selected: dict[str, list[analysis.FitScore]],
    datasets: tuple[str, ...],
) -> None:
    display_keys = (
        "sigma_min_obs",
        "sigma_max_obs",
        "gamma_obs",
        "beta_v",
        "beta_u",
        "beta_d",
        "beta_switch",
        "beta_class1",
        "beta_class2",
        "beta_class3",
        "beta_tree",
    )
    for dataset in datasets:
        scores = selected[dataset]
        keys = tuple(
            key
            for key in display_keys
            if all(score.params is not None and key in score.params for score in scores)
        )
        values = np.asarray(
            [[float(score.params[key]) for key in keys] for score in scores],
            dtype=np.float64,
        )
        boundary_keys, boundary_rates = analysis.parameter_boundary_hit_rates(scores)
        print(f"New selected parameters {dataset} (n={len(scores)}):", flush=True)
        for key, mean, std in zip(
            keys, np.mean(values, axis=0), np.std(values, axis=0), strict=True
        ):
            print(f"  {key}: {mean:.8g} +/- {std:.8g}", flush=True)
        notable = [
            f"{key}={rate:.1%}"
            for key, rate in zip(boundary_keys, boundary_rates, strict=True)
            if rate > 0.0
        ]
        print(
            "  boundary hits within 1%: " + (", ".join(notable) if notable else "none"),
            flush=True,
        )


def plot_overview(
    old_ranked: dict[str, list[analysis.FitScore]],
    new_ranked: dict[str, list[analysis.FitScore]],
    old_selected: dict[str, list[analysis.FitScore]],
    new_selected: dict[str, list[analysis.FitScore]],
    old_counts: dict[str, int],
    new_counts: dict[str, int],
    datasets: tuple[str, ...],
    output: Path,
) -> None:
    x = np.arange(len(datasets), dtype=np.float64)
    width = 0.34
    labels = [DATASET_LABELS.get(dataset, dataset) for dataset in datasets]
    best_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_milli = np.empty(len(datasets), dtype=np.float64)
    paired_delta_std = np.empty(len(datasets), dtype=np.float64)
    delta_bic = np.empty(len(datasets), dtype=np.float64)
    old_accuracy = np.empty(len(datasets), dtype=np.float64)
    new_accuracy = np.empty(len(datasets), dtype=np.float64)
    old_accuracy_std = np.empty(len(datasets), dtype=np.float64)
    new_accuracy_std = np.empty(len(datasets), dtype=np.float64)

    for index, dataset in enumerate(datasets):
        old_best = _best(old_ranked[dataset])
        new_best = _best(new_ranked[dataset])
        n_predictions = int(new_best.n_predictions or 0)
        if n_predictions < 1 or old_best.n_predictions != n_predictions:
            raise ValueError(f"Prediction counts differ for {dataset}.")
        delta_nll = -new_best.log_likelihood + old_best.log_likelihood
        best_delta_milli[index] = delta_nll / n_predictions * 1000.0
        old_by_seed = {score.fit_seed: score for score in old_ranked[dataset]}
        new_by_seed = {score.fit_seed: score for score in new_ranked[dataset]}
        common_seeds = sorted(old_by_seed.keys() & new_by_seed.keys())
        if not common_seeds:
            raise ValueError(f"No common fit seeds for {dataset}.")
        paired = np.asarray(
            [
                -new_by_seed[seed].log_likelihood + old_by_seed[seed].log_likelihood
                for seed in common_seeds
            ],
            dtype=np.float64,
        )
        paired_delta_milli[index] = np.mean(paired) / n_predictions * 1000.0
        paired_delta_std[index] = np.std(paired) / n_predictions * 1000.0
        old_k = len(old_best.optimizer_param_keys or ())
        new_k = len(new_best.optimizer_param_keys or ())
        delta_bic[index] = 2.0 * delta_nll + (new_k - old_k) * np.log(n_predictions)
        old_accuracy[index], old_accuracy_std[index] = _accuracy(old_selected[dataset])
        new_accuracy[index], new_accuracy_std[index] = _accuracy(new_selected[dataset])
        print(
            f"{dataset}: seeds old={len(old_ranked[dataset])} new={len(new_ranked[dataset])} "
            f"common={len(common_seeds)} selected old={old_counts[dataset]} "
            f"new={new_counts[dataset]} best_nll_old={-old_best.log_likelihood:.8f} "
            f"best_nll_new={-new_best.log_likelihood:.8f} delta_bic={delta_bic[index]:.8f} "
            f"paired_delta_milli={paired_delta_milli[index]:.8f}+/-"
            f"{paired_delta_std[index]:.8f} accuracy_old={old_accuracy[index]:.8f}+/-"
            f"{old_accuracy_std[index]:.8f} accuracy_new={new_accuracy[index]:.8f}+/-"
            f"{new_accuracy_std[index]:.8f}",
            flush=True,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    axes[0, 0].bar(x - width / 2, best_delta_milli, width, color=NEW_COLOR, label="Best seed")
    axes[0, 0].bar(
        x + width / 2,
        paired_delta_milli,
        width,
        yerr=paired_delta_std,
        color="#7397B2",
        capsize=3,
        label="Common seeds mean +/- SD",
    )
    axes[0, 0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 0].set_ylabel("New - old NLL (millinats/prediction)")
    axes[0, 0].set_title("A. Predictive loss change")
    axes[0, 0].legend(frameon=False, fontsize=8)

    colors = [NEW_COLOR if value < 0.0 else "#B85C4A" for value in delta_bic]
    axes[0, 1].bar(x, delta_bic, color=colors)
    axes[0, 1].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 1].set_ylabel("Delta BIC (new - old)")
    axes[0, 1].set_title("B. Fit-parsimony tradeoff")

    axes[1, 0].bar(x - width / 2, old_accuracy, width, yerr=old_accuracy_std, color=OLD_COLOR, capsize=3, label="Free gamma, cap 30")
    axes[1, 0].bar(x + width / 2, new_accuracy, width, yerr=new_accuracy_std, color=NEW_COLOR, capsize=3, label="gamma=1, cap 60")
    axes[1, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_title("C. Selected-basin prediction accuracy")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].bar(
        x - width / 2,
        [old_counts[item] / len(old_ranked[item]) for item in datasets],
        width,
        color=OLD_COLOR,
        label="Free gamma, cap 30",
    )
    axes[1, 1].bar(
        x + width / 2,
        [new_counts[item] / len(new_ranked[item]) for item in datasets],
        width,
        color=NEW_COLOR,
        label="gamma=1, cap 60",
    )
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].set_ylabel("Fraction of seeds in leading basin")
    axes[1, 1].set_title("D. Optimization stability")

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Predict-single bias4: final fitting configuration comparison", fontsize=14)
    _save(fig, output)


def plot_trajectories(
    old_selected: dict[str, list[analysis.FitScore]],
    new_selected: dict[str, list[analysis.FitScore]],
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
    for col, dataset in enumerate(datasets):
        for scores, label, color in (
            (old_selected[dataset], "Free gamma, cap 30", OLD_COLOR),
            (new_selected[dataset], "gamma=1, cap 60", NEW_COLOR),
        ):
            accuracy_mean, accuracy_std, overall_mean, overall_std = (
                analysis.prediction_accuracy_mean_std(scores)
            )
            fixation = np.arange(1, len(accuracy_mean) + 1)
            axes[0, col].plot(fixation, accuracy_mean, color=color, label=label)
            axes[0, col].fill_between(
                fixation,
                accuracy_mean - accuracy_std,
                accuracy_mean + accuracy_std,
                color=color,
                alpha=0.16,
            )
            axes[0, col].text(
                0.98,
                0.96 if label.startswith("Free") else 0.84,
                f"{label}: {overall_mean:.3f} +/- {overall_std:.3f}",
                transform=axes[0, col].transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=color,
            )
            uncertainty_mean, uncertainty_std = analysis.uncertainty_mean_std(scores)
            time = np.arange(len(uncertainty_mean))
            axes[1, col].plot(time, uncertainty_mean, color=color, label=label)
            axes[1, col].fill_between(
                time,
                uncertainty_mean - uncertainty_std,
                uncertainty_mean + uncertainty_std,
                color=color,
                alpha=0.16,
            )
        axes[0, col].set_title(DATASET_LABELS.get(dataset, dataset))
        axes[0, col].set_xlabel("Actual fixation number predicted")
        axes[1, col].set_xlabel("Belief state (0 = fixed prior)")
        for row in (0, 1):
            axes[row, col].grid(color=GRID, linewidth=0.6)
            axes[row, col].spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_ylabel("Mean node uncertainty")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Prediction and uncertainty trajectories", fontsize=14)
    _save(fig, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-input-dir",
        type=Path,
        default=PROJECT_ROOT / "exploration/02_predict_single/bias4/data",
    )
    parser.add_argument(
        "--new-input-dir",
        type=Path,
        default=PROJECT_ROOT
        / "exploration/02_predict_single/bias4_gamma1_expanded/data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "exploration/02_predict_single/bias4_gamma1_expanded/figs",
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--old-expected-count", type=int, default=200)
    parser.add_argument(
        "--new-expected-counts",
        default="Yaya_mask=80,eyeMovement_Yaya_20sessions=30,Xixi=400,Xixi_new=500",
    )
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 1))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = analysis.parse_datasets(args.datasets)
    new_expected_counts = analysis.parse_expected_counts(
        args.new_expected_counts, datasets, args.old_expected_count
    )
    old_ranked = _load_ranked(
        args.old_input_dir, datasets, args.old_expected_count, args.workers
    )
    new_ranked = _load_ranked(
        args.new_input_dir, datasets, new_expected_counts, args.workers
    )
    _validate_configurations(old_ranked, new_ranked, datasets)
    old_counts, old_selected = _select(old_ranked, datasets, args.workers)
    new_counts, new_selected = _select(new_ranked, datasets, args.workers)
    _print_new_parameter_summary(new_selected, datasets)
    plot_overview(
        old_ranked,
        new_ranked,
        old_selected,
        new_selected,
        old_counts,
        new_counts,
        datasets,
        args.output_dir / "free_gamma_cap30_vs_gamma1_cap60_overview.png",
    )
    plot_trajectories(
        old_selected,
        new_selected,
        datasets,
        args.output_dir / "free_gamma_cap30_vs_gamma1_cap60_trajectories.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
