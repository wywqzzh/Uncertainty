#!/usr/bin/env python
"""Analyze and plot the 32-model centered-bias structure experiment."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_bias_selection as registry  # noqa: E402
from uncertainty.analysis.bias_selection import (  # noqa: E402
    FEATURE_NAMES,
    bic_from_nll,
    bic_shapley_contributions,
    leading_basin_count,
    likelihood_cpd,
    mean_pairwise_bic_interactions,
)
from uncertainty.data.trials import load_subject_trials  # noqa: E402
from uncertainty.model.descriptive.fitting import (  # noqa: E402
    negll_exploration_batch,
    prepare_exploration_data,
)
from uncertainty.model.descriptive.params import (  # noqa: E402
    EXPLORE_BOUNDS_BASE,
    exploration_param_keys,
)
from uncertainty.outputs import load_fit_result  # noqa: E402
from uncertainty.paths import PROCESSED_DATA_DIR, processed_data_path  # noqa: E402
from uncertainty.task import NODE_COUNT, build_geometry  # noqa: E402


DEFAULT_OUTPUT_DIR = registry.BIAS_SELECTION_DIR / "figs"
DATASET_LABELS = {
    "Yaya_mask": "Yaya mask",
    "eyeMovement_Yaya_20sessions": "Yaya 20 sessions",
    "Xixi": "Xixi",
    "Xixi_new": "Xixi new",
}
BLUE = "#315E7D"
GOLD = "#C58A1A"
PINK = "#B84A62"
INK = "#263238"
GRID = "#D9DEE2"
REFERENCE_BLUE = "#7397B2"


@dataclass(frozen=True)
class FitRecord:
    path: Path
    fit_seed: int
    nll: float
    params: dict[str, float]
    optimizer_param_keys: tuple[str, ...]


@dataclass(frozen=True)
class ModelDatasetMetric:
    model_id: str
    dataset: str
    records: tuple[FitRecord, ...]
    selected_records: tuple[FitRecord, ...]
    parameter_count: int
    n_predictions: int
    n_informative_trials: int
    prediction_bic: float
    trial_bic: float
    basin_gap: float
    basin_threshold: float
    basin_significant: bool


def _model_bits(structure: registry.BiasStructure) -> tuple[bool, ...]:
    return (
        structure.side,
        structure.switch,
        structure.class_bias,
        structure.tree,
        structure.distance,
    )


def _records_from_summaries(
    summaries: list[registry.FitSummary],
    model_id: str,
    dataset: str,
    minimum_seeds: int,
) -> tuple[FitRecord, ...]:
    records = [
            FitRecord(
                path=summary.path,
                fit_seed=summary.fit_seed,
                nll=summary.nll,
                params=summary.params,
                optimizer_param_keys=summary.parameter_keys,
            )
            for summary in summaries
            if summary.model_id == model_id and summary.dataset == dataset
        ]
    records.sort(key=lambda record: (record.nll, record.fit_seed))
    if len(records) < int(minimum_seeds):
        raise ValueError(
            f"{model_id}/{dataset} has {len(records)} results; "
            f"at least {minimum_seeds} are required."
        )
    if len({record.fit_seed for record in records}) != len(records):
        raise ValueError(f"Repeated fit seeds in {model_id}/{dataset}.")
    return tuple(records)


def _dataset_counts(dataset: str) -> tuple[int, int]:
    trials, _ = load_subject_trials(processed_data_path(dataset), "all")
    n_predictions = sum(len(trial["fixation_seq"]) for trial in trials)
    n_informative = sum(bool(trial["fixation_seq"]) for trial in trials)
    return int(n_predictions), int(n_informative)


def collect_metrics(
    structures: tuple[registry.BiasStructure, ...],
    datasets: tuple[str, ...],
    minimum_seeds: int,
    load_workers: int,
) -> dict[tuple[str, str], ModelDatasetMetric]:
    counts = {dataset: _dataset_counts(dataset) for dataset in datasets}
    registered_seeds = registry.multiseed.generate_fit_seeds(20260717, 200)
    tasks = registry.build_tasks(
        structures,
        datasets,
        PROCESSED_DATA_DIR,
        registered_seeds,
    )
    summaries = registry.load_fit_summaries(tasks, load_workers)
    metrics: dict[tuple[str, str], ModelDatasetMetric] = {}
    for structure in structures:
        for dataset in datasets:
            records = _records_from_summaries(
                summaries,
                structure.model_id,
                dataset,
                minimum_seeds,
            )
            key_sets = {record.optimizer_param_keys for record in records}
            if len(key_sets) != 1:
                raise ValueError(f"Inconsistent optimizer keys for {structure.model_id}/{dataset}.")
            parameter_count = len(next(iter(key_sets)))
            expected_parameter_count = (
                7
                + int(structure.distance)
                + int(structure.side)
                + int(structure.switch)
                + 3 * int(structure.class_bias)
                + int(structure.tree)
            )
            if parameter_count != expected_parameter_count:
                raise ValueError(
                    f"Expected k={expected_parameter_count} for {structure.model_id}, "
                    f"found {parameter_count}."
                )
            basin_count, gap, threshold, significant = leading_basin_count(
                [record.nll for record in records]
            )
            selected = records[:basin_count]
            n_predictions, n_informative = counts[dataset]
            best_nll = records[0].nll
            metrics[(structure.model_id, dataset)] = ModelDatasetMetric(
                model_id=structure.model_id,
                dataset=dataset,
                records=records,
                selected_records=selected,
                parameter_count=parameter_count,
                n_predictions=n_predictions,
                n_informative_trials=n_informative,
                prediction_bic=bic_from_nll(best_nll, parameter_count, n_predictions),
                trial_bic=bic_from_nll(best_nll, parameter_count, n_informative),
                basin_gap=gap,
                basin_threshold=threshold,
                basin_significant=significant,
            )
            print(
                f"Loaded {structure.model_id}/{dataset}: seeds={len(records)} "
                f"selected={len(selected)} best_nll={best_nll:.3f}",
                flush=True,
            )
    return metrics


def aggregate_bic(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    field: str,
) -> dict[str, float]:
    return {
        structure.model_id: float(
            sum(getattr(metrics[(structure.model_id, dataset)], field) for dataset in datasets)
        )
        for structure in registry.STRUCTURES
    }


def admissible_model_ids(
    prediction_bic: dict[str, float],
    trial_bic: dict[str, float],
) -> set[str]:
    pred_best = min(prediction_bic.values())
    candidates = {
        model_id
        for model_id, value in prediction_bic.items()
        if value - pred_best <= 10.0
    }
    trial_best = min(trial_bic.values())
    trial_candidates = {
        model_id
        for model_id in candidates
        if trial_bic[model_id] - trial_best <= 10.0
    }
    return trial_candidates or candidates


def choose_final_model(
    prediction_bic: dict[str, float],
    trial_bic: dict[str, float],
    parameter_counts: dict[str, int],
) -> tuple[str, set[str]]:
    candidates = admissible_model_ids(prediction_bic, trial_bic)
    retained = set(candidates)
    for structure in registry.STRUCTURES:
        if not structure.tree or structure.distance:
            continue
        tree_only = structure.model_id
        tree_distance = registry.BiasStructure(
            structure.side,
            structure.switch,
            structure.class_bias,
            True,
            True,
        ).model_id
        if tree_only not in retained or tree_distance not in retained:
            continue
        distance_wins_both = (
            prediction_bic[tree_only] - prediction_bic[tree_distance] > 10.0
            and trial_bic[tree_only] - trial_bic[tree_distance] > 10.0
        )
        if not distance_wins_both:
            retained.remove(tree_distance)
    selected = min(
        retained,
        key=lambda model_id: (
            parameter_counts[model_id],
            trial_bic[model_id],
            prediction_bic[model_id],
            model_id,
        ),
    )
    return selected, retained


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_bic_heatmaps(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    pred_aggregate = aggregate_bic(metrics, datasets, "prediction_bic")
    order = sorted(pred_aggregate, key=pred_aggregate.get)
    columns = tuple(datasets) + ("Aggregate",)
    matrices: list[np.ndarray] = []
    for field in ("prediction_bic", "trial_bic"):
        values = np.array(
            [
                [getattr(metrics[(model_id, dataset)], field) for dataset in datasets]
                + [sum(getattr(metrics[(model_id, dataset)], field) for dataset in datasets)]
                for model_id in order
            ],
            dtype=np.float64,
        )
        matrices.append(values - np.min(values, axis=0, keepdims=True))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 12), constrained_layout=True)
    for axis, matrix, title in zip(
        axes,
        matrices,
        ("Prediction-level BIC difference", "Informative-trial BIC difference"),
        strict=True,
    ):
        image = axis.imshow(np.minimum(matrix, 200.0), cmap="Blues", aspect="auto", vmin=0.0)
        axis.set_title(title)
        axis.set_xticks(range(len(columns)), [DATASET_LABELS.get(x, x) for x in columns], rotation=35, ha="right")
        axis.set_yticks(range(len(order)), order, fontsize=7)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                axis.text(
                    col,
                    row,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if min(value, 200.0) > 105 else INK,
                )
        fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02, label="Delta BIC (color clipped at 200)")
    _save_figure(fig, output_dir / "bias_structure_bic_heatmaps.png")


def plot_optimization_basin_stability(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    aggregate = aggregate_bic(metrics, datasets, "prediction_bic")
    order = sorted(aggregate, key=aggregate.get)
    selected_counts = np.asarray(
        [
            [len(metrics[(model_id, dataset)].selected_records) for dataset in datasets]
            for model_id in order
        ],
        dtype=np.float64,
    )
    selected_fractions = np.asarray(
        [
            [
                len(metrics[(model_id, dataset)].selected_records)
                / len(metrics[(model_id, dataset)].records)
                for dataset in datasets
            ]
            for model_id in order
        ],
        dtype=np.float64,
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 11.5), constrained_layout=True)
    for axis, matrix, title, colorbar_label in (
        (axes[0], selected_counts, "Leading-basin seed count", "Selected seeds"),
        (axes[1], selected_fractions, "Leading-basin seed fraction", "Selected fraction"),
    ):
        image = axis.imshow(matrix, cmap="Blues", aspect="auto", vmin=0.0)
        axis.set_title(title)
        axis.set_xticks(
            range(len(datasets)),
            [DATASET_LABELS.get(dataset, dataset) for dataset in datasets],
            rotation=35,
            ha="right",
        )
        axis.set_yticks(range(len(order)), order, fontsize=7)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                text_value = f"{matrix[row, col]:.0f}" if axis is axes[0] else f"{matrix[row, col]:.2f}"
                axis.text(col, row, text_value, ha="center", va="center", fontsize=6)
        fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02, label=colorbar_label)
    _save_figure(fig, output_dir / "bias_structure_optimization_basin_stability.png")


def _factorial_costs(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    field: str,
    dataset: str | None,
) -> dict[tuple[bool, ...], float]:
    return {
        _model_bits(structure): (
            float(getattr(metrics[(structure.model_id, dataset)], field))
            if dataset is not None
            else float(
                sum(getattr(metrics[(structure.model_id, item)], field) for item in datasets)
            )
        )
        for structure in registry.STRUCTURES
    }


def plot_shapley_and_interactions(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    contexts: tuple[str | None, ...] = tuple(datasets) + (None,)
    context_labels = [DATASET_LABELS.get(item, item) if item is not None else "Aggregate" for item in contexts]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for axis, field, title in zip(
        axes,
        ("prediction_bic", "trial_bic"),
        ("Prediction-BIC Shapley improvement", "Trial-BIC Shapley improvement"),
        strict=True,
    ):
        matrix = np.column_stack(
            [
                bic_shapley_contributions(
                    _factorial_costs(metrics, datasets, field, context)
                )
                for context in contexts
            ]
        )
        limit = max(float(np.max(np.abs(matrix))), 1.0)
        image = axis.imshow(matrix, cmap="PuOr_r", aspect="auto", vmin=-limit, vmax=limit)
        axis.set_title(title)
        axis.set_xticks(range(len(context_labels)), context_labels, rotation=35, ha="right")
        axis.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                axis.text(col, row, f"{matrix[row, col]:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.035, pad=0.02, label="BIC reduction (positive is useful)")
    _save_figure(fig, output_dir / "bias_family_shapley_contributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    for axis, field, title in zip(
        axes,
        ("prediction_bic", "trial_bic"),
        ("Aggregate prediction-BIC interaction", "Aggregate trial-BIC interaction"),
        strict=True,
    ):
        matrix = mean_pairwise_bic_interactions(
            _factorial_costs(metrics, datasets, field, None)
        )
        limit = max(float(np.max(np.abs(matrix))), 1.0)
        image = axis.imshow(matrix, cmap="PuOr_r", vmin=-limit, vmax=limit)
        axis.set_title(title)
        axis.set_xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=35, ha="right")
        axis.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                axis.text(col, row, f"{matrix[row, col]:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.045, pad=0.03, label="Mean BIC synergy")
    _save_figure(fig, output_dir / "bias_family_pairwise_interactions.png")


def _decision_state_counts(dataset: str) -> np.ndarray:
    trials, _ = load_subject_trials(processed_data_path(dataset), "all")
    counts = np.zeros(NODE_COUNT + 1, dtype=np.int64)
    for trial in trials:
        fixations = trial["fixation_seq"]
        for step in range(len(fixations)):
            counts[0 if step == 0 else fixations[step - 1]] += 1
    return counts


def _weighted_feature_cosine(first: np.ndarray, second: np.ndarray, counts: np.ndarray) -> float:
    weights = counts[:, None].astype(np.float64)
    numerator = float(np.sum(weights * first * second))
    denominator = float(
        np.sqrt(np.sum(weights * first * first) * np.sum(weights * second * second))
    )
    return float(numerator / denominator) if denominator > 0.0 else float("nan")


def plot_tree_distance_analysis(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    contexts = [structure for structure in registry.STRUCTURES if not structure.tree and not structure.distance]
    labels = [f"s{int(item.side)}w{int(item.switch)}c{int(item.class_bias)}" for item in contexts]
    pred_values = np.empty((len(contexts), 4), dtype=np.float64)
    trial_values = np.empty_like(pred_values)
    for row, base in enumerate(contexts):
        variants = (
            base,
            registry.BiasStructure(base.side, base.switch, base.class_bias, False, True),
            registry.BiasStructure(base.side, base.switch, base.class_bias, True, False),
            registry.BiasStructure(base.side, base.switch, base.class_bias, True, True),
        )
        for col, variant in enumerate(variants):
            pred_values[row, col] = sum(
                metrics[(variant.model_id, dataset)].prediction_bic for dataset in datasets
            )
            trial_values[row, col] = sum(
                metrics[(variant.model_id, dataset)].trial_bic for dataset in datasets
            )
        pred_values[row] -= np.min(pred_values[row])
        trial_values[row] -= np.min(trial_values[row])

    geom = build_geometry(1.0)
    tree = np.asarray(geom["signed_tree_distance"], dtype=np.float64).copy()
    tree -= np.mean(tree, axis=1, keepdims=True)
    distance = np.asarray(geom["dist_matrix"][:, 1:15], dtype=np.float64).copy()
    distance = -(distance - np.mean(distance, axis=1, keepdims=True))
    cosines = []
    for dataset in datasets:
        counts = _decision_state_counts(dataset)
        cosines.append(
            (
                _weighted_feature_cosine(tree, distance, counts),
                _weighted_feature_cosine(tree[1:], distance[1:], counts[1:]),
            )
        )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    variant_labels = ("neither", "distance", "tree", "tree+distance")
    for axis, matrix, title in zip(
        axes[:2],
        (pred_values, trial_values),
        ("Paired aggregate prediction-BIC", "Paired aggregate trial-BIC"),
        strict=True,
    ):
        image = axis.imshow(np.minimum(matrix, 100.0), cmap="Blues", aspect="auto", vmin=0.0)
        axis.set_title(title)
        axis.set_xticks(range(4), variant_labels, rotation=30, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                axis.text(col, row, f"{matrix[row, col]:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=axis, fraction=0.045, pad=0.03, label="Within-context Delta BIC")
    x = np.arange(len(datasets))
    cosine_array = np.asarray(cosines, dtype=np.float64)
    axes[2].bar(x - 0.18, cosine_array[:, 0], width=0.36, color=BLUE, label="All predictions")
    axes[2].bar(x + 0.18, cosine_array[:, 1], width=0.36, color=GOLD, label="After first fixation")
    axes[2].axhline(0.0, color=INK, linewidth=0.8)
    axes[2].set_ylim(-1.0, 1.0)
    axes[2].set_title("Tree vs -distance feature cosine")
    axes[2].set_xticks(x, [DATASET_LABELS.get(item, item) for item in datasets], rotation=35, ha="right")
    axes[2].set_ylabel("Weighted cosine similarity")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", color=GRID, linewidth=0.6)
    _save_figure(fig, output_dir / "tree_distance_paired_analysis.png")

    tree_distance_structures = [
        structure for structure in registry.STRUCTURES if structure.tree and structure.distance
    ]
    best_tree_distance = min(
        tree_distance_structures,
        key=lambda structure: sum(
            metrics[(structure.model_id, dataset)].prediction_bic for dataset in datasets
        ),
    )
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.0), constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        metric = metrics[(best_tree_distance.model_id, dataset)]
        beta_d = np.asarray([record.params["beta_d"] for record in metric.records])
        beta_tree = np.asarray([record.params["beta_tree"] for record in metric.records])
        delta_nll = np.asarray([record.nll - metric.records[0].nll for record in metric.records])
        scatter = axis.scatter(
            beta_d,
            beta_tree,
            c=np.minimum(delta_nll, 50.0),
            cmap="Blues",
            s=18,
            alpha=0.75,
            edgecolors="none",
        )
        selected_d = np.asarray([record.params["beta_d"] for record in metric.selected_records])
        selected_tree = np.asarray([record.params["beta_tree"] for record in metric.selected_records])
        correlation = (
            float(np.corrcoef(selected_d, selected_tree)[0, 1])
            if selected_d.size > 1 and np.std(selected_d) > 0.0 and np.std(selected_tree) > 0.0
            else float("nan")
        )
        axis.set_title(
            f"{DATASET_LABELS.get(dataset, dataset)}\nr={correlation:.3f}, selected n={len(metric.selected_records)}"
        )
        axis.set_xlabel("beta_d")
        axis.set_ylabel("beta_tree")
        axis.grid(color=GRID, linewidth=0.5)
        fig.colorbar(scatter, ax=axis, fraction=0.045, pad=0.02, label="Delta NLL (clipped at 50)")
    fig.suptitle(
        f"Multiseed objective surface for {best_tree_distance.model_id} (not a profile likelihood)",
        fontsize=12,
    )
    _save_figure(fig, output_dir / "tree_distance_multiseed_nll_surface.png")


def plot_tree_distance_profile_likelihood(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
    grid_size: int,
    maxiter: int,
) -> None:
    """Conditionally re-optimize every other parameter on a beta_d/beta_tree grid."""
    if int(grid_size) < 3:
        raise ValueError("profile grid_size must be >= 3.")
    if int(maxiter) < 1:
        raise ValueError("profile maxiter must be >= 1.")
    candidates = [
        structure for structure in registry.STRUCTURES if structure.tree and structure.distance
    ]
    structure = min(
        candidates,
        key=lambda item: sum(
            metrics[(item.model_id, dataset)].prediction_bic for dataset in datasets
        ),
    )
    beta_d_grid = np.linspace(*EXPLORE_BOUNDS_BASE["beta_d"], int(grid_size))
    beta_tree_grid = np.linspace(*EXPLORE_BOUNDS_BASE["beta_tree"], int(grid_size))
    geom = build_geometry(1.0)
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.3 * len(datasets), 4.0), constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        metric = metrics[(structure.model_id, dataset)]
        best = metric.records[0]
        spec = structure.model_spec()
        keys = tuple(exploration_param_keys(spec))
        fixed_indices = {keys.index("beta_d"), keys.index("beta_tree")}
        free_indices = tuple(index for index in range(len(keys)) if index not in fixed_indices)
        start_full = np.asarray([best.params[key] for key in keys], dtype=np.float64)
        free_start = start_full[list(free_indices)]
        free_bounds = [EXPLORE_BOUNDS_BASE[keys[index]] for index in free_indices]
        trials, _ = load_subject_trials(processed_data_path(dataset), "all")
        prepared = prepare_exploration_data(trials, geom, model_spec=spec, param_keys=list(keys))
        surface = np.empty((len(beta_tree_grid), len(beta_d_grid)), dtype=np.float64)
        for row, beta_tree in enumerate(beta_tree_grid):
            for col, beta_d in enumerate(beta_d_grid):
                def objective(free_values: np.ndarray) -> float:
                    full = start_full.copy()
                    full[list(free_indices)] = free_values
                    full[keys.index("beta_d")] = beta_d
                    full[keys.index("beta_tree")] = beta_tree
                    return negll_exploration_batch(full, prepared, backend="numba", n_jobs=1)

                result = minimize(
                    objective,
                    free_start,
                    method="L-BFGS-B",
                    bounds=free_bounds,
                    options={"maxiter": int(maxiter), "ftol": 1e-9},
                )
                if not np.isfinite(result.fun):
                    raise RuntimeError(
                        f"Profile optimization failed at beta_d={beta_d}, beta_tree={beta_tree}."
                    )
                surface[row, col] = float(result.fun)
                print(
                    f"profile {dataset} {row * len(beta_d_grid) + col + 1}/"
                    f"{len(beta_tree_grid) * len(beta_d_grid)} nll={result.fun:.3f}",
                    flush=True,
                )
        surface -= np.min(surface)
        image = axis.imshow(
            np.minimum(surface, 50.0),
            origin="lower",
            aspect="auto",
            extent=(beta_d_grid[0], beta_d_grid[-1], beta_tree_grid[0], beta_tree_grid[-1]),
            cmap="Blues",
            vmin=0.0,
        )
        axis.scatter(best.params["beta_d"], best.params["beta_tree"], marker="x", s=55, color=PINK, linewidth=1.8)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_xlabel("beta_d fixed in profile")
        axis.set_ylabel("beta_tree fixed in profile")
        fig.colorbar(image, ax=axis, fraction=0.045, pad=0.02, label="Profile Delta NLL (clipped at 50)")
        del prepared, trials
    fig.suptitle(
        f"Tree-distance profile likelihood: {structure.model_id}, {grid_size}x{grid_size}",
        fontsize=12,
    )
    _save_figure(fig, output_dir / "tree_distance_profile_likelihood.png")


def _feature_contribution_rms(
    params: dict[str, float],
    structure: registry.BiasStructure,
    counts: np.ndarray,
    geom: dict,
) -> dict[str, float]:
    total = float(np.sum(counts) * NODE_COUNT)
    side = np.asarray(geom["side_left_mask"], dtype=np.float64) - 0.5
    side_matrix = np.repeat(side[None, :], NODE_COUNT + 1, axis=0)
    switch = np.zeros((NODE_COUNT + 1, NODE_COUNT), dtype=np.float64)
    for current in range(1, NODE_COUNT + 1):
        switch[current] = (
            np.asarray(geom["side_left_mask"]) != geom["side_left_mask"][current - 1]
        ).astype(np.float64) - 0.5
    classes = np.asarray(geom["position_class_index"], dtype=np.int64)
    class_vector = (
        float(params.get("beta_class1", 0.0)) * (classes == 0)
        + float(params.get("beta_class2", 0.0)) * (classes == 1)
        + float(params.get("beta_class3", 0.0)) * (classes == 2)
    ).astype(np.float64)
    class_vector -= np.mean(class_vector)
    class_matrix = np.repeat(class_vector[None, :], NODE_COUNT + 1, axis=0)
    tree = np.asarray(geom["signed_tree_distance"], dtype=np.float64).copy()
    tree -= np.mean(tree, axis=1, keepdims=True)
    distance = np.asarray(geom["dist_matrix"][:, 1:15], dtype=np.float64).copy()
    distance -= np.mean(distance, axis=1, keepdims=True)
    weighted_rms = lambda values: float(
        np.sqrt(np.sum(counts[:, None] * values * values) / total)
    )
    return {
        "side": weighted_rms(float(params.get("beta_side", 0.0)) * side_matrix) if structure.side else 0.0,
        "switch": weighted_rms(float(params.get("beta_switch", 0.0)) * switch) if structure.switch else 0.0,
        "class": weighted_rms(class_matrix) if structure.class_bias else 0.0,
        "tree": weighted_rms(float(params.get("beta_tree", 0.0)) * tree) if structure.tree else 0.0,
        "distance": weighted_rms(-float(params.get("beta_d", 0.0)) * distance) if structure.distance else 0.0,
    }


def plot_final_model_stability(
    final_structure: registry.BiasStructure,
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    geom = build_geometry(1.0)
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        metric = metrics[(final_structure.model_id, dataset)]
        nll = np.asarray([record.nll for record in metric.records], dtype=np.float64)
        axis.plot(np.arange(1, len(nll) + 1), nll - nll[0], color=BLUE, linewidth=1.3)
        axis.axvline(len(metric.selected_records) + 0.5, color=PINK, linestyle="--", linewidth=1.1)
        axis.set_title(
            f"{DATASET_LABELS.get(dataset, dataset)}\nselected {len(metric.selected_records)}/{len(metric.records)}"
        )
        axis.set_xlabel("Fit rank")
        axis.grid(color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_ylabel("NLL minus best NLL")
    _save_figure(fig, output_dir / "final_model_ranked_nll.png")

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 4.4), sharey=True, constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        metric = metrics[(final_structure.model_id, dataset)]
        counts = _decision_state_counts(dataset)
        values = np.asarray(
            [
                [
                    _feature_contribution_rms(record.params, final_structure, counts, geom)[name]
                    for name in FEATURE_NAMES
                ]
                for record in metric.selected_records
            ],
            dtype=np.float64,
        )
        means = np.mean(values, axis=0)
        stds = np.std(values, axis=0)
        x = np.arange(len(FEATURE_NAMES))
        axis.bar(x, means, yerr=stds, color=BLUE, edgecolor=INK, linewidth=0.5, capsize=3)
        axis.set_title(f"{DATASET_LABELS.get(dataset, dataset)}\nselected n={len(metric.selected_records)}")
        axis.set_xticks(x, FEATURE_NAMES, rotation=35, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_ylabel("Centered logit contribution RMS")
    _save_figure(fig, output_dir / "final_model_logit_contribution_stability.png")

    parameter_keys = tuple(
        key
        for key in metrics[(final_structure.model_id, datasets[0])].selected_records[0].optimizer_param_keys
        if key in EXPLORE_BOUNDS_BASE
    )
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.4 * len(datasets), 5.4), sharey=True, constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        records = metrics[(final_structure.model_id, dataset)].selected_records
        normalized = np.asarray(
            [
                [
                    (record.params[key] - EXPLORE_BOUNDS_BASE[key][0])
                    / (EXPLORE_BOUNDS_BASE[key][1] - EXPLORE_BOUNDS_BASE[key][0])
                    for key in parameter_keys
                ]
                for record in records
            ],
            dtype=np.float64,
        )
        means = np.mean(normalized, axis=0)
        stds = np.std(normalized, axis=0)
        y = np.arange(len(parameter_keys))
        axis.errorbar(means, y, xerr=stds, fmt="o", color=BLUE, ecolor=GOLD, capsize=3)
        axis.axvline(0.0, color=PINK, linewidth=0.8, linestyle="--")
        axis.axvline(1.0, color=PINK, linewidth=0.8, linestyle="--")
        axis.set_xlim(-0.08, 1.08)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_xlabel("Bound-normalized mean +/- SD")
        axis.grid(axis="x", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_yticks(np.arange(len(parameter_keys)), parameter_keys, fontsize=8)
    _save_figure(fig, output_dir / "final_model_parameter_stability.png")

    boundary_rates = np.empty((len(parameter_keys), len(datasets)), dtype=np.float64)
    for col, dataset in enumerate(datasets):
        records = metrics[(final_structure.model_id, dataset)].selected_records
        for row, key in enumerate(parameter_keys):
            lower, upper = EXPLORE_BOUNDS_BASE[key]
            tolerance = 0.01 * (upper - lower)
            values = np.asarray([record.params[key] for record in records], dtype=np.float64)
            boundary_rates[row, col] = np.mean(
                (values <= lower + tolerance) | (values >= upper - tolerance)
            )
    fig, axis = plt.subplots(figsize=(7.5, max(4.0, 0.34 * len(parameter_keys))), constrained_layout=True)
    image = axis.imshow(boundary_rates, cmap="Oranges", aspect="auto", vmin=0.0, vmax=1.0)
    axis.set_title(f"Final model parameter boundary hit rates: {final_structure.model_id}")
    axis.set_xticks(
        range(len(datasets)),
        [DATASET_LABELS.get(dataset, dataset) for dataset in datasets],
        rotation=35,
        ha="right",
    )
    axis.set_yticks(range(len(parameter_keys)), parameter_keys, fontsize=8)
    for row in range(boundary_rates.shape[0]):
        for col in range(boundary_rates.shape[1]):
            axis.text(col, row, f"{boundary_rates[row, col]:.0%}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, fraction=0.035, pad=0.03, label="Fraction within 1% of either bound")
    _save_figure(fig, output_dir / "final_model_parameter_boundary_hit_rates.png")

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.5 * len(datasets), 4.5), constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        records = metrics[(final_structure.model_id, dataset)].selected_records
        values = np.asarray(
            [[record.params[key] for key in parameter_keys] for record in records],
            dtype=np.float64,
        )
        if values.shape[0] > 1:
            with np.errstate(invalid="ignore", divide="ignore"):
                correlation = np.corrcoef(values, rowvar=False)
            correlation = np.nan_to_num(correlation, nan=0.0)
        else:
            correlation = np.zeros((len(parameter_keys), len(parameter_keys)), dtype=np.float64)
        image = axis.imshow(correlation, cmap="PuOr_r", vmin=-1.0, vmax=1.0)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_xticks(range(len(parameter_keys)), parameter_keys, rotation=75, ha="right", fontsize=6)
        axis.set_yticks(range(len(parameter_keys)), parameter_keys, fontsize=6)
        fig.colorbar(image, ax=axis, fraction=0.04, pad=0.02, label="Pearson r")
    _save_figure(fig, output_dir / "final_model_parameter_correlations.png")


def _record_diagnostics(
    record: FitRecord,
    trial_by_id: dict[int, dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    result = load_fit_result(record.path, require_complete=False)
    sigma_prior = float(result["run"]["model_spec"]["sigma_prior_value"])
    if not np.isfinite(sigma_prior) or sigma_prior <= 0.0:
        raise ValueError(f"Invalid sigma prior in {record.path}: {sigma_prior}.")
    trajectories = result["exploration"]["belief"]["belief_trajs"]
    correct_sum = np.zeros(1, dtype=np.float64)
    nll_sum = np.zeros(1, dtype=np.float64)
    prediction_count = np.zeros(1, dtype=np.int64)
    sigma_sum = np.zeros(1, dtype=np.float64)
    sigma_count = np.zeros(1, dtype=np.int64)
    for trajectory in trajectories:
        trial = trial_by_id[int(trajectory["trial_id"])]
        probs = trajectory["fix_prob_seq"]
        offset = int(trajectory.get("prediction_state_offset", 0))
        targets = trial["fixation_seq"][offset : offset + len(probs)]
        if len(probs) > correct_sum.size:
            extension = len(probs) - correct_sum.size
            correct_sum = np.pad(correct_sum, (0, extension))
            nll_sum = np.pad(nll_sum, (0, extension))
            prediction_count = np.pad(prediction_count, (0, extension))
        for step, (probability, target) in enumerate(zip(probs, targets, strict=True)):
            correct_sum[step] += float(int(np.argmax(probability)) + 1 == target)
            nll_sum[step] -= float(np.log(max(float(probability[target - 1]), 1e-300)))
            prediction_count[step] += 1
        sigma_traj = np.asarray(trajectory["sigma_traj"], dtype=np.float64)[1:]
        if sigma_traj.shape[0] > sigma_sum.size:
            extension = sigma_traj.shape[0] - sigma_sum.size
            sigma_sum = np.pad(sigma_sum, (0, extension))
            sigma_count = np.pad(sigma_count, (0, extension))
        sigma_sum[: sigma_traj.shape[0]] += np.mean(sigma_traj, axis=1)
        sigma_count[: sigma_traj.shape[0]] += 1
    del result
    valid = prediction_count > 0
    sigma_valid = sigma_count > 0
    mean_uncertainty = np.concatenate(
        ([sigma_prior], sigma_sum[sigma_valid] / sigma_count[sigma_valid])
    )
    return (
        correct_sum[valid] / prediction_count[valid],
        nll_sum[valid] / prediction_count[valid],
        prediction_count[valid].copy(),
        mean_uncertainty,
    )


_DIAGNOSTIC_TRIAL_BY_ID: dict[int, dict] | None = None


def _init_diagnostic_worker(trial_by_id: dict[int, dict]) -> None:
    global _DIAGNOSTIC_TRIAL_BY_ID
    _DIAGNOSTIC_TRIAL_BY_ID = trial_by_id


def _record_diagnostics_worker(
    record: FitRecord,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if _DIAGNOSTIC_TRIAL_BY_ID is None:
        raise RuntimeError("Diagnostic worker was not initialized.")
    return _record_diagnostics(record, _DIAGNOSTIC_TRIAL_BY_ID)


def load_structure_diagnostics(
    structure: registry.BiasStructure,
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    workers: int,
) -> dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    if int(workers) < 1:
        raise ValueError("Diagnostic workers must be >= 1.")
    diagnostics_by_dataset = {}
    for dataset in datasets:
        trials, _ = load_subject_trials(processed_data_path(dataset), "all")
        trial_by_id = {int(trial["trial_id"]): trial for trial in trials}
        records = metrics[(structure.model_id, dataset)].selected_records
        if int(workers) == 1:
            diagnostics = [
                _record_diagnostics(record, trial_by_id)
                for record in records
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=min(int(workers), len(records)),
                initializer=_init_diagnostic_worker,
                initargs=(trial_by_id,),
            ) as executor:
                diagnostics = list(
                    executor.map(_record_diagnostics_worker, records, chunksize=1)
                )
        diagnostics_by_dataset[dataset] = diagnostics
        print(
            f"Loaded trajectory diagnostics for {structure.model_id}/{dataset}: "
            f"selected={len(records)}",
            flush=True,
        )
    return diagnostics_by_dataset


def _core_evidence_structures() -> tuple[registry.BiasStructure, ...]:
    model_ids = {
        "s1-w1-c1-t1-d1",  # full
        "s0-w1-c1-t1-d1",  # no side
        "s1-w0-c1-t1-d1",  # no switch
        "s1-w1-c0-t1-d1",  # no class
        "s1-w1-c1-t0-d1",  # no tree
        "s1-w1-c1-t1-d0",  # no distance
    }
    return tuple(
        structure for structure in registry.STRUCTURES if structure.model_id in model_ids
    )


def plot_core_bias_evidence_summary(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Summarize normalized effect sizes and aggregate BIC support as bars."""
    full_id = "s1-w1-c1-t1-d1"
    reduced_by_feature = {
        "side": "s0-w1-c1-t1-d1",
        "switch": "s1-w0-c1-t1-d1",
        "class": "s1-w1-c0-t1-d1",
        "tree": "s1-w1-c1-t0-d1",
        "distance": "s1-w1-c1-t1-d0",
    }
    features = tuple(reduced_by_feature)
    feature_labels = ("Side", "Switch", "Class", "Tree", "Distance")
    retained_features = {"switch", "class", "tree", "distance"}
    cpd = np.empty((len(features), len(datasets)), dtype=np.float64)
    delta_bic_by_dataset = np.empty((len(features), len(datasets)), dtype=np.float64)
    for row, feature in enumerate(features):
        reduced_id = reduced_by_feature[feature]
        full_losses = np.asarray(
            [metrics[(full_id, dataset)].records[0].nll for dataset in datasets],
            dtype=np.float64,
        )
        reduced_losses = np.asarray(
            [metrics[(reduced_id, dataset)].records[0].nll for dataset in datasets],
            dtype=np.float64,
        )
        for col in range(len(datasets)):
            cpd[row, col] = likelihood_cpd(full_losses[col], reduced_losses[col])
            dataset = datasets[col]
            delta_bic_by_dataset[row, col] = (
                metrics[(reduced_id, dataset)].prediction_bic
                - metrics[(full_id, dataset)].prediction_bic
            )

    cpd_percent = 100.0 * cpd
    primary_datasets = ("Yaya_mask", "Xixi_new")
    missing = [dataset for dataset in primary_datasets if dataset not in datasets]
    if missing:
        raise ValueError(f"Core evidence figure is missing primary datasets: {missing}.")
    primary_indices = tuple(datasets.index(dataset) for dataset in primary_datasets)
    all_indices = tuple(range(len(datasets)))
    all_delta_bic = np.sum(delta_bic_by_dataset, axis=1)
    primary_delta_bic = np.sum(delta_bic_by_dataset[:, primary_indices], axis=1)
    if np.any(all_delta_bic <= 0.0) or np.any(primary_delta_bic <= 0.0):
        raise ValueError("Log-scale Delta BIC bars require positive aggregate values.")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), constrained_layout=True)
    x = np.arange(len(features), dtype=np.float64)
    dataset_colors = {
        "Yaya_mask": BLUE,
        "eyeMovement_Yaya_20sessions": GOLD,
        "Xixi": PINK,
        "Xixi_new": "#56876D",
    }
    retained_colors = [
        BLUE if feature in retained_features else "#B8C1C7"
        for feature in features
    ]

    def style_feature_ticks(axis: plt.Axes) -> None:
        axis.set_xticks(x, feature_labels)
        for tick, feature in zip(axis.get_xticklabels(), features, strict=True):
            if feature in retained_features:
                tick.set_color(BLUE)
                tick.set_fontweight("bold")

    def draw_cpd_bars(axis: plt.Axes, indices: tuple[int, ...], title: str) -> None:
        mean_cpd = np.mean(cpd_percent[:, indices], axis=1)
        width = min(0.20, 0.78 / (len(indices) + 1))
        offsets = width * (np.arange(len(indices) + 1) - len(indices) / 2.0)
        for offset_index, dataset_index in enumerate(indices):
            dataset = datasets[dataset_index]
            axis.bar(
                x + offsets[offset_index],
                cpd_percent[:, dataset_index],
                width=width,
                color=dataset_colors[dataset],
                edgecolor="white",
                linewidth=0.4,
                label=DATASET_LABELS.get(dataset, dataset),
            )
        mean_bars = axis.bar(
            x + offsets[-1],
            mean_cpd,
            width=width,
            color=INK,
            edgecolor="white",
            linewidth=0.4,
            label="Equal-weight mean",
        )
        for bar, value in zip(mean_bars, mean_cpd, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.45,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )
        style_feature_ticks(axis)
        axis.set_ylim(0.0, float(np.max(cpd_percent)) * 1.16)
        axis.set_ylabel("Likelihood CPD (%)")
        axis.set_title(title)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")

    bic_min = min(float(np.min(all_delta_bic)), float(np.min(primary_delta_bic))) / 1.8
    bic_max = max(float(np.max(all_delta_bic)), float(np.max(primary_delta_bic))) * 1.45

    def draw_bic_bars(axis: plt.Axes, values: np.ndarray, title: str) -> None:
        bars = axis.bar(
            x,
            values,
            width=0.62,
            color=retained_colors,
            edgecolor=INK,
            linewidth=0.6,
        )
        axis.set_yscale("log")
        axis.set_ylim(bic_min, bic_max)
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value * 1.10,
                f"{value:,.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color=INK,
            )
        style_feature_ticks(axis)
        axis.set_ylabel("Aggregate prediction-level Delta BIC (log scale)")
        axis.set_title(title)
        axis.grid(axis="y", color=GRID, linewidth=0.6, which="both")

    draw_cpd_bars(axes[0, 0], all_indices, "A. CPD: all four datasets")
    draw_bic_bars(axes[0, 1], all_delta_bic, "B. Delta BIC: all four datasets")
    draw_cpd_bars(axes[1, 0], primary_indices, "C. CPD: Yaya mask + Xixi new")
    draw_bic_bars(
        axes[1, 1],
        primary_delta_bic,
        "D. Delta BIC: Yaya mask + Xixi new",
    )

    fig.suptitle(
        "Bias-family evidence: all datasets versus primary datasets",
        fontsize=14,
    )
    _save_figure(fig, output_dir / "bias_core_selection_evidence.png")


def plot_final_model_diagnostics(
    final_structure: registry.BiasStructure,
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
    diagnostics_by_dataset: dict[
        str,
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ] | None = None,
) -> None:
    fig, axes = plt.subplots(
        3,
        len(datasets),
        figsize=(4.2 * len(datasets), 9.6),
        sharey="row",
        constrained_layout=True,
    )
    if diagnostics_by_dataset is None:
        diagnostics_by_dataset = load_structure_diagnostics(
            final_structure,
            metrics,
            datasets,
            workers=1,
        )
    for col, dataset in enumerate(datasets):
        records = metrics[(final_structure.model_id, dataset)].selected_records
        diagnostics = diagnostics_by_dataset[dataset]
        if len(diagnostics) != len(records):
            raise ValueError(
                f"Expected {len(records)} diagnostics for "
                f"{final_structure.model_id}/{dataset}, got {len(diagnostics)}."
            )
        accuracies = [item[0] for item in diagnostics]
        nll_per_step = [item[1] for item in diagnostics]
        prediction_counts = [item[2] for item in diagnostics]
        uncertainty = [item[3] for item in diagnostics]
        max_accuracy_length = max(len(curve) for curve in accuracies)
        accuracy_matrix = np.full((len(accuracies), max_accuracy_length), np.nan, dtype=np.float64)
        for row, curve in enumerate(accuracies):
            accuracy_matrix[row, : len(curve)] = curve
        accuracy_mean = np.nanmean(accuracy_matrix, axis=0)
        accuracy_std = np.nanstd(accuracy_matrix, axis=0)
        fixation_number = np.arange(1, max_accuracy_length + 1)
        axes[0, col].plot(fixation_number, accuracy_mean, color=BLUE, linewidth=1.8)
        axes[0, col].fill_between(
            fixation_number,
            accuracy_mean - accuracy_std,
            accuracy_mean + accuracy_std,
            color=BLUE,
            alpha=0.18,
        )
        overall_accuracy = np.asarray(
            [
                float(np.sum(curve * counts) / np.sum(counts))
                for curve, counts in zip(accuracies, prediction_counts, strict=True)
            ],
            dtype=np.float64,
        )
        axes[0, col].axhline(np.mean(overall_accuracy), color=GOLD, linewidth=1.2, linestyle="--")
        axes[0, col].text(
            0.98,
            0.96,
            f"overall={np.mean(overall_accuracy):.3f} +/- {np.std(overall_accuracy):.3f}",
            transform=axes[0, col].transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=INK,
        )
        axes[0, col].set_ylim(0.0, max(0.3, float(np.nanmax(accuracy_mean + accuracy_std) + 0.03)))
        axes[0, col].set_xlabel("Actual fixation number predicted")
        axes[0, col].set_title(f"{DATASET_LABELS.get(dataset, dataset)}\nselected n={len(records)}")
        axes[0, col].grid(axis="y", color=GRID, linewidth=0.6)
        max_length = max(len(curve) for curve in uncertainty)
        matrix = np.full((len(uncertainty), max_length), np.nan, dtype=np.float64)
        for row, curve in enumerate(uncertainty):
            matrix[row, : len(curve)] = curve
        mean_curve = np.nanmean(matrix, axis=0)
        std_curve = np.nanstd(matrix, axis=0)
        x = np.arange(max_length)
        axes[1, col].plot(x, mean_curve, color=BLUE, linewidth=1.8)
        axes[1, col].fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=BLUE, alpha=0.18)
        axes[1, col].set_xlabel("Completed fixation updates (0 = fixed prior)")
        axes[1, col].grid(color=GRID, linewidth=0.6)
        if max_length > 1:
            axes[2, col].plot(x[1:], mean_curve[1:], color=BLUE, linewidth=1.8)
            axes[2, col].fill_between(
                x[1:],
                mean_curve[1:] - std_curve[1:],
                mean_curve[1:] + std_curve[1:],
                color=BLUE,
                alpha=0.18,
            )
        axes[2, col].set_xlabel("Completed fixation updates (post-update zoom)")
        axes[2, col].grid(color=GRID, linewidth=0.6)
        first_nll = np.asarray([curve[0] for curve in nll_per_step], dtype=np.float64)
        later_nll = np.asarray(
            [
                float(np.sum(curve[1:] * counts[1:]) / np.sum(counts[1:]))
                if len(curve) > 1
                else np.nan
                for curve, counts in zip(nll_per_step, prediction_counts, strict=True)
            ],
            dtype=np.float64,
        )
        print(
            f"{dataset} final={final_structure.model_id}: "
            f"first-fixation mean NLL/pred={np.mean(first_nll):.5f}, "
            f"later mean NLL/pred={np.nanmean(later_nll):.5f}",
            flush=True,
        )
    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Mean node uncertainty")
    axes[2, 0].set_ylabel("Mean node uncertainty")
    _save_figure(fig, output_dir / "final_model_diagnostics.png")

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.1 * len(datasets), 3.8), sharey=True, constrained_layout=True)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        diagnostics = diagnostics_by_dataset[dataset]
        nll_curves = [item[1] for item in diagnostics]
        counts = [item[2] for item in diagnostics]
        first = np.asarray([curve[0] for curve in nll_curves])
        later = np.asarray(
            [
                np.sum(curve[1:] * count[1:]) / np.sum(count[1:])
                for curve, count in zip(nll_curves, counts, strict=True)
            ]
        )
        means = [np.mean(first), np.mean(later)]
        stds = [np.std(first), np.std(later)]
        axis.bar([0, 1], means, yerr=stds, color=[GOLD, BLUE], edgecolor=INK, linewidth=0.5, capsize=3)
        axis.set_xticks([0, 1], ["First fixation", "After first"])
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.grid(axis="y", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_ylabel("Mean NLL per prediction")
    _save_figure(fig, output_dir / "final_model_first_vs_later_nll.png")


def _stack_diagnostic_curves(
    diagnostics: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    item_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    curves = [np.asarray(item[item_index], dtype=np.float64) for item in diagnostics]
    max_length = max(len(curve) for curve in curves)
    matrix = np.full((len(curves), max_length), np.nan, dtype=np.float64)
    for row, curve in enumerate(curves):
        matrix[row, : len(curve)] = curve
    return np.nanmean(matrix, axis=0), np.nanstd(matrix, axis=0)


def _overall_diagnostic_accuracies(
    diagnostics: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    return np.asarray(
        [
            float(np.sum(item[0] * item[2]) / np.sum(item[2]))
            for item in diagnostics
        ],
        dtype=np.float64,
    )


def _shared_seed_best_records(
    candidate: ModelDatasetMetric,
    reference: ModelDatasetMetric,
) -> tuple[FitRecord, FitRecord, int]:
    candidate_by_seed = {record.fit_seed: record for record in candidate.records}
    reference_by_seed = {record.fit_seed: record for record in reference.records}
    shared_seeds = set(candidate_by_seed).intersection(reference_by_seed)
    if not shared_seeds:
        raise ValueError(
            f"No shared fit seeds for {candidate.model_id} and {reference.model_id}."
        )
    candidate_best = min(
        (candidate_by_seed[seed] for seed in shared_seeds),
        key=lambda record: (record.nll, record.fit_seed),
    )
    reference_best = min(
        (reference_by_seed[seed] for seed in shared_seeds),
        key=lambda record: (record.nll, record.fit_seed),
    )
    return candidate_best, reference_best, len(shared_seeds)


def plot_model_comparison_summary(
    candidate: registry.BiasStructure,
    reference: registry.BiasStructure,
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    diagnostics: dict[
        str,
        dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    ],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    available_delta_nll = np.empty(len(datasets), dtype=np.float64)
    shared_delta_nll = np.empty(len(datasets), dtype=np.float64)
    available_delta_bic = np.empty(len(datasets), dtype=np.float64)
    shared_delta_bic = np.empty(len(datasets), dtype=np.float64)
    cpd_percent = np.empty(len(datasets), dtype=np.float64)
    shared_counts = np.empty(len(datasets), dtype=np.int64)
    candidate_accuracy = np.empty(len(datasets), dtype=np.float64)
    reference_accuracy = np.empty(len(datasets), dtype=np.float64)
    candidate_accuracy_std = np.empty(len(datasets), dtype=np.float64)
    reference_accuracy_std = np.empty(len(datasets), dtype=np.float64)
    candidate_basin_fraction = np.empty(len(datasets), dtype=np.float64)
    reference_basin_fraction = np.empty(len(datasets), dtype=np.float64)

    for index, dataset in enumerate(datasets):
        candidate_metric = metrics[(candidate.model_id, dataset)]
        reference_metric = metrics[(reference.model_id, dataset)]
        candidate_best = candidate_metric.records[0]
        reference_best = reference_metric.records[0]
        shared_candidate, shared_reference, shared_count = _shared_seed_best_records(
            candidate_metric,
            reference_metric,
        )
        n_predictions = candidate_metric.n_predictions
        if n_predictions != reference_metric.n_predictions:
            raise ValueError("Compared models must predict the same observations.")
        available_delta_nll[index] = candidate_best.nll - reference_best.nll
        shared_delta_nll[index] = shared_candidate.nll - shared_reference.nll
        available_delta_bic[index] = (
            candidate_metric.prediction_bic - reference_metric.prediction_bic
        )
        shared_delta_bic[index] = bic_from_nll(
            shared_candidate.nll,
            candidate_metric.parameter_count,
            n_predictions,
        ) - bic_from_nll(
            shared_reference.nll,
            reference_metric.parameter_count,
            n_predictions,
        )
        cpd_percent[index] = 100.0 * likelihood_cpd(
            reference_best.nll,
            candidate_best.nll,
        )
        shared_counts[index] = shared_count
        candidate_values = _overall_diagnostic_accuracies(
            diagnostics[candidate.model_id][dataset]
        )
        reference_values = _overall_diagnostic_accuracies(
            diagnostics[reference.model_id][dataset]
        )
        candidate_accuracy[index] = np.mean(candidate_values)
        reference_accuracy[index] = np.mean(reference_values)
        candidate_accuracy_std[index] = np.std(candidate_values)
        reference_accuracy_std[index] = np.std(reference_values)
        candidate_basin_fraction[index] = (
            len(candidate_metric.selected_records) / len(candidate_metric.records)
        )
        reference_basin_fraction[index] = (
            len(reference_metric.selected_records) / len(reference_metric.records)
        )

    labels = [DATASET_LABELS.get(dataset, dataset) for dataset in datasets]
    x = np.arange(len(datasets), dtype=np.float64)
    width = 0.34
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)

    available_millinat = 1000.0 * available_delta_nll / np.asarray(
        [metrics[(candidate.model_id, dataset)].n_predictions for dataset in datasets],
        dtype=np.float64,
    )
    shared_millinat = 1000.0 * shared_delta_nll / np.asarray(
        [metrics[(candidate.model_id, dataset)].n_predictions for dataset in datasets],
        dtype=np.float64,
    )
    axes[0, 0].bar(
        x - width / 2,
        available_millinat,
        width,
        color=BLUE,
        label="All available seeds",
    )
    axes[0, 0].bar(
        x + width / 2,
        shared_millinat,
        width,
        color=REFERENCE_BLUE,
        label="Shared seed set",
    )
    annotation_scale = max(float(np.max(available_millinat)), 1.0)
    for position, value, cpd in zip(
        x,
        available_millinat,
        cpd_percent,
        strict=True,
    ):
        axes[0, 0].text(
            position,
            max(value, shared_millinat[int(position)]) + 0.025 * annotation_scale,
            f"CPD={cpd:.3f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[0, 0].set_ylim(
        min(0.0, float(np.min(shared_millinat)) * 1.2),
        max(float(np.max(available_millinat)), float(np.max(shared_millinat))) * 1.22,
    )
    axes[0, 0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0, 0].set_ylabel("Candidate - full NLL per prediction (millinats)")
    axes[0, 0].set_title(
        f"A. Predictive loss difference (shared n={int(np.min(shared_counts))} seeds)"
    )
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].bar(
        x - width / 2,
        available_delta_bic,
        width,
        color=BLUE,
        label="All available seeds",
    )
    axes[0, 1].bar(
        x + width / 2,
        shared_delta_bic,
        width,
        color=REFERENCE_BLUE,
        label="Shared seed set",
    )
    axes[0, 1].axhline(0.0, color=INK, linewidth=0.8)
    bic_scale = max(float(np.max(np.abs(available_delta_bic))), 1.0)
    for position, value in zip(x, available_delta_bic, strict=True):
        axes[0, 1].text(
            position - width / 2,
            value + np.sign(value or 1.0) * 0.015 * bic_scale,
            f"{value:,.1f}",
            ha="center",
            va="bottom" if value >= 0.0 else "top",
            fontsize=8,
        )
    axes[0, 1].set_ylabel("Candidate - full prediction BIC")
    axes[0, 1].set_title("B. Complexity-adjusted fit")
    axes[0, 1].legend(frameon=False, fontsize=8)

    axes[1, 0].bar(
        x - width / 2,
        candidate_accuracy,
        width,
        yerr=candidate_accuracy_std,
        color=BLUE,
        capsize=3,
        label="No-side candidate",
    )
    axes[1, 0].bar(
        x + width / 2,
        reference_accuracy,
        width,
        yerr=reference_accuracy_std,
        color=GOLD,
        capsize=3,
        label="Full model",
    )
    axes[1, 0].set_ylim(0.0, 1.0)
    axes[1, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_title("C. Selected-basin prediction accuracy")
    axes[1, 0].legend(frameon=False, fontsize=8)

    axes[1, 1].bar(
        x - width / 2,
        candidate_basin_fraction,
        width,
        color=BLUE,
        label="No-side candidate",
    )
    axes[1, 1].bar(
        x + width / 2,
        reference_basin_fraction,
        width,
        color=GOLD,
        label="Full model",
    )
    axes[1, 1].set_ylim(0.0, 1.0)
    axes[1, 1].set_ylabel("Selected leading-basin fraction")
    axes[1, 1].set_title("D. Optimization stability")
    axes[1, 1].legend(frameon=False, fontsize=8)

    for axis in axes.ravel():
        axis.set_xticks(x, labels, rotation=25, ha="right")
        axis.grid(axis="y", color=GRID, linewidth=0.6)
    fig.suptitle(
        f"No-side candidate versus full model\n{candidate.model_id} vs {reference.model_id}",
        fontsize=14,
    )
    _save_figure(fig, output_dir / "model_comparison_summary.png")

    for index, dataset in enumerate(datasets):
        print(
            f"COMPARE {dataset}: available_delta_nll={available_delta_nll[index]:.6f} "
            f"shared_delta_nll={shared_delta_nll[index]:.6f} "
            f"delta_bic={available_delta_bic[index]:.6f} "
            f"cpd={cpd_percent[index]:.6f}% "
            f"accuracy_candidate={candidate_accuracy[index]:.6f} "
            f"accuracy_full={reference_accuracy[index]:.6f}",
            flush=True,
        )


def plot_model_comparison_trajectories(
    candidate: registry.BiasStructure,
    reference: registry.BiasStructure,
    diagnostics: dict[
        str,
        dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    ],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(
        3,
        len(datasets),
        figsize=(4.4 * len(datasets), 9.6),
        sharey="row",
        constrained_layout=True,
    )
    styles = (
        (candidate.model_id, "No-side candidate", BLUE),
        (reference.model_id, "Full model", GOLD),
    )
    for col, dataset in enumerate(datasets):
        for model_id, label, color in styles:
            model_diagnostics = diagnostics[model_id][dataset]
            accuracy_mean, accuracy_std = _stack_diagnostic_curves(
                model_diagnostics,
                0,
            )
            fixation = np.arange(1, len(accuracy_mean) + 1)
            axes[0, col].plot(fixation, accuracy_mean, color=color, linewidth=1.8, label=label)
            axes[0, col].fill_between(
                fixation,
                np.clip(accuracy_mean - accuracy_std, 0.0, 1.0),
                np.clip(accuracy_mean + accuracy_std, 0.0, 1.0),
                color=color,
                alpha=0.14,
            )
            uncertainty_mean, uncertainty_std = _stack_diagnostic_curves(
                model_diagnostics,
                3,
            )
            time = np.arange(len(uncertainty_mean))
            axes[1, col].plot(time, uncertainty_mean, color=color, linewidth=1.8, label=label)
            axes[1, col].fill_between(
                time,
                uncertainty_mean - uncertainty_std,
                uncertainty_mean + uncertainty_std,
                color=color,
                alpha=0.14,
            )
            if len(uncertainty_mean) > 1:
                axes[2, col].plot(
                    time[1:],
                    uncertainty_mean[1:],
                    color=color,
                    linewidth=1.8,
                    label=label,
                )
                axes[2, col].fill_between(
                    time[1:],
                    uncertainty_mean[1:] - uncertainty_std[1:],
                    uncertainty_mean[1:] + uncertainty_std[1:],
                    color=color,
                    alpha=0.14,
                )
        axes[0, col].set_title(DATASET_LABELS.get(dataset, dataset))
        axes[0, col].set_xlabel("Actual fixation number predicted")
        axes[0, col].set_ylim(0.0, 1.0)
        axes[1, col].set_xlabel("Completed fixation updates (0 = fixed prior)")
        axes[2, col].set_xlabel("Completed fixation updates (post-update zoom)")
        for row in range(3):
            axes[row, col].grid(color=GRID, linewidth=0.6)
    axes[0, 0].set_ylabel("Top-1 accuracy")
    axes[1, 0].set_ylabel("Mean node uncertainty")
    axes[2, 0].set_ylabel("Mean node uncertainty")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("No-side candidate and full-model trajectories", fontsize=14)
    _save_figure(fig, output_dir / "model_comparison_trajectories.png")


def plot_model_common_parameter_stability(
    candidate: registry.BiasStructure,
    reference: registry.BiasStructure,
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    candidate_keys = metrics[
        (candidate.model_id, datasets[0])
    ].selected_records[0].optimizer_param_keys
    reference_keys = set(
        metrics[(reference.model_id, datasets[0])].selected_records[0].optimizer_param_keys
    )
    common_keys = tuple(
        key for key in candidate_keys if key in reference_keys and key in EXPLORE_BOUNDS_BASE
    )
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(4.5 * len(datasets), max(5.0, 0.38 * len(common_keys))),
        sharey=True,
        constrained_layout=True,
    )
    y = np.arange(len(common_keys), dtype=np.float64)
    for axis, dataset in zip(np.atleast_1d(axes), datasets, strict=True):
        for structure, label, color, offset in (
            (candidate, "No-side candidate", BLUE, -0.10),
            (reference, "Full model", GOLD, 0.10),
        ):
            records = metrics[(structure.model_id, dataset)].selected_records
            values = np.asarray(
                [
                    [
                        (record.params[key] - EXPLORE_BOUNDS_BASE[key][0])
                        / (EXPLORE_BOUNDS_BASE[key][1] - EXPLORE_BOUNDS_BASE[key][0])
                        for key in common_keys
                    ]
                    for record in records
                ],
                dtype=np.float64,
            )
            axis.errorbar(
                np.mean(values, axis=0),
                y + offset,
                xerr=np.std(values, axis=0),
                fmt="o",
                markersize=4,
                color=color,
                ecolor=color,
                capsize=2,
                label=label,
            )
        axis.axvline(0.0, color=INK, linewidth=0.7, linestyle="--")
        axis.axvline(1.0, color=INK, linewidth=0.7, linestyle="--")
        axis.set_xlim(-0.08, 1.08)
        axis.set_title(DATASET_LABELS.get(dataset, dataset))
        axis.set_xlabel("Bound-normalized mean +/- SD")
        axis.grid(axis="x", color=GRID, linewidth=0.6)
    np.atleast_1d(axes)[0].set_yticks(y, common_keys, fontsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Common-parameter stability: no-side candidate versus full model", fontsize=14)
    _save_figure(fig, output_dir / "model_common_parameter_stability.png")


def plot_tree_distance_first_later_nll(
    metrics: dict[tuple[str, str], ModelDatasetMetric],
    datasets: tuple[str, ...],
    output_dir: Path,
) -> None:
    contexts = [
        structure for structure in registry.STRUCTURES if not structure.tree and not structure.distance
    ]
    context = min(
        contexts,
        key=lambda base: min(
            sum(
                metrics[
                    (
                        registry.BiasStructure(
                            base.side,
                            base.switch,
                            base.class_bias,
                            tree,
                            distance,
                        ).model_id,
                        dataset,
                    )
                ].prediction_bic
                for dataset in datasets
            )
            for tree in (False, True)
            for distance in (False, True)
        ),
    )
    variants = tuple(
        registry.BiasStructure(
            context.side,
            context.switch,
            context.class_bias,
            tree,
            distance,
        )
        for tree, distance in ((False, False), (False, True), (True, False), (True, True))
    )
    labels = ("neither", "distance", "tree", "tree+distance")
    fig, axes = plt.subplots(2, len(datasets), figsize=(4.2 * len(datasets), 6.7), sharey="row", constrained_layout=True)
    for col, dataset in enumerate(datasets):
        trials, _ = load_subject_trials(processed_data_path(dataset), "all")
        trial_by_id = {int(trial["trial_id"]): trial for trial in trials}
        first_values: list[float] = []
        later_values: list[float] = []
        for variant in variants:
            best = metrics[(variant.model_id, dataset)].records[0]
            _, nll_curve, counts, _ = _record_diagnostics(best, trial_by_id)
            first_values.append(float(nll_curve[0]))
            later_values.append(
                float(np.sum(nll_curve[1:] * counts[1:]) / np.sum(counts[1:]))
            )
        for row, (values, title) in enumerate(
            ((first_values, "First fixation"), (later_values, "After first fixation"))
        ):
            axes[row, col].bar(
                np.arange(4),
                values,
                color=["#B8C4CC", GOLD, BLUE, PINK],
                edgecolor=INK,
                linewidth=0.5,
            )
            axes[row, col].set_xticks(np.arange(4), labels, rotation=30, ha="right")
            axes[row, col].grid(axis="y", color=GRID, linewidth=0.6)
            if row == 0:
                axes[row, col].set_title(DATASET_LABELS.get(dataset, dataset))
            axes[row, col].text(
                0.02,
                0.96,
                title,
                transform=axes[row, col].transAxes,
                ha="left",
                va="top",
                fontsize=9,
                color=INK,
            )
    axes[0, 0].set_ylabel("Mean NLL per first prediction")
    axes[1, 0].set_ylabel("Mean NLL per later prediction")
    fig.suptitle(
        "Tree-distance timing comparison within best side/switch/class context "
        f"s{int(context.side)}-w{int(context.switch)}-c{int(context.class_bias)}",
        fontsize=12,
    )
    _save_figure(fig, output_dir / "tree_distance_first_vs_later_nll.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(registry.multiseed.DEFAULT_DATASETS))
    parser.add_argument("--minimum-seeds", type=int, default=30)
    parser.add_argument("--load-workers", type=int, default=150)
    parser.add_argument("--diagnostic-workers", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--profile-grid-size", type=int, default=0)
    parser.add_argument("--profile-maxiter", type=int, default=50)
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Only generate the optional tree-distance profile likelihood figure.",
    )
    parser.add_argument(
        "--core-summary-only",
        action="store_true",
        help="Only generate the class/tree/distance core-selection evidence figure.",
    )
    parser.add_argument(
        "--diagnostic-model",
        choices=tuple(sorted(registry.STRUCTURE_BY_ID)),
        help="Generate full selected-basin diagnostics for one specified structure.",
    )
    parser.add_argument(
        "--reference-model",
        choices=tuple(sorted(registry.STRUCTURE_BY_ID)),
        help="Compare --diagnostic-model against this structure.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = registry.multiseed.parse_datasets(args.datasets)
    if args.minimum_seeds < 1:
        raise ValueError("--minimum-seeds must be >= 1.")
    if args.load_workers < 1:
        raise ValueError("--load-workers must be >= 1.")
    if args.diagnostic_workers < 1:
        raise ValueError("--diagnostic-workers must be >= 1.")
    if args.profile_only and args.profile_grid_size < 3:
        raise ValueError("--profile-only requires --profile-grid-size >= 3.")
    if args.profile_only and args.core_summary_only:
        raise ValueError("--profile-only and --core-summary-only are mutually exclusive.")
    if args.reference_model and not args.diagnostic_model:
        raise ValueError("--reference-model requires --diagnostic-model.")
    if args.diagnostic_model and (args.profile_only or args.core_summary_only):
        raise ValueError(
            "--diagnostic-model cannot be combined with --profile-only or "
            "--core-summary-only."
        )
    if args.diagnostic_model == args.reference_model:
        raise ValueError("Diagnostic and reference models must differ.")
    if args.diagnostic_model:
        model_ids = (args.diagnostic_model,) + (
            (args.reference_model,) if args.reference_model else ()
        )
        structures = tuple(registry.STRUCTURE_BY_ID[model_id] for model_id in model_ids)
    elif args.core_summary_only:
        structures = _core_evidence_structures()
    else:
        structures = registry.STRUCTURES
    metrics = collect_metrics(
        structures,
        datasets,
        args.minimum_seeds,
        args.load_workers,
    )
    if args.core_summary_only:
        plot_core_bias_evidence_summary(metrics, datasets, args.output_dir)
        return 0
    if args.diagnostic_model:
        candidate = registry.STRUCTURE_BY_ID[args.diagnostic_model]
        candidate_output = args.output_dir / candidate.model_id
        plot_final_model_stability(candidate, metrics, datasets, candidate_output)
        candidate_diagnostics = load_structure_diagnostics(
            candidate,
            metrics,
            datasets,
            args.diagnostic_workers,
        )
        plot_final_model_diagnostics(
            candidate,
            metrics,
            datasets,
            candidate_output,
            candidate_diagnostics,
        )
        if args.reference_model:
            reference = registry.STRUCTURE_BY_ID[args.reference_model]
            comparison_output = (
                args.output_dir / f"{candidate.model_id}_vs_{reference.model_id}"
            )
            reference_diagnostics = load_structure_diagnostics(
                reference,
                metrics,
                datasets,
                args.diagnostic_workers,
            )
            diagnostics = {
                candidate.model_id: candidate_diagnostics,
                reference.model_id: reference_diagnostics,
            }
            plot_model_comparison_summary(
                candidate,
                reference,
                metrics,
                diagnostics,
                datasets,
                comparison_output,
            )
            plot_model_comparison_trajectories(
                candidate,
                reference,
                diagnostics,
                datasets,
                comparison_output,
            )
            plot_model_common_parameter_stability(
                candidate,
                reference,
                metrics,
                datasets,
                comparison_output,
            )
        return 0
    prediction_bic = aggregate_bic(metrics, datasets, "prediction_bic")
    trial_bic = aggregate_bic(metrics, datasets, "trial_bic")
    parameter_counts = {
        structure.model_id: metrics[(structure.model_id, datasets[0])].parameter_count
        for structure in registry.STRUCTURES
    }
    final_model_id, admissible = choose_final_model(
        prediction_bic,
        trial_bic,
        parameter_counts,
    )
    final_structure = registry.STRUCTURE_BY_ID[final_model_id]
    print(f"Admissible structures: {sorted(admissible)}", flush=True)
    print(f"Selected structure: {final_model_id}", flush=True)
    if args.profile_only:
        plot_tree_distance_profile_likelihood(
            metrics,
            datasets,
            args.output_dir,
            args.profile_grid_size,
            args.profile_maxiter,
        )
        return 0
    plot_bic_heatmaps(metrics, datasets, args.output_dir)
    plot_optimization_basin_stability(metrics, datasets, args.output_dir)
    plot_shapley_and_interactions(metrics, datasets, args.output_dir)
    plot_tree_distance_analysis(metrics, datasets, args.output_dir)
    if args.profile_grid_size:
        plot_tree_distance_profile_likelihood(
            metrics,
            datasets,
            args.output_dir,
            args.profile_grid_size,
            args.profile_maxiter,
        )
    plot_final_model_stability(final_structure, metrics, datasets, args.output_dir)
    plot_final_model_diagnostics(final_structure, metrics, datasets, args.output_dir)
    plot_tree_distance_first_later_nll(metrics, datasets, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
