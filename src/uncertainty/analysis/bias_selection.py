"""Statistics for the five-family exploration bias-structure experiment."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


FEATURE_NAMES = ("side", "switch", "class", "tree", "distance")
MIN_LEADING_BASIN_NLL_GAP = 2.0


def bic_from_nll(nll: float, parameter_count: int, sample_count: int) -> float:
    """Return BIC using a negative log likelihood and an explicit sample unit."""
    loss = float(nll)
    k = int(parameter_count)
    n = int(sample_count)
    if not np.isfinite(loss):
        raise ValueError(f"nll must be finite, got {nll}.")
    if k < 0:
        raise ValueError(f"parameter_count must be >= 0, got {parameter_count}.")
    if n < 1:
        raise ValueError(f"sample_count must be >= 1, got {sample_count}.")
    return float(2.0 * loss + k * math.log(n))


def likelihood_cpd(full_nll: float, reduced_nll: float) -> float:
    """Return the likelihood analogue of partial determination.

    The value is the fraction of the reduced model's negative log likelihood
    removed by adding the held-out feature family. Negative values are allowed
    so the same definition can be used with held-out losses.
    """
    full = float(full_nll)
    reduced = float(reduced_nll)
    if not np.isfinite(full) or not np.isfinite(reduced):
        raise ValueError("full_nll and reduced_nll must be finite.")
    if reduced <= 0.0:
        raise ValueError(f"reduced_nll must be positive, got {reduced_nll}.")
    return float((reduced - full) / reduced)


def leading_basin_count(nll_values: Sequence[float]) -> tuple[int, float, float, bool]:
    """Keep fits before the first robustly large adjacent NLL jump."""
    losses = np.sort(np.asarray(nll_values, dtype=np.float64))
    if losses.ndim != 1 or losses.size == 0 or not np.all(np.isfinite(losses)):
        raise ValueError("nll_values must be a non-empty finite one-dimensional sequence.")
    if losses.size == 1:
        return 1, 0.0, 0.0, False
    gaps = np.diff(losses)
    median_gap = float(np.median(gaps))
    mad_gap = float(np.median(np.abs(gaps - median_gap)))
    threshold = max(
        MIN_LEADING_BASIN_NLL_GAP,
        median_gap + 10.0 * 1.4826 * mad_gap,
    )
    significant = np.flatnonzero(gaps > threshold)
    if significant.size == 0:
        return int(losses.size), float(np.max(gaps)), threshold, False
    split = int(significant[0])
    return split + 1, float(gaps[split]), threshold, True


def aggregate_scores(
    scores: Mapping[tuple[bool, ...], Mapping[str, float]],
    datasets: Sequence[str],
) -> dict[tuple[bool, ...], float]:
    """Sum one structure score over the common dataset list."""
    dataset_order = tuple(str(dataset) for dataset in datasets)
    if not dataset_order:
        raise ValueError("At least one dataset is required.")
    aggregated: dict[tuple[bool, ...], float] = {}
    for structure, by_dataset in scores.items():
        missing = [dataset for dataset in dataset_order if dataset not in by_dataset]
        if missing:
            raise ValueError(f"Structure {structure} is missing datasets {missing}.")
        values = np.asarray(
            [by_dataset[dataset] for dataset in dataset_order],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Structure {structure} contains non-finite scores.")
        aggregated[tuple(bool(value) for value in structure)] = float(np.sum(values))
    return aggregated


def _validate_full_factorial(
    cost_by_structure: Mapping[tuple[bool, ...], float],
) -> tuple[int, dict[tuple[bool, ...], float]]:
    costs = {
        tuple(bool(value) for value in structure): float(cost)
        for structure, cost in cost_by_structure.items()
    }
    if not costs:
        raise ValueError("cost_by_structure must not be empty.")
    dimensions = {len(structure) for structure in costs}
    if len(dimensions) != 1:
        raise ValueError("All structures must have the same number of feature flags.")
    n_features = next(iter(dimensions))
    expected = 2**n_features
    if len(costs) != expected:
        raise ValueError(f"Expected a full {expected}-structure factorial, got {len(costs)}.")
    if not np.all(np.isfinite(np.asarray(tuple(costs.values()), dtype=np.float64))):
        raise ValueError("All structure costs must be finite.")
    for mask in range(expected):
        structure = tuple(bool(mask & (1 << idx)) for idx in range(n_features))
        if structure not in costs:
            raise ValueError(f"Full factorial is missing structure {structure}.")
    return n_features, costs


def bic_shapley_contributions(
    cost_by_structure: Mapping[tuple[bool, ...], float],
) -> np.ndarray:
    """Return positive BIC improvements attributed to each feature family."""
    n_features, costs = _validate_full_factorial(cost_by_structure)
    contributions = np.zeros(n_features, dtype=np.float64)
    denominator = math.factorial(n_features)
    for feature in range(n_features):
        others = [idx for idx in range(n_features) if idx != feature]
        for mask in range(2 ** len(others)):
            base = [False] * n_features
            subset_size = 0
            for bit, index in enumerate(others):
                enabled = bool(mask & (1 << bit))
                base[index] = enabled
                subset_size += int(enabled)
            with_feature = list(base)
            with_feature[feature] = True
            weight = (
                math.factorial(subset_size)
                * math.factorial(n_features - subset_size - 1)
                / denominator
            )
            contributions[feature] += weight * (
                costs[tuple(base)] - costs[tuple(with_feature)]
            )
    return contributions


def mean_pairwise_bic_interactions(
    cost_by_structure: Mapping[tuple[bool, ...], float],
) -> np.ndarray:
    """Average pairwise BIC synergy over every setting of the other features."""
    n_features, costs = _validate_full_factorial(cost_by_structure)
    interactions = np.zeros((n_features, n_features), dtype=np.float64)
    for first in range(n_features):
        for second in range(first + 1, n_features):
            others = [idx for idx in range(n_features) if idx not in {first, second}]
            values: list[float] = []
            for mask in range(2 ** len(others)):
                base = [False] * n_features
                for bit, index in enumerate(others):
                    base[index] = bool(mask & (1 << bit))
                first_only = list(base)
                first_only[first] = True
                second_only = list(base)
                second_only[second] = True
                both = list(first_only)
                both[second] = True
                values.append(
                    costs[tuple(first_only)]
                    + costs[tuple(second_only)]
                    - costs[tuple(base)]
                    - costs[tuple(both)]
                )
            interactions[first, second] = interactions[second, first] = float(
                np.mean(values)
            )
    return interactions


def choose_parsimonious_structure(
    prediction_bic: Mapping[str, float],
    trial_bic: Mapping[str, float],
    parameter_counts: Mapping[str, int],
) -> str:
    """Apply the preregistered dual-BIC and parsimony selection rule."""
    model_ids = set(prediction_bic)
    if not model_ids or set(trial_bic) != model_ids or set(parameter_counts) != model_ids:
        raise ValueError("Prediction BIC, trial BIC, and parameter counts must share model IDs.")
    pred_best = min(float(prediction_bic[model_id]) for model_id in model_ids)
    admissible = {
        model_id
        for model_id in model_ids
        if float(prediction_bic[model_id]) - pred_best <= 10.0
    }
    trial_best = min(float(trial_bic[model_id]) for model_id in model_ids)
    trial_admissible = {
        model_id
        for model_id in admissible
        if float(trial_bic[model_id]) - trial_best <= 10.0
    }
    if trial_admissible:
        admissible = trial_admissible
    return min(
        admissible,
        key=lambda model_id: (
            int(parameter_counts[model_id]),
            float(trial_bic[model_id]),
            float(prediction_bic[model_id]),
            model_id,
        ),
    )


__all__ = [
    "FEATURE_NAMES",
    "MIN_LEADING_BASIN_NLL_GAP",
    "aggregate_scores",
    "bic_from_nll",
    "bic_shapley_contributions",
    "choose_parsimonious_structure",
    "leading_basin_count",
    "likelihood_cpd",
    "mean_pairwise_bic_interactions",
]
