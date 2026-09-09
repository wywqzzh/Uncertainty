"""Categorical-belief exploration mathematics, replay, and simulation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import njit

from uncertainty.task import TaskGeometry, TrialBatch, relative_direction_features

from .path_information import (
    _fill_path_mutual_information,
    fill_path_information_batch,
    information_batch_kernel,
    validate_information_geometry,
)


_BIAS_ORDER = (
    "distance", "side", "switch", "class", "tree",
    "descendant", "ancestor", "same_level", "vertical",
    "relative_vertical", "relative_horizontal", "target_vertical",
)
_CLASS_COUNT = 6


def _readonly(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype=dtype).copy()
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class CategoricalConfig:
    """Fixed categorical model structure supplied by configuration."""

    value_levels: np.ndarray
    prior: np.ndarray
    confusion: np.ndarray
    enabled_biases: tuple[str, ...]
    path_information: bool = False
    normalize_features: bool = False
    switch_mode: str = "static"
    switch_center: float | None = None
    switch_tau: float | None = None
    forgetting: bool = False
    separate_first_biases: bool = False
    class_mode: str = "fixed"
    class_probabilities: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.class_mode not in ("fixed", "time_table"):
            raise ValueError("class_mode must be fixed or time_table.")
        if self.class_mode == "time_table" and self.separate_first_biases:
            raise ValueError("time_table requires shared first-fixation biases.")
        if self.class_probabilities is not None:
            table = np.asarray(self.class_probabilities, dtype=np.float64)
            if self.class_mode != "time_table":
                raise ValueError("class_probabilities requires class_mode=time_table.")
            if (table.ndim != 2 or table.shape[1] != 3 or not np.all(np.isfinite(table))
                    or np.any(table < 0) or not np.allclose(table.sum(axis=1), 1., rtol=0, atol=1e-12)):
                raise ValueError("class_probabilities must have shape (T, 3) with probability rows.")
            object.__setattr__(self, "class_probabilities", _readonly(table, np.float64))
        if not isinstance(self.separate_first_biases, bool):
            raise TypeError("separate_first_biases must be true or false.")
        if not isinstance(self.forgetting, bool):
            raise TypeError("forgetting must be true or false.")
        if self.switch_mode not in ("static", "exponential"):
            raise ValueError("switch_mode must be static or exponential.")
        if self.switch_mode == "exponential":
            if self.switch_center is None or not np.isfinite(self.switch_center):
                raise ValueError("exponential switch requires a finite switch_center.")
            if self.switch_tau is None or not np.isfinite(self.switch_tau) or self.switch_tau <= 0:
                raise ValueError("exponential switch requires a finite positive switch_tau.")
        if not isinstance(self.normalize_features, bool):
            raise TypeError("normalize_features must be true or false.")
        levels = np.asarray(self.value_levels, dtype=np.float64)
        prior = np.asarray(self.prior, dtype=np.float64)
        confusion = np.asarray(self.confusion, dtype=np.float64)
        if levels.shape != (_CLASS_COUNT,) or not np.all(np.isfinite(levels)):
            raise ValueError("value_levels must contain six finite values.")
        if np.any(np.diff(levels) <= 0.0):
            raise ValueError("value_levels must be strictly increasing.")
        if prior.shape != (_CLASS_COUNT,) or not np.all(np.isfinite(prior)):
            raise ValueError("prior must contain six finite probabilities.")
        if np.any(prior <= 0.0) or not np.isclose(np.sum(prior), 1.0, atol=1e-12):
            raise ValueError("prior must be strictly positive and sum to one.")
        if confusion.shape != (_CLASS_COUNT, _CLASS_COUNT):
            raise ValueError("confusion must have shape (6, 6).")
        if not np.all(np.isfinite(confusion)) or np.any(confusion < 0.0):
            raise ValueError("confusion must contain finite non-negative values.")
        if not np.allclose(np.diag(confusion), 0.0, atol=1e-14):
            raise ValueError("confusion diagonal must be zero.")
        if not np.allclose(np.sum(confusion, axis=0), 1.0, atol=1e-12):
            raise ValueError("each confusion column must sum to one.")

        requested = tuple(str(name).strip().lower() for name in self.enabled_biases)
        invalid = set(requested).difference(_BIAS_ORDER)
        if invalid:
            raise ValueError(f"invalid enabled_biases: {sorted(invalid)}.")
        if len(set(requested)) != len(requested):
            raise ValueError("enabled_biases must not contain duplicates.")
        canonical = tuple(name for name in _BIAS_ORDER if name in requested)
        if "target_vertical" in canonical:
            if "vertical" in canonical:
                raise ValueError("target_vertical cannot be combined with vertical.")
            if self.separate_first_biases:
                raise ValueError("target_vertical requires shared first-fixation biases.")

        object.__setattr__(self, "value_levels", _readonly(levels, np.float64))
        object.__setattr__(self, "prior", _readonly(prior, np.float64))
        object.__setattr__(self, "confusion", _readonly(confusion, np.float64))
        object.__setattr__(self, "enabled_biases", canonical)
        object.__setattr__(self, "path_information", bool(self.path_information))


@dataclass(frozen=True)
class CategoricalData:
    """Validated observed trials with values encoded as category indices 0..5."""

    value_indices: np.ndarray
    fixations: np.ndarray
    lengths: np.ndarray
    trial_ids: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.value_indices, dtype=np.int8)
        fixations = np.asarray(self.fixations, dtype=np.int64)
        lengths = np.asarray(self.lengths, dtype=np.int64)
        trial_ids = np.asarray(self.trial_ids, dtype=np.int64)
        if values.ndim != 2 or values.shape[1] != 14:
            raise ValueError("value_indices must have shape (N, 14).")
        trial_count = values.shape[0]
        if np.any(values < 0) or np.any(values >= _CLASS_COUNT):
            raise ValueError("value_indices must be in [0, 5].")
        if fixations.ndim != 2 or fixations.shape[0] != trial_count:
            raise ValueError("fixations must have shape (N, T).")
        if lengths.shape != (trial_count,) or trial_ids.shape != (trial_count,):
            raise ValueError("lengths and trial_ids must have shape (N,).")
        if np.unique(trial_ids).size != trial_count:
            raise ValueError("trial_ids must be unique.")
        for trial in range(trial_count):
            length = int(lengths[trial])
            if length < 0 or length > fixations.shape[1]:
                raise ValueError(f"invalid fixation length at trial {trial}: {length}.")
            if np.any(fixations[trial, :length] < 1) or np.any(fixations[trial, :length] > 14):
                raise ValueError(f"invalid fixation node at trial {trial}.")
            if np.any(fixations[trial, length:] != -1):
                raise ValueError(f"fixation padding must be -1 at trial {trial}.")
        object.__setattr__(self, "value_indices", _readonly(values, np.int8))
        object.__setattr__(self, "fixations", _readonly(fixations, np.int64))
        object.__setattr__(self, "lengths", _readonly(lengths, np.int64))
        object.__setattr__(self, "trial_ids", _readonly(trial_ids, np.int64))

    @property
    def trial_count(self) -> int:
        return int(self.value_indices.shape[0])

    @property
    def max_fixations(self) -> int:
        return int(self.fixations.shape[1])


@dataclass(frozen=True)
class CategoricalParams:
    q_near: float
    a_far: float
    gamma: float
    beta_value: float
    beta_uncertainty: float
    beta_distance: float | None
    beta_side: float | None
    beta_switch: float | None
    beta_class: tuple[float, float, float] | None
    beta_tree: float | None
    beta_path_information: float | None = None
    beta_descendant: float | None = None
    beta_ancestor: float | None = None
    beta_same_level: float | None = None
    retention: float | None = None
    beta_vertical: float | None = None
    beta_relative_vertical: float | None = None
    beta_relative_horizontal: float | None = None
    beta_first_distance: float | None = None
    beta_first_side: float | None = None
    beta_first_vertical: float | None = None
    beta_first_class: tuple[float, float, float] | None = None
    beta_vertical_left: float | None = None
    beta_vertical_right: float | None = None
    beta_class_time: float | None = None


@dataclass(frozen=True)
class CategoricalScore:
    exploration_nll: float
    prediction_count: int
    accuracy_loss: float | None = None


@dataclass(frozen=True)
class CategoricalRun:
    score: CategoricalScore
    fixations: np.ndarray
    lengths: np.ndarray
    fixation_probabilities: np.ndarray
    belief_trajectory: np.ndarray
    value_trajectory: np.ndarray
    uncertainty_trajectory: np.ndarray
    observations: np.ndarray | None


def _encode_values(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 14 or not np.all(np.isfinite(raw)):
        raise ValueError("node_values must have shape (N, 14) and contain finite values.")
    encoded = np.empty(raw.shape, dtype=np.int8)
    for row in range(raw.shape[0]):
        for column in range(raw.shape[1]):
            matches = np.flatnonzero(np.isclose(levels, raw[row, column], rtol=0.0, atol=1e-12))
            if matches.size != 1:
                raise ValueError(
                    f"node value {raw[row, column]!r} is not one of the configured value_levels."
                )
            encoded[row, column] = int(matches[0])
    return encoded


def prepare_data(batch: TrialBatch, config: CategoricalConfig) -> CategoricalData:
    """Encode a shared TrialBatch once for the categorical model."""
    if batch.node_values.ndim != 2 or batch.node_values.shape[1] != 14:
        raise ValueError("categorical data requires exactly 14 task nodes.")
    return CategoricalData(
        value_indices=_readonly(_encode_values(batch.node_values, config.value_levels), np.int8),
        fixations=_readonly(batch.fixations, np.int64),
        lengths=_readonly(batch.lengths, np.int64),
        trial_ids=_readonly(batch.trial_ids, np.int64),
    )


def validate_parameters(config: CategoricalConfig, params: CategoricalParams) -> None:
    """Reject invalid or inactive parameters before entering compiled code."""
    scalars = (
        params.q_near,
        params.a_far,
        params.gamma,
        params.beta_value,
        params.beta_uncertainty,
    )
    if not np.all(np.isfinite(np.asarray(scalars, dtype=np.float64))):
        raise ValueError("core categorical parameters must be finite.")
    if not 0.0 <= params.q_near <= 1.0 or not 0.0 <= params.a_far <= 1.0:
        raise ValueError("q_near and a_far must be in [0, 1].")
    largest_confusion = float(np.max(config.confusion))
    if params.q_near < largest_confusion / (1.0 + largest_confusion):
        raise ValueError("q_near must make the true category at least as likely as every error.")
    if params.gamma <= 0.0:
        raise ValueError("gamma must be positive.")
    if params.retention is not None and (
        not np.isfinite(params.retention) or not 0.0 <= params.retention <= 1.0
    ):
        raise ValueError("retention must be finite and in [0, 1].")
    if params.beta_path_information is not None and not 0.0 <= params.beta_path_information <= 100.0:
        raise ValueError("beta_path_information must be in [0, 100].")

    expected = {
        "retention": config.forgetting,
        "beta_path_information": config.path_information,
        "beta_distance": "distance" in config.enabled_biases,
        "beta_side": "side" in config.enabled_biases,
        "beta_switch": "switch" in config.enabled_biases,
        "beta_class": "class" in config.enabled_biases and config.class_mode == "fixed",
        "beta_class_time": "class" in config.enabled_biases and config.class_mode == "time_table",
        "beta_tree": "tree" in config.enabled_biases,
        "beta_descendant": "descendant" in config.enabled_biases,
        "beta_ancestor": "ancestor" in config.enabled_biases,
        "beta_same_level": "same_level" in config.enabled_biases,
        "beta_vertical": "vertical" in config.enabled_biases,
        "beta_relative_vertical": "relative_vertical" in config.enabled_biases,
        "beta_relative_horizontal": "relative_horizontal" in config.enabled_biases,
        "beta_first_distance": config.separate_first_biases,
        "beta_first_side": config.separate_first_biases,
        "beta_first_vertical": config.separate_first_biases,
        "beta_first_class": config.separate_first_biases,
        "beta_vertical_left": "target_vertical" in config.enabled_biases,
        "beta_vertical_right": "target_vertical" in config.enabled_biases,
    }
    for name, required in expected.items():
        value = getattr(params, name)
        if (value is not None) != required:
            state = "required" if required else "inactive"
            raise ValueError(f"{name} is {state} for this configuration.")
        if value is not None and name not in ("beta_class", "beta_first_class") and not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    for name in ("beta_class", "beta_first_class"):
        classes = getattr(params, name)
        if classes is not None and (len(classes) != 3 or not np.all(np.isfinite(classes))):
            raise ValueError(f"{name} must contain three finite values.")


def _prepare_policy_features(geometry: TaskGeometry, config: CategoricalConfig):
    """Keep observation distances raw; prepare only the policy's fixed scales."""
    if not config.normalize_features:
        return geometry.distances, geometry.tree_distances, (0.0, 1.0)
    low, high = config.value_levels[0], config.value_levels[-1]
    return (geometry.distances / np.max(geometry.distances),
            geometry.tree_distances / np.max(np.abs(geometry.tree_distances)),
            (float((low + high) / 2), float(2 / (high - low))))


def _pack_biases(config: CategoricalConfig) -> np.ndarray:
    flags = [name in config.enabled_biases for name in _BIAS_ORDER[:11]]
    target_vertical = "target_vertical" in config.enabled_biases
    if config.separate_first_biases or target_vertical:
        flags.append(config.separate_first_biases)  # Index 11 remains the stage flag.
    if target_vertical:
        flags.append(True)
    if config.class_mode == "time_table" and "class" in config.enabled_biases:
        flags[3] = False
        flags.extend([False] * (13 - len(flags)))
        flags.append(True)
    return np.asarray(flags, dtype=np.bool_)


def class_time_counts(data: CategoricalData, geometry: TaskGeometry) -> np.ndarray:
    """Count layer choices by actual fixation number, after dataset filtering."""
    counts = np.zeros((int(data.lengths.max(initial=0)), 3), dtype=np.int64)
    for trial, length in enumerate(data.lengths):
        layers = np.minimum(geometry.node_class[data.fixations[trial, :length]], 2)
        np.add.at(counts, (np.arange(length), layers), 1)
    return counts


def _class_time_table(config: CategoricalConfig, steps: int) -> np.ndarray | None:
    if config.class_mode != "time_table" or "class" not in config.enabled_biases:
        return None
    table = config.class_probabilities
    if table is None or len(table) < steps:
        raise ValueError("time_table requires saved class_probabilities covering all prediction steps.")
    return table


def _switch_feature_table(config: CategoricalConfig, steps: int) -> np.ndarray:
    values = np.zeros(steps + 1)
    if "switch" in config.enabled_biases:
        if config.switch_mode == "exponential":
            values[1:] = np.expm1((np.arange(1, steps + 1) - config.switch_center) / config.switch_tau)
        else:
            values[1:] = 0.5
    return values


@njit(cache=True, inline="always")
def _advance_same_side_run(current: int, fixation: int, length: int, side: np.ndarray) -> int:
    return length + 1 if current != 0 and side[current] == side[fixation] else 1


@njit(cache=True)
def _prediction_switch_values(fixations, lengths, side, table):
    """Flatten pre-decision switch values in the same trial-major order as targets."""
    values = np.empty(np.sum(lengths))
    prediction = 0
    for trial in range(len(lengths)):
        current = length = 0
        for step in range(lengths[trial]):
            values[prediction] = table[length]
            fixation = fixations[trial, step]
            length = _advance_same_side_run(current, fixation, length, side)
            current = fixation
            prediction += 1
    return values


def _pack_params(config: CategoricalConfig, params: CategoricalParams) -> np.ndarray:
    validate_parameters(config, params)
    classes = (0.0, 0.0, 0.0) if params.beta_class is None else params.beta_class
    packed = np.asarray(
        [
            params.q_near,
            params.a_far,
            params.gamma,
            params.beta_value,
            params.beta_uncertainty,
            0.0 if params.beta_distance is None else params.beta_distance,
            0.0 if params.beta_side is None else params.beta_side,
            0.0 if params.beta_switch is None else params.beta_switch,
            classes[0],
            classes[1],
            classes[2],
            0.0 if params.beta_tree is None else params.beta_tree,
            0.0 if params.beta_path_information is None else params.beta_path_information,
            0.0 if params.beta_descendant is None else params.beta_descendant,
            0.0 if params.beta_ancestor is None else params.beta_ancestor,
            0.0 if params.beta_same_level is None else params.beta_same_level,
            1.0 if params.retention is None else params.retention,
            0.0 if params.beta_vertical is None else params.beta_vertical,
            0.0 if params.beta_relative_vertical is None else params.beta_relative_vertical,
            0.0 if params.beta_relative_horizontal is None else params.beta_relative_horizontal,
        ],
        dtype=np.float64,
    )
    if config.separate_first_biases:
        packed = np.concatenate((packed, np.array([
            params.beta_first_distance, params.beta_first_side, params.beta_first_vertical,
            *params.beta_first_class,
        ], dtype=np.float64)))
    if "target_vertical" in config.enabled_biases:
        packed = np.concatenate((packed, np.zeros(6), np.array([
            params.beta_vertical_left, params.beta_vertical_right,
        ], dtype=np.float64)))
    if params.beta_class_time is not None:
        packed = np.concatenate((packed, np.zeros(28 - len(packed)), [params.beta_class_time]))
    return packed


def _validate_geometry(geometry: TaskGeometry) -> None:
    if geometry.distances.shape != (15, 15):
        raise ValueError("categorical model requires a (15, 15) distance matrix.")
    if geometry.tree_distances.shape != (15, 15):
        raise ValueError("categorical model requires a (15, 15) tree-distance matrix.")
    if (
        geometry.descendants.shape != (15, 15)
        or geometry.ancestors.shape != (15, 15)
        or geometry.same_level.shape != (15, 15)
    ):
        raise ValueError("categorical model requires three (15, 15) relation matrices.")
    if geometry.side.shape != (15,) or geometry.node_class.shape != (15,):
        raise ValueError("categorical model requires 15-node side and class arrays.")
    if not np.all(np.isfinite(geometry.distances)) or float(np.max(geometry.distances)) <= 0.0:
        raise ValueError("geometry distances must be finite and have a positive maximum.")


@njit(cache=True, inline="always")
def information_weight(
    distance: float,
    max_distance: float,
    a_far: float,
    gamma: float,
) -> float:
    """Weight of near-view evidence at one task distance."""
    normalized = distance / max_distance
    if normalized < 0.0:
        normalized = 0.0
    elif normalized > 1.0:
        normalized = 1.0
    return a_far + (1.0 - a_far) * (1.0 - normalized) ** gamma


@njit(cache=True, inline="always")
def _fill_observation_matrix(
    distance: float,
    max_distance: float,
    confusion: np.ndarray,
    q_near: float,
    a_far: float,
    gamma: float,
    output: np.ndarray,
) -> None:
    weight = information_weight(distance, max_distance, a_far, gamma)
    uniform = (1.0 - weight) / _CLASS_COUNT
    for observation in range(_CLASS_COUNT):
        for true_value in range(_CLASS_COUNT):
            if observation == true_value:
                output[observation, true_value] = weight * q_near + uniform
            else:
                output[observation, true_value] = (
                    weight * (1.0 - q_near) * confusion[observation, true_value] + uniform
                )


@njit(cache=True)
def _fill_observation_kernels(
    distances: np.ndarray,
    confusion: np.ndarray,
    params: np.ndarray,
    output: np.ndarray,
) -> None:
    max_distance = np.max(distances)
    for source in range(distances.shape[0]):
        for target_index in range(distances.shape[0] - 1):
            target = target_index + 1
            _fill_observation_matrix(
                distances[source, target],
                max_distance,
                confusion,
                params[0],
                params[1],
                params[2],
                output[source, target_index],
            )


@njit(cache=True, inline="always")
def _bayesian_update_inplace(
    belief: np.ndarray,
    observation: int,
    kernel: np.ndarray,
) -> None:
    denominator = 0.0
    for value in range(_CLASS_COUNT):
        denominator += belief[value] * kernel[observation, value]
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ValueError("observation has zero or invalid predictive probability.")
    for value in range(_CLASS_COUNT):
        belief[value] = belief[value] * kernel[observation, value] / denominator


@njit(cache=True, inline="always")
def _enumerated_update_inplace(
    belief: np.ndarray,
    true_value: int,
    kernel: np.ndarray,
    workspace: np.ndarray,
) -> None:
    for value in range(_CLASS_COUNT):
        workspace[value] = 0.0
    for observation in range(_CLASS_COUNT):
        observation_weight = kernel[observation, true_value]
        if observation_weight == 0.0:
            continue
        denominator = 0.0
        for value in range(_CLASS_COUNT):
            denominator += belief[value] * kernel[observation, value]
        if denominator <= 0.0 or not math.isfinite(denominator):
            raise ValueError("enumerated observation has zero predictive probability.")
        for value in range(_CLASS_COUNT):
            workspace[value] += observation_weight * belief[value] * kernel[observation, value] / denominator
    total = 0.0
    for value in range(_CLASS_COUNT):
        total += workspace[value]
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("enumerated posterior is invalid.")
    for value in range(_CLASS_COUNT):
        belief[value] = workspace[value] / total


@njit(cache=True, inline="always")
def _update_all_enumerated(
    belief: np.ndarray,
    true_values: np.ndarray,
    kernels: np.ndarray,
    workspace: np.ndarray,
) -> None:
    for node in range(belief.shape[0]):
        _enumerated_update_inplace(belief[node], int(true_values[node]), kernels[node], workspace)


@njit(cache=True, inline="always")
def _forget_unfixated(
    belief: np.ndarray, fixation: int, prior: np.ndarray, retention: float,
) -> None:
    """Mix unfixated nodes toward the prior after the observation update."""
    if retention == 1.0:
        return
    for node in range(belief.shape[0]):
        if node != fixation - 1:
            for value in range(belief.shape[1]):
                belief[node, value] = (
                    retention * belief[node, value] + (1.0 - retention) * prior[value]
                )


@njit(cache=True, inline="always")
def _fill_belief_statistics(
    belief: np.ndarray,
    value_levels: np.ndarray,
    means: np.ndarray,
    uncertainties: np.ndarray,
) -> None:
    for node in range(belief.shape[0]):
        mean = 0.0
        for value in range(_CLASS_COUNT):
            mean += belief[node, value] * value_levels[value]
        entropy = 0.0
        for value in range(_CLASS_COUNT):
            probability = belief[node, value]
            if probability > 0.0:
                entropy -= probability * math.log(probability)
        means[node] = mean
        uncertainties[node] = entropy / math.log(_CLASS_COUNT)


@njit(cache=True, inline="always")
def _fill_policy_logits(
    means: np.ndarray,
    uncertainties: np.ndarray,
    path_information: np.ndarray,
    use_path_information: bool,
    current_fixation: int,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    descendants: np.ndarray,
    ancestors: np.ndarray,
    same_level: np.ndarray,
    side: np.ndarray,
    vertical: np.ndarray,
    relative_directions: tuple[np.ndarray, np.ndarray],
    node_class: np.ndarray,
    biases: np.ndarray,
    params: np.ndarray,
    logits: np.ndarray,
    value_transform: tuple[float, float] = (0.0, 1.0),
    switch_value: float = 0.5,
    class_probabilities=None,
) -> None:
    beta_value, beta_uncertainty = params[3], params[4]
    beta_distance, beta_side, beta_switch = params[5], params[6], params[7]
    beta_class = (params[8], params[9], params[10])
    beta_tree = params[11]
    beta_path_information = params[12]
    beta_descendant, beta_ancestor, beta_same_level = params[13], params[14], params[15]
    first = biases.size > 11 and biases[11] and current_fixation == 0
    if first:
        beta_class = (params[23], params[24], params[25])
    class_mean = 0.0
    if first or biases[3]:
        for node_index in range(means.shape[0]):
            cls = int(node_class[node_index + 1])
            if cls < 3:
                class_mean += beta_class[cls]
        class_mean /= means.shape[0]

    current_side = side[current_fixation] if current_fixation != 0 else 0.0
    for node_index in range(means.shape[0]):
        node = node_index + 1
        mean = (means[node_index] - value_transform[0]) * value_transform[1]
        value = beta_value * mean + beta_uncertainty * uncertainties[node_index]
        if use_path_information:
            value += beta_path_information * path_information[node_index]
        if first:
            value -= params[20] * distances[0, node]
            value += params[21] * (side[node] - 0.5)
            value += params[22] * vertical[node]
            cls = int(node_class[node])
            if cls < 3:
                value += beta_class[cls]
            logits[node_index] = value - class_mean
            continue
        if biases[0]:
            value -= beta_distance * distances[current_fixation, node]
        if biases[1]:
            value += beta_side * (side[node] - 0.5)
        if biases[2] and current_fixation != 0:
            value += beta_switch * (switch_value if side[node] != current_side else -switch_value)
        if biases[3]:
            cls = int(node_class[node])
            if cls < 3:
                value += beta_class[cls]
            value -= class_mean
        if biases[4]:
            value += beta_tree * tree_distances[current_fixation, node]
        if biases[5] and descendants[current_fixation, node]:
            value += beta_descendant
        if biases[6] and ancestors[current_fixation, node]:
            value += beta_ancestor
        if biases[7] and same_level[current_fixation, node]:
            value += beta_same_level
        if biases[8]:
            value += params[17] * vertical[node]
        if biases[9]:
            value += params[18] * relative_directions[0][current_fixation, node]
        if biases[10]:
            value += params[19] * relative_directions[1][current_fixation, node]
        if biases.size > 12 and biases[12]:
            value += (params[26] if side[node] == 1 else params[27]) * vertical[node]
        if class_probabilities is not None:
            value += params[28] * class_probabilities[min(int(node_class[node]), 2)]
        logits[node_index] = value


@njit(cache=True, inline="always")
def _nll_from_logits(logits: np.ndarray, target: int) -> float:
    maximum = logits[0]
    for node in range(1, logits.shape[0]):
        maximum = max(maximum, logits[node])
    total = 0.0
    for node in range(logits.shape[0]):
        total += math.exp(logits[node] - maximum)
    return math.log(total) + maximum - logits[target]


@njit(cache=True, inline="always")
def _accuracy_loss_from_logits(logits: np.ndarray, target: int, tau: float = 0.02) -> float:
    """Bounded smooth approximation to the Top-1 error indicator."""
    competitor = -np.inf
    for node in range(logits.shape[0]):
        if node != target:
            competitor = max(competitor, logits[node])
    scaled = (competitor - logits[target]) / tau
    if scaled >= 0.0:
        exponential = math.exp(-scaled)
        return 1.0 / (1.0 + exponential)
    exponential = math.exp(scaled)
    return exponential / (1.0 + exponential)


@njit(cache=True, inline="always")
def _probabilities_and_nll(
    logits: np.ndarray,
    target: int,
    probabilities: np.ndarray,
) -> float:
    maximum = logits[0]
    for node in range(1, logits.shape[0]):
        maximum = max(maximum, logits[node])
    total = 0.0
    for node in range(logits.shape[0]):
        probabilities[node] = math.exp(logits[node] - maximum)
        total += probabilities[node]
    for node in range(logits.shape[0]):
        probabilities[node] /= total
    return _nll_from_logits(logits, target)


def _trial_schedule(lengths: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Active trials form a contiguous prefix; outputs retain original row order."""
    order = np.argsort(-lengths, kind="stable")
    active_counts = np.array([np.count_nonzero(lengths > step) for step in range(steps)], dtype=np.int64)
    prediction_offsets = np.concatenate(([0], np.cumsum(lengths)))
    return order, active_counts, prediction_offsets


@njit(cache=True)
def _replay_trials(
    value_indices: np.ndarray,
    fixations: np.ndarray,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    descendants: np.ndarray,
    ancestors: np.ndarray,
    same_level: np.ndarray,
    side: np.ndarray,
    vertical: np.ndarray,
    relative_directions: tuple[np.ndarray, np.ndarray],
    node_class: np.ndarray,
    value_levels: np.ndarray,
    prior: np.ndarray,
    confusion: np.ndarray,
    biases: np.ndarray,
    use_path_information: bool,
    params: np.ndarray,
    include_accuracy: bool,
    accuracy_tau: float,
    schedule: tuple[np.ndarray, np.ndarray, np.ndarray],
    fill_information,
    outputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    switch_table: np.ndarray,
    prediction_features: np.ndarray | None = None,
    policy_features=None,
    class_table=None,
) -> tuple[float, float]:
    """Time-ordered trial batches; score and recorded replay share this loop.

    Only the MI computation uses cross-trial SIMD. Belief updates and policy
    math reuse the same scalar Numba functions as the direct scorer.
    """
    count = value_indices.shape[0]
    policy_distances, policy_tree, value_transform = (
        (distances, tree_distances, (0.0, 1.0)) if policy_features is None else policy_features)
    order, active_counts, prediction_offsets = schedule
    kernels = np.empty((15, 14, _CLASS_COUNT, _CLASS_COUNT))
    _fill_observation_kernels(distances, confusion, params, kernels)
    beliefs = np.empty((count, 14, _CLASS_COUNT))
    information = np.empty((count if use_path_information else 1, 14))
    current_fixations = np.zeros(count, dtype=np.int64)
    same_side_runs = np.zeros(count, dtype=np.int64)
    means = np.empty(14)
    uncertainties = np.empty(14)
    logits = np.empty(14)
    probabilities = np.empty(14)
    workspace = np.empty(_CLASS_COUNT)
    losses = np.empty(prediction_offsets[-1])
    accuracy_losses = np.empty(prediction_offsets[-1] if include_accuracy else 0)
    if outputs is not None:
        fixation_probabilities, belief_trajectory, value_trajectory, uncertainty_trajectory = outputs

    for row in range(count):
        trial = order[row]
        for node in range(14):
            for value in range(_CLASS_COUNT):
                beliefs[row, node, value] = prior[value]
        if outputs is not None:
            _fill_belief_statistics(beliefs[row], value_levels, means, uncertainties)
            belief_trajectory[trial, 0] = beliefs[row]
            value_trajectory[trial, 0] = means
            uncertainty_trajectory[trial, 0] = uncertainties
        _update_all_enumerated(beliefs[row], value_indices[trial], kernels[0], workspace)
        if outputs is not None:
            _fill_belief_statistics(beliefs[row], value_levels, means, uncertainties)
            belief_trajectory[trial, 1] = beliefs[row]
            value_trajectory[trial, 1] = means
            uncertainty_trajectory[trial, 1] = uncertainties

    for step in range(fixations.shape[1]):
        batch_size = active_counts[step]
        if batch_size == 0:
            continue
        if use_path_information:
            fill_path_information_batch(beliefs[:batch_size], information[:batch_size], fill_information)
        for row in range(batch_size):
            trial = order[row]
            belief = beliefs[row]
            _fill_belief_statistics(belief, value_levels, means, uncertainties)
            _fill_policy_logits(
                means, uncertainties, information[row if use_path_information else 0],
                use_path_information, current_fixations[row],
                policy_distances, policy_tree, descendants, ancestors, same_level,
                side, vertical, relative_directions, node_class, biases, params, logits, value_transform,
                switch_table[same_side_runs[row]],
                None if class_table is None else class_table[step],
            )
            fixation = int(fixations[trial, step])
            prediction = prediction_offsets[trial] + step
            if prediction_features is not None:
                prediction_features[prediction, :, 0] = means
                prediction_features[prediction, :, 1] = uncertainties
                if use_path_information:
                    prediction_features[prediction, :, 2] = information[row]
            losses[prediction] = _nll_from_logits(logits, fixation - 1)
            if include_accuracy:
                accuracy_losses[prediction] = _accuracy_loss_from_logits(
                    logits, fixation - 1, accuracy_tau)
            if outputs is not None:
                _probabilities_and_nll(logits, fixation - 1, probabilities)
                fixation_probabilities[trial, step] = probabilities
            _update_all_enumerated(belief, value_indices[trial], kernels[fixation], workspace)
            if params[16] != 1.0:
                _forget_unfixated(belief, fixation, prior, params[16])
            same_side_runs[row] = _advance_same_side_run(
                current_fixations[row], fixation, same_side_runs[row], side)
            current_fixations[row] = fixation
            if outputs is not None:
                _fill_belief_statistics(belief, value_levels, means, uncertainties)
                belief_trajectory[trial, step + 2] = belief
                value_trajectory[trial, step + 2] = means
                uncertainty_trajectory[trial, step + 2] = uncertainties

    # Preserve the original trial-major accumulation, including within-trial order.
    loss = 0.0
    accuracy = 0.0
    for prediction in range(losses.size):
        loss += losses[prediction]
        if include_accuracy:
            accuracy += accuracy_losses[prediction]
    return loss, accuracy


@njit(cache=True)
def _policy_bias_jacobian(
    distances, tree_distances, descendants, ancestors, same_level, side, vertical,
    relative_directions, node_class, biases,
):
    """Derive linear bias features through the same logit function used in replay."""
    separate = biases.size > 11 and biases[11]
    target_vertical = biases.size > 12 and biases[12]
    features = np.zeros((15, 14, 19 if separate else (15 if target_vertical else 13)))
    zeros = np.zeros(14)
    params = np.zeros(29 if biases.size > 13 and biases[13]
                      else (28 if target_vertical else (26 if separate else 20)))
    logits = np.empty(14)
    for coefficient, parameter_index in enumerate((5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19)):
        params[parameter_index] = 1.0
        for current in range(1 if separate else 0, 15):
            _fill_policy_logits(zeros, zeros, zeros, False, current, distances,
                                tree_distances, descendants, ancestors, same_level,
                                side, vertical, relative_directions, node_class, biases, params,
                                logits, switch_value=1.0)
            features[current, :, coefficient] = logits
        params[parameter_index] = 0.0
    if separate:
        for coefficient in range(6):
            parameter_index = 20 + coefficient
            params[parameter_index] = 1.0
            _fill_policy_logits(zeros, zeros, zeros, False, 0, distances,
                                tree_distances, descendants, ancestors, same_level,
                                side, vertical, relative_directions, node_class, biases, params, logits)
            features[0, :, 13 + coefficient] = logits
            params[parameter_index] = 0.0
    if target_vertical:
        for coefficient in range(2):
            params[26 + coefficient] = 1.0
            for current in range(15):
                _fill_policy_logits(zeros, zeros, zeros, False, current, distances,
                                    tree_distances, descendants, ancestors, same_level,
                                    side, vertical, relative_directions, node_class, biases, params, logits)
                features[current, :, 13 + coefficient] = logits
            params[26 + coefficient] = 0.0
    return features


@njit(cache=True)
def _cached_policy_score(
    features, current_fixations, targets, distances, tree_distances,
    descendants, ancestors, same_level, side, vertical, relative_directions,
    node_class, biases, use_path_information, params, bias_jacobian,
    accuracy_lambda, accuracy_tau, switch_values,
    value_transform=(0.0, 1.0),
    class_table=None, prediction_steps=None,
):
    """Score cached decision states and differentiate loss in packed policy order."""
    gradient = np.zeros(params.size)
    logits = np.empty(14)
    residual = np.empty(14)
    no_information = np.zeros(14)
    loss = accuracy = 0.0
    separate = biases.size > 11 and biases[11]
    for prediction in range(targets.size):
        means = features[prediction, :, 0]
        entropy = features[prediction, :, 1]
        information = features[prediction, :, 2] if use_path_information else no_information
        current = current_fixations[prediction]
        target = targets[prediction]
        _fill_policy_logits(means, entropy, information, use_path_information, current,
                            distances, tree_distances, descendants, ancestors, same_level,
                            side, vertical, relative_directions, node_class, biases, params, logits, value_transform,
                            switch_values[prediction],
                            None if class_table is None else class_table[prediction_steps[prediction]])
        loss += _probabilities_and_nll(logits, target, residual)
        residual[target] -= 1.0
        if accuracy_lambda > 0.0:
            point_loss = _accuracy_loss_from_logits(logits, target, accuracy_tau)
            accuracy += point_loss
            # At a tie, the first strongest wrong node gives a valid subgradient.
            competitor = 1 if target == 0 else 0
            for node in range(14):
                if node != target and logits[node] > logits[competitor]:
                    competitor = node
            slope = accuracy_lambda * point_loss * (1.0 - point_loss) / accuracy_tau
            residual[competitor] += slope
            residual[target] -= slope
        for node in range(14):
            error = residual[node]
            gradient[3] += error * ((means[node] - value_transform[0]) * value_transform[1])
            gradient[4] += error * entropy[node]
            if class_table is not None:
                gradient[28] += error * class_table[prediction_steps[prediction], min(int(node_class[node+1]), 2)]
            if separate and current == 0:
                for coefficient in range(6):
                    gradient[20 + coefficient] += error * bias_jacobian[0, node, 13 + coefficient]
            else:
                for coefficient, parameter_index in enumerate((5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 17, 18, 19)):
                    feature = bias_jacobian[current, node, coefficient]
                    if coefficient == 2:
                        feature *= switch_values[prediction]
                    gradient[parameter_index] += error * feature
                if biases.size > 12 and biases[12]:
                    gradient[26] += error * bias_jacobian[current, node, 13]
                    gradient[27] += error * bias_jacobian[current, node, 14]
            if use_path_information:
                gradient[12] += error * information[node]
    return loss, accuracy, gradient


@njit(cache=True, inline="always")
def _sample_categorical(probabilities: np.ndarray) -> int:
    draw = np.random.random()
    cumulative = 0.0
    for index in range(probabilities.shape[0]):
        cumulative += probabilities[index]
        if draw <= cumulative:
            return index
    return probabilities.shape[0] - 1


@njit(cache=True)
def _simulate_trials(
    value_indices: np.ndarray,
    max_fixations: int,
    seed: int,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    descendants: np.ndarray,
    ancestors: np.ndarray,
    same_level: np.ndarray,
    side: np.ndarray,
    vertical: np.ndarray,
    relative_directions: tuple[np.ndarray, np.ndarray],
    node_class: np.ndarray,
    value_levels: np.ndarray,
    prior: np.ndarray,
    confusion: np.ndarray,
    paths: np.ndarray,
    biases: np.ndarray,
    use_path_information: bool,
    params: np.ndarray,
    fixations: np.ndarray,
    fixation_probabilities: np.ndarray,
    belief_trajectory: np.ndarray,
    value_trajectory: np.ndarray,
    uncertainty_trajectory: np.ndarray,
    observations: np.ndarray,
    switch_table: np.ndarray,
    policy_features=None,
    class_table=None,
) -> float:
    np.random.seed(seed)
    policy_distances, policy_tree, value_transform = (
        (distances, tree_distances, (0.0, 1.0)) if policy_features is None else policy_features)
    node_count = value_indices.shape[1]
    kernels = np.empty((node_count + 1, node_count, _CLASS_COUNT, _CLASS_COUNT))
    _fill_observation_kernels(distances, confusion, params, kernels)
    belief = np.empty((node_count, _CLASS_COUNT))
    means = np.empty(node_count)
    uncertainties = np.empty(node_count)
    path_information = np.empty(node_count)
    logits = np.empty(node_count)
    probabilities = np.empty(node_count)
    loss = 0.0

    for trial in range(value_indices.shape[0]):
        for node in range(node_count):
            for value in range(_CLASS_COUNT):
                belief[node, value] = prior[value]
                belief_trajectory[trial, 0, node, value] = prior[value]
        _fill_belief_statistics(belief, value_levels, means, uncertainties)
        value_trajectory[trial, 0] = means
        uncertainty_trajectory[trial, 0] = uncertainties

        for node in range(node_count):
            true_value = int(value_indices[trial, node])
            observation = _sample_categorical(kernels[0, node, :, true_value])
            observations[trial, 0, node] = observation
            _bayesian_update_inplace(belief[node], observation, kernels[0, node])
        _fill_belief_statistics(belief, value_levels, means, uncertainties)
        belief_trajectory[trial, 1] = belief
        value_trajectory[trial, 1] = means
        uncertainty_trajectory[trial, 1] = uncertainties

        current_fixation = 0
        same_side_run = 0
        for step in range(max_fixations):
            if use_path_information:
                _fill_path_mutual_information(belief, paths, path_information)
            _fill_policy_logits(
                means,
                uncertainties,
                path_information,
                use_path_information,
                current_fixation,
                policy_distances,
                policy_tree,
                descendants,
                ancestors,
                same_level,
                side,
                vertical,
                relative_directions,
                node_class,
                biases,
                params,
                logits,
                value_transform,
                switch_table[same_side_run],
                None if class_table is None else class_table[step],
            )
            _probabilities_and_nll(logits, 0, probabilities)
            fixation_index = _sample_categorical(probabilities)
            fixation = fixation_index + 1
            fixations[trial, step] = fixation
            fixation_probabilities[trial, step] = probabilities
            loss -= math.log(max(probabilities[fixation_index], 1e-300))

            for node in range(node_count):
                true_value = int(value_indices[trial, node])
                observation = _sample_categorical(kernels[fixation, node, :, true_value])
                observations[trial, step + 1, node] = observation
                _bayesian_update_inplace(belief[node], observation, kernels[fixation, node])
            if params[16] != 1.0:
                _forget_unfixated(belief, fixation, prior, params[16])
            _fill_belief_statistics(belief, value_levels, means, uncertainties)
            belief_trajectory[trial, step + 2] = belief
            value_trajectory[trial, step + 2] = means
            uncertainty_trajectory[trial, step + 2] = uncertainties
            same_side_run = _advance_same_side_run(current_fixation, fixation, same_side_run, side)
            current_fixation = fixation
    return loss


def observation_accuracy(
    distances: np.ndarray, max_distance: float, q_near: float, a_far: float, gamma: float
) -> np.ndarray:
    """Correct-category probability, using the observation kernel's distance law."""
    distances = np.asarray(distances, dtype=np.float64)
    weight = np.array(
        [information_weight(float(d), max_distance, a_far, gamma) for d in distances.ravel()]
    ).reshape(distances.shape)
    return weight * q_near + (1.0 - weight) / _CLASS_COUNT


def observation_matrix(
    distance: float,
    max_distance: float,
    confusion: np.ndarray,
    q_near: float,
    a_far: float,
    gamma: float,
) -> np.ndarray:
    """Mix near-distance recognition with uniform observations as distance increases."""
    matrix = np.asarray(confusion, dtype=np.float64)
    if matrix.shape != (_CLASS_COUNT, _CLASS_COUNT):
        raise ValueError("confusion must have shape (6, 6).")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0.0):
        raise ValueError("confusion must be finite and non-negative.")
    if not np.allclose(np.diag(matrix), 0.0, atol=1e-14) or not np.allclose(
        np.sum(matrix, axis=0), 1.0, atol=1e-12
    ):
        raise ValueError("confusion must have zero diagonal and column sums of one.")
    if not np.isfinite(distance) or not np.isfinite(max_distance) or max_distance <= 0.0:
        raise ValueError("distance must be finite and max_distance must be positive.")
    if distance < 0.0 or distance > max_distance + 1e-12:
        raise ValueError("distance must lie in [0, max_distance].")
    if not 0.0 <= q_near <= 1.0 or not 0.0 <= a_far <= 1.0 or gamma <= 0.0:
        raise ValueError("q_near and a_far must be in [0, 1] and gamma must be positive.")
    largest_confusion = float(np.max(matrix))
    if q_near < largest_confusion / (1.0 + largest_confusion) or not np.isfinite(gamma):
        raise ValueError("q_near must favor the true category and gamma must be finite.")
    output = np.empty((_CLASS_COUNT, _CLASS_COUNT), dtype=np.float64)
    _fill_observation_matrix(
        float(distance),
        float(max_distance),
        matrix,
        float(q_near),
        float(a_far),
        float(gamma),
        output,
    )
    return output


def bayesian_update(
    belief: np.ndarray,
    observation: int,
    kernel: np.ndarray,
) -> np.ndarray:
    """Return the posterior for one realized categorical observation."""
    posterior = np.asarray(belief, dtype=np.float64).copy()
    matrix = np.asarray(kernel, dtype=np.float64)
    if posterior.shape != (_CLASS_COUNT,) or matrix.shape != (_CLASS_COUNT, _CLASS_COUNT):
        raise ValueError("belief must have shape (6,) and kernel shape (6, 6).")
    if (
        not np.all(np.isfinite(posterior))
        or np.any(posterior < 0.0)
        or not np.isclose(np.sum(posterior), 1.0, atol=1e-12)
    ):
        raise ValueError("belief must be a finite probability vector.")
    observed = int(observation)
    if observed < 0 or observed >= _CLASS_COUNT:
        raise ValueError("observation must be an internal category index in [0, 5].")
    _bayesian_update_inplace(posterior, observed, matrix)
    return posterior


def enumerated_update(
    belief: np.ndarray,
    true_value: int,
    kernel: np.ndarray,
) -> np.ndarray:
    """Return the exact expected posterior over all six possible observations."""
    posterior = np.asarray(belief, dtype=np.float64).copy()
    matrix = np.asarray(kernel, dtype=np.float64)
    if posterior.shape != (_CLASS_COUNT,) or matrix.shape != (_CLASS_COUNT, _CLASS_COUNT):
        raise ValueError("belief must have shape (6,) and kernel shape (6, 6).")
    if (
        not np.all(np.isfinite(posterior))
        or np.any(posterior < 0.0)
        or not np.isclose(np.sum(posterior), 1.0, atol=1e-12)
    ):
        raise ValueError("belief must be a finite probability vector.")
    value = int(true_value)
    if value < 0 or value >= _CLASS_COUNT:
        raise ValueError("true_value must be an internal category index in [0, 5].")
    workspace = np.empty(_CLASS_COUNT, dtype=np.float64)
    _enumerated_update_inplace(posterior, value, matrix, workspace)
    return posterior


def belief_statistics(
    belief: np.ndarray,
    value_levels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return node-wise expected values and entropy normalized by log(6)."""
    probabilities = np.asarray(belief, dtype=np.float64)
    levels = np.asarray(value_levels, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != _CLASS_COUNT:
        raise ValueError("belief must have shape (N, 6).")
    if levels.shape != (_CLASS_COUNT,):
        raise ValueError("value_levels must have shape (6,).")
    if np.any(probabilities < 0.0) or not np.allclose(np.sum(probabilities, axis=1), 1.0, atol=1e-12):
        raise ValueError("each belief row must be a probability vector.")
    means = np.empty(probabilities.shape[0], dtype=np.float64)
    uncertainties = np.empty(probabilities.shape[0], dtype=np.float64)
    _fill_belief_statistics(probabilities, levels, means, uncertainties)
    return means, uncertainties


def policy_logits(
    belief: np.ndarray,
    current_fixation: int,
    geometry: TaskGeometry,
    config: CategoricalConfig,
    params: CategoricalParams,
    *,
    same_side_run: int | None = None,
    fixation_number: int | None = None,
) -> np.ndarray:
    """Return direct-policy logits for all 14 candidate fixations."""
    _validate_geometry(geometry)
    probabilities = np.asarray(belief, dtype=np.float64)
    if probabilities.shape != (14, _CLASS_COUNT):
        raise ValueError("belief must have shape (14, 6).")
    current = int(current_fixation)
    if current < 0 or current > 14:
        raise ValueError("current_fixation must be in [0, 14].")
    class_row = None
    if config.class_mode == "time_table" and "class" in config.enabled_biases:
        step = 1 if current == 0 and fixation_number is None else fixation_number
        if step is None or int(step) != step or step < 1:
            raise ValueError("time_table requires a positive fixation_number.")
        class_row = _class_time_table(config, int(step))[int(step)-1]
    switch_value = 0.5
    if current != 0 and "switch" in config.enabled_biases and config.switch_mode == "exponential":
        if same_side_run is None or same_side_run < 1 or int(same_side_run) != same_side_run:
            raise ValueError("exponential switch requires a positive integer same_side_run.")
        switch_value = _switch_feature_table(config, int(same_side_run))[-1]
    means, uncertainties = belief_statistics(probabilities, config.value_levels)
    path_information = np.empty(14, dtype=np.float64)
    if config.path_information:
        _fill_path_mutual_information(probabilities, geometry.paths, path_information)
    logits = np.empty(14, dtype=np.float64)
    distances, tree, value_transform = _prepare_policy_features(geometry, config)
    _fill_policy_logits(
        means,
        uncertainties,
        path_information,
        config.path_information,
        current,
        distances,
        tree,
        geometry.descendants,
        geometry.ancestors,
        geometry.same_level,
        geometry.side,
        0.5 * np.sign(geometry.coordinates[:, 1]),
        relative_direction_features(),
        geometry.node_class,
        _pack_biases(config),
        _pack_params(config, params),
        logits,
        value_transform,
        switch_value,
        class_row,
    )
    return logits


def _validate_execution(
    data: CategoricalData,
    geometry: TaskGeometry,
) -> None:
    _validate_geometry(geometry)
    if data.value_indices.ndim != 2 or data.value_indices.shape[1] != 14:
        raise ValueError("value_indices must have shape (N, 14).")
    if data.fixations.ndim != 2 or data.fixations.shape[0] != data.trial_count:
        raise ValueError("fixations must have shape (N, T).")
    if data.lengths.shape != (data.trial_count,):
        raise ValueError("lengths must have shape (N,).")


def _prepare_score(
    data: CategoricalData, geometry: TaskGeometry, config: CategoricalConfig, *,
    include_accuracy: bool = False, accuracy_tau: float = 0.02,
    prediction_features: np.ndarray | None = None,
) -> Callable[[CategoricalParams], CategoricalScore]:
    """Bind the time-ordered trial batch scorer once per fit."""
    _validate_execution(data, geometry)
    arguments = (
        data.value_indices,
        data.fixations,
        geometry.distances,
        geometry.tree_distances,
        geometry.descendants,
        geometry.ancestors,
        geometry.same_level,
        geometry.side,
        0.5 * np.sign(geometry.coordinates[:, 1]),
        relative_direction_features(),
        geometry.node_class,
        config.value_levels,
        config.prior,
        config.confusion,
        _pack_biases(config),
        config.path_information,
    )
    predictions = int(data.lengths.sum())
    fill_information = None
    if config.path_information:
        validate_information_geometry(geometry.paths)
        fill_information, _ = information_batch_kernel()
    schedule = _trial_schedule(data.lengths, data.max_fixations)
    policy_features = _prepare_policy_features(geometry, config)
    switch_table = _switch_feature_table(config, data.max_fixations)
    class_table = _class_time_table(config, int(data.lengths.max(initial=0)))

    def score(params: CategoricalParams) -> CategoricalScore:
        nll, accuracy = _replay_trials(
            *arguments, _pack_params(config, params), include_accuracy, accuracy_tau,
            schedule, fill_information, None, switch_table, prediction_features, policy_features, class_table,
        )
        return CategoricalScore(float(nll), predictions, float(accuracy) if include_accuracy else None)

    return score


def score_model(
    data: CategoricalData,
    geometry: TaskGeometry,
    config: CategoricalConfig,
    params: CategoricalParams,
    *,
    include_accuracy: bool = False,
    accuracy_tau: float = 0.02,
) -> CategoricalScore:
    """Return raw NLL and optional unweighted smooth accuracy loss."""
    return _prepare_score(
        data, geometry, config,
        include_accuracy=include_accuracy,
        accuracy_tau=accuracy_tau,
    )(params)


def run_model(
    data: CategoricalData,
    geometry: TaskGeometry,
    config: CategoricalConfig,
    params: CategoricalParams,
) -> CategoricalRun:
    """Teacher-force observed fixations and return complete categorical trajectories."""
    _validate_execution(data, geometry)
    states = data.max_fixations + 2
    fixation_probabilities = np.full((data.trial_count, data.max_fixations, 14), np.nan, dtype=np.float64)
    belief_trajectory = np.full((data.trial_count, states, 14, _CLASS_COUNT), np.nan, dtype=np.float64)
    value_trajectory = np.full((data.trial_count, states, 14), np.nan, dtype=np.float64)
    uncertainty_trajectory = np.full((data.trial_count, states, 14), np.nan, dtype=np.float64)
    arguments = (
        data.value_indices,
        data.fixations,
        geometry.distances,
        geometry.tree_distances,
        geometry.descendants,
        geometry.ancestors,
        geometry.same_level,
        geometry.side,
        0.5 * np.sign(geometry.coordinates[:, 1]),
        relative_direction_features(),
        geometry.node_class,
        config.value_levels,
        config.prior,
        config.confusion,
        _pack_biases(config),
        config.path_information,
    )
    outputs = (
        fixation_probabilities,
        belief_trajectory,
        value_trajectory,
        uncertainty_trajectory,
    )
    packed = _pack_params(config, params)
    fill_information = None
    if config.path_information:
        validate_information_geometry(geometry.paths)
        fill_information, _ = information_batch_kernel()
    loss, _ = _replay_trials(
        *arguments, packed, False, 0.02,
        _trial_schedule(data.lengths, data.max_fixations), fill_information, outputs,
        _switch_feature_table(config, data.max_fixations),
        policy_features=_prepare_policy_features(geometry, config),
        class_table=_class_time_table(config, int(data.lengths.max(initial=0))),
    )
    return CategoricalRun(
        score=CategoricalScore(float(loss), int(np.sum(data.lengths))),
        fixations=data.fixations.copy(),
        lengths=data.lengths.copy(),
        fixation_probabilities=fixation_probabilities,
        belief_trajectory=belief_trajectory,
        value_trajectory=value_trajectory,
        uncertainty_trajectory=uncertainty_trajectory,
        observations=None,
    )


def simulate_model(
    node_values: np.ndarray,
    geometry: TaskGeometry,
    config: CategoricalConfig,
    params: CategoricalParams,
    max_fixations: int,
    seed: int,
) -> CategoricalRun:
    """Simulate fixed-length exploration with realized categorical observations."""
    _validate_geometry(geometry)
    values = np.asarray(node_values, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    value_indices = np.ascontiguousarray(_encode_values(values, config.value_levels), dtype=np.int8)
    steps = int(max_fixations)
    if steps < 0:
        raise ValueError("max_fixations must be non-negative.")
    class_table = _class_time_table(config, steps)
    trial_count = value_indices.shape[0]
    fixations = np.empty((trial_count, steps), dtype=np.int64)
    lengths = np.full(trial_count, steps, dtype=np.int64)
    fixation_probabilities = np.empty((trial_count, steps, 14), dtype=np.float64)
    belief_trajectory = np.empty((trial_count, steps + 2, 14, _CLASS_COUNT), dtype=np.float64)
    value_trajectory = np.empty((trial_count, steps + 2, 14), dtype=np.float64)
    uncertainty_trajectory = np.empty((trial_count, steps + 2, 14), dtype=np.float64)
    observations = np.empty((trial_count, steps + 1, 14), dtype=np.int8)
    loss = _simulate_trials(
        value_indices,
        steps,
        int(seed),
        geometry.distances,
        geometry.tree_distances,
        geometry.descendants,
        geometry.ancestors,
        geometry.same_level,
        geometry.side,
        0.5 * np.sign(geometry.coordinates[:, 1]),
        relative_direction_features(),
        geometry.node_class,
        config.value_levels,
        config.prior,
        config.confusion,
        geometry.paths,
        _pack_biases(config),
        config.path_information,
        _pack_params(config, params),
        fixations,
        fixation_probabilities,
        belief_trajectory,
        value_trajectory,
        uncertainty_trajectory,
        observations,
        _switch_feature_table(config, steps),
        _prepare_policy_features(geometry, config),
        class_table,
    )
    return CategoricalRun(
        score=CategoricalScore(float(loss), trial_count * steps),
        fixations=fixations,
        lengths=lengths,
        fixation_probabilities=fixation_probabilities,
        belief_trajectory=belief_trajectory,
        value_trajectory=value_trajectory,
        uncertainty_trajectory=uncertainty_trajectory,
        observations=config.value_levels[observations],
    )


__all__ = [
    "CategoricalConfig",
    "CategoricalData",
    "CategoricalParams",
    "CategoricalRun",
    "CategoricalScore",
    "bayesian_update",
    "belief_statistics",
    "enumerated_update",
    "information_weight",
    "observation_accuracy",
    "observation_matrix",
    "policy_logits",
    "prepare_data",
    "run_model",
    "score_model",
    "simulate_model",
    "validate_parameters",
]
