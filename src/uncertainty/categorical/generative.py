"""Categorical-belief exploration mathematics, replay, and simulation."""

from __future__ import annotations

import math
from collections import namedtuple
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import njit

from uncertainty.task import TaskGeometry, TrialBatch

from .decision import path_features, choice_log_probabilities, _choice_statistics
from .decision import (attention_prior, attention_mixture, filter_path_attention,
                       attention_path_mask, attention_choice, attention_readout, choice_nll_from_logs)
from .path_information import (
    conditionals_batch_kernel,
    fill_node_conditionals_batch,
    node_path_conditionals,
    _fill_path_mutual_information,
    fill_path_information_batch,
    information_batch_kernel,
    validate_information_geometry,
)


_BIAS_ORDER = (
    "distance", "side", "switch", "class", "tree",
    "descendant", "ancestor", "same_level", "target_vertical",
)
_CLASS_COUNT = 6

# One internal layout for Python packing, Numba indexing, and optimizer gradients.
_parameter_names = (
    "q_near", "a_far", "gamma", "beta_value", "beta_uncertainty",
    "beta_distance", "beta_side", "beta_switch", "beta_class1", "beta_class2",
    "beta_class3", "beta_tree", "beta_path_information", "beta_descendant",
    "beta_ancestor", "beta_same_level", "retention", "beta_vertical_left", "beta_vertical_right",
    "beta_path_gain",
    "choice_beta_value", "choice_beta_uncertainty",
    "attention_retention", "attention_bias", "choice_attention_bias",
    "observation_tau_ms",
)
_PackedParameters = namedtuple("_PackedParameters", _parameter_names)
_parameter_index = _PackedParameters(*range(len(_parameter_names)))
_bias_parameter_indices = tuple(
    index for index, name in enumerate(_parameter_names)
    if name.startswith("beta_") and name not in (
        "beta_value", "beta_uncertainty", "beta_path_information", "beta_path_gain")
)
_observation_parameter_names = ("q_near", "a_far", "gamma", "retention", "observation_tau_ms")
_choice_indices = (_parameter_index.choice_beta_value, _parameter_index.choice_beta_uncertainty)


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
    path_choice_gain: bool = False
    choice_model: bool = False
    path_attention: bool = False
    duration_observation: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.duration_observation, bool):
            raise TypeError("duration_observation must be true or false.")
        if not isinstance(self.path_attention, bool):
            raise TypeError("path_attention must be true or false.")
        if self.path_attention and not self.choice_model:
            raise ValueError("path_attention requires choice_model.")
        if not isinstance(self.choice_model, bool):
            raise TypeError("choice_model must be true or false.")
        if self.choice_model and self.path_choice_gain:
            raise ValueError("choice_model cannot use path_choice_gain, which reads future choice labels.")
        if not isinstance(self.path_choice_gain, bool):
            raise TypeError("path_choice_gain must be true or false.")
        if self.path_choice_gain and not np.array_equal(self.value_levels, np.arange(1, 7)):
            raise ValueError("path_choice_gain requires value levels 1..6.")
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
    chosen_paths: np.ndarray | None = None
    fixation_duration_ms: np.ndarray | None = None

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
        if self.chosen_paths is not None:
            chosen = np.asarray(self.chosen_paths)
            if chosen.shape != (trial_count, 3) or np.any(chosen != chosen.astype(np.int64)):
                raise ValueError("chosen_paths must contain integer node IDs with shape (N, 3).")
            object.__setattr__(self, "chosen_paths", _readonly(chosen, np.int64))
        if self.fixation_duration_ms is not None:
            object.__setattr__(self, "fixation_duration_ms", _validated_durations(
                self.fixation_duration_ms, fixations.shape, lengths))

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
    beta_vertical_left: float | None = None
    beta_vertical_right: float | None = None
    beta_path_gain: float | None = None
    choice_beta_value: float | None = None
    choice_beta_uncertainty: float | None = None
    attention_retention: float | None = None
    attention_bias: float | None = None
    choice_attention_bias: float | None = None
    observation_tau_ms: float | None = None


@dataclass(frozen=True)
class CategoricalScore:
    exploration_nll: float
    prediction_count: int
    accuracy_loss: float | None = None
    choice_nll: float | None = None
    choice_count: int = 0
    choice_probabilities: np.ndarray | None = None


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
    terminal_features: np.ndarray | None = None
    choice_probabilities: np.ndarray | None = None
    choice_targets: np.ndarray | None = None
    choice_log_probabilities: np.ndarray | None = None
    attention_prior: np.ndarray | None = None
    attention_posterior: np.ndarray | None = None
    fixation_losses: np.ndarray | None = None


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


def _validated_durations(durations, shape, lengths):
    """Validate completed fixation times; padding is unused and canonicalized to zero."""
    array = np.asarray(durations, dtype=np.float64)
    if array.shape != shape:
        raise ValueError("fixation_duration_ms must have shape (N, T), matching fixations.")
    active = np.arange(shape[1])[None, :] < lengths[:, None]
    if not np.all(np.isfinite(array[active])) or np.any(array[active] < 0.0):
        raise ValueError("active fixation_duration_ms must be finite and nonnegative.")
    array = array.copy()
    array[~active] = 0.0
    return _readonly(array, np.float64)


def prepare_data(batch: TrialBatch, config: CategoricalConfig, *,
                 fixation_duration_ms: np.ndarray | None = None) -> CategoricalData:
    """Encode a shared TrialBatch once for the categorical model."""
    if batch.node_values.ndim != 2 or batch.node_values.shape[1] != 14:
        raise ValueError("categorical data requires exactly 14 task nodes.")
    return CategoricalData(
        value_indices=_readonly(_encode_values(batch.node_values, config.value_levels), np.int8),
        fixations=_readonly(batch.fixations, np.int64),
        lengths=_readonly(batch.lengths, np.int64),
        trial_ids=_readonly(batch.trial_ids, np.int64),
        chosen_paths=batch.chosen_paths if config.path_choice_gain or config.choice_model else None,
        fixation_duration_ms=fixation_duration_ms,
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

    for name, upper in (("attention_retention", 1.0), ("attention_bias", 10.0),
                        ("choice_attention_bias", 10.0)):
        value = getattr(params, name)
        if value is not None and (not np.isfinite(value) or not 0.0 <= value <= upper):
            raise ValueError(f"{name} must be finite and in [0, {upper}].")
    if params.observation_tau_ms is not None and (
        not np.isfinite(params.observation_tau_ms) or not 1.0 <= params.observation_tau_ms <= 1000.0
    ):
        raise ValueError("observation_tau_ms must be finite and in [1, 1000] ms.")
    expected = {
        "observation_tau_ms": config.duration_observation,
        "attention_retention": config.path_attention,
        "attention_bias": config.path_attention,
        "choice_attention_bias": config.path_attention,
        "choice_beta_value": config.choice_model,
        "choice_beta_uncertainty": config.choice_model,
        "beta_path_gain": config.path_choice_gain,
        "retention": config.forgetting,
        "beta_path_information": config.path_information,
        "beta_distance": "distance" in config.enabled_biases,
        "beta_side": "side" in config.enabled_biases,
        "beta_switch": "switch" in config.enabled_biases,
        "beta_class": "class" in config.enabled_biases,
        "beta_tree": "tree" in config.enabled_biases,
        "beta_descendant": "descendant" in config.enabled_biases,
        "beta_ancestor": "ancestor" in config.enabled_biases,
        "beta_same_level": "same_level" in config.enabled_biases,
        "beta_vertical_left": "target_vertical" in config.enabled_biases,
        "beta_vertical_right": "target_vertical" in config.enabled_biases,
    }
    for name, required in expected.items():
        value = getattr(params, name)
        if (value is not None) != required:
            state = "required" if required else "inactive"
            raise ValueError(f"{name} is {state} for this configuration.")
        if value is not None and name != "beta_class" and not np.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if params.beta_class is not None and (len(params.beta_class) != 3 or not np.all(np.isfinite(params.beta_class))):
        raise ValueError("beta_class must contain three finite values.")


def _prepare_policy_features(geometry: TaskGeometry, config: CategoricalConfig):
    """Keep observation distances raw; prepare only the policy's fixed scales."""
    if not config.normalize_features:
        return geometry.distances, geometry.tree_distances, (0.0, 1.0)
    low, high = config.value_levels[0], config.value_levels[-1]
    return (geometry.distances / np.max(geometry.distances),
            geometry.tree_distances / np.max(np.abs(geometry.tree_distances)),
            (float(low), float(1 / (high - low))))


def _pack_biases(config: CategoricalConfig) -> np.ndarray:
    return np.asarray([name in config.enabled_biases for name in _BIAS_ORDER], dtype=np.bool_)


def _switch_feature_table(config: CategoricalConfig, steps: int) -> np.ndarray:
    values = np.zeros(steps + 1)
    if "switch" in config.enabled_biases:
        if config.switch_mode == "exponential":
            values[1:] = np.expm1((np.arange(1, steps + 1) - config.switch_center) / config.switch_tau)
        else:
            values[1:] = 1.0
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
    packed = _PackedParameters(
        q_near=params.q_near,
        a_far=params.a_far,
        gamma=params.gamma,
        beta_value=params.beta_value,
        beta_uncertainty=params.beta_uncertainty,
        beta_distance=0.0 if params.beta_distance is None else params.beta_distance,
        beta_side=0.0 if params.beta_side is None else params.beta_side,
        beta_switch=0.0 if params.beta_switch is None else params.beta_switch,
        beta_class1=classes[0], beta_class2=classes[1], beta_class3=classes[2],
        beta_tree=0.0 if params.beta_tree is None else params.beta_tree,
        beta_path_information=0.0 if params.beta_path_information is None else params.beta_path_information,
        beta_descendant=0.0 if params.beta_descendant is None else params.beta_descendant,
        beta_ancestor=0.0 if params.beta_ancestor is None else params.beta_ancestor,
        beta_same_level=0.0 if params.beta_same_level is None else params.beta_same_level,
        retention=1.0 if params.retention is None else params.retention,
        beta_vertical_left=0.0 if params.beta_vertical_left is None else params.beta_vertical_left,
        beta_vertical_right=0.0 if params.beta_vertical_right is None else params.beta_vertical_right,
        beta_path_gain=0.0 if params.beta_path_gain is None else params.beta_path_gain,
        choice_beta_value=0.0 if params.choice_beta_value is None else params.choice_beta_value,
        choice_beta_uncertainty=0.0 if params.choice_beta_uncertainty is None else params.choice_beta_uncertainty,
        attention_retention=0.0 if params.attention_retention is None else params.attention_retention,
        attention_bias=0.0 if params.attention_bias is None else params.attention_bias,
        choice_attention_bias=0.0 if params.choice_attention_bias is None else params.choice_attention_bias,
        observation_tau_ms=0.0 if params.observation_tau_ms is None else params.observation_tau_ms,
    )
    return np.asarray(packed, dtype=np.float64)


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
                params[_parameter_index.q_near],
                params[_parameter_index.a_far],
                params[_parameter_index.gamma],
                output[source, target_index],
            )


@njit(cache=True, inline="always")
def _duration_kernel(kernel, duration_ms, tau_ms):
    """Use the same duration-adjusted channel for likelihoods and observation weights."""
    weight = -math.expm1(-duration_ms / tau_ms)
    return weight * kernel + (1.0 - weight) / _CLASS_COUNT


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


@njit(cache=True)
def _fill_path_choice_gain(belief, true_values, conditional, kernels, chosen_path, out):
    """Change only one node, then reweight fixed outside beliefs exactly."""
    before = 0.0
    for value in range(6):
        before += belief[0, value] * conditional[0, value, chosen_path]
    log_before = math.log(max(before, 1e-300))
    posterior = np.empty(6)
    workspace = np.empty(6)
    for node in range(14):
        posterior[:] = belief[node]
        _enumerated_update_inplace(posterior, true_values[node], kernels[node + 1, node], workspace)
        after = 0.0
        for value in range(6):
            after += posterior[value] * conditional[node, value, chosen_path]
        out[node] = math.log(max(after, 1e-300)) - log_before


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
    node_class: np.ndarray,
    biases: np.ndarray,
    params: np.ndarray,
    logits: np.ndarray,
    value_transform: tuple[float, float] = (0.0, 1.0),
    switch_value: float = 1.0,
    path_gain: np.ndarray | None = None,
) -> None:
    beta_value, beta_uncertainty = params[_parameter_index.beta_value], params[_parameter_index.beta_uncertainty]
    beta_distance, beta_side, beta_switch = params[_parameter_index.beta_distance], params[_parameter_index.beta_side], params[_parameter_index.beta_switch]
    beta_class = (params[_parameter_index.beta_class1], params[_parameter_index.beta_class2], params[_parameter_index.beta_class3])
    beta_tree = params[_parameter_index.beta_tree]
    beta_path_information = params[_parameter_index.beta_path_information]
    beta_descendant, beta_ancestor, beta_same_level = params[_parameter_index.beta_descendant], params[_parameter_index.beta_ancestor], params[_parameter_index.beta_same_level]

    current_side = side[current_fixation] if current_fixation != 0 else 0.0
    for node_index in range(means.shape[0]):
        node = node_index + 1
        mean = (means[node_index] - value_transform[0]) * value_transform[1]
        value = beta_value * mean + beta_uncertainty * uncertainties[node_index]
        if use_path_information:
            value += beta_path_information * path_information[node_index]
        if path_gain is not None:
            value += params[_parameter_index.beta_path_gain] * path_gain[node_index]
        if biases[0]:
            value -= beta_distance * distances[current_fixation, node]
        if biases[1]:
            value += beta_side * (2.0 * side[node] - 1.0)
        if biases[2] and current_fixation != 0:
            value += beta_switch * (switch_value if side[node] != current_side else -switch_value)
        if biases[3]:
            cls = int(node_class[node])
            if cls < 3:
                value += beta_class[cls]
        if biases[4]:
            value += beta_tree * tree_distances[current_fixation, node]
        if biases[5] and descendants[current_fixation, node]:
            value += beta_descendant
        if biases[6] and ancestors[current_fixation, node]:
            value += beta_ancestor
        if biases[7] and same_level[current_fixation, node]:
            value += beta_same_level
        if biases[8]:
            value += (params[_parameter_index.beta_vertical_left] if side[node] == 1 else params[_parameter_index.beta_vertical_right]) * vertical[node]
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
def _attention_prediction(logits, features, params, previous, previous_derivative,
                          first, mask, logit_derivative):
    """Bind packed policy parameters; zero derivative columns select score-only math."""
    coefficients = params[_parameter_index.choice_beta_value:_parameter_index.choice_beta_uncertainty + 1]
    prior, derivative = attention_prior(
        features, coefficients, params[_parameter_index.attention_retention],
        previous, previous_derivative, first, _choice_indices, _parameter_index.attention_retention)
    logs, jacobian, emissions, emission_jacobian = attention_mixture(
        logits, logit_derivative, prior, derivative, params[_parameter_index.attention_bias],
        mask, _parameter_index.attention_bias)
    return prior, derivative, logs, jacobian, emissions, emission_jacobian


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
    use_path_gain=False,
    chosen_indices=None,
    fill_conditionals=None,
    terminal_features=None,
    paths=None,
    use_attention=False,
    attention_outputs=None,
    terminal_attention_logs=None,
    fixation_losses=None,
    prediction_path_features=None,
    fixation_duration_ms=None,
) -> tuple[float, float]:
    """Time-ordered trial batches; score and recorded replay share this loop.

    Only the MI computation uses cross-trial SIMD. Belief updates and policy
    math reuse the same scalar Numba functions as the direct scorer.
    Optional terminal features store summed node means and mean node entropy.
    """
    count = value_indices.shape[0]
    policy_distances, policy_tree, value_transform = (
        (distances, tree_distances, (0.0, 1.0)) if policy_features is None else policy_features)
    order, active_counts, prediction_offsets = schedule
    kernels = np.empty((15, 14, _CLASS_COUNT, _CLASS_COUNT))
    _fill_observation_kernels(distances, confusion, params, kernels)
    beliefs = np.empty((count, 14, _CLASS_COUNT))
    information = np.empty((count if use_path_information else 1, 14))
    gains = np.empty((count if use_path_gain else 0, 14))
    conditionals = np.empty((64 if use_path_gain else 0, 14, 6, 8))
    current_fixations = np.zeros(count, dtype=np.int64)
    same_side_runs = np.zeros(count, dtype=np.int64)
    means = np.empty(14)
    uncertainties = np.empty(14)
    logits = np.empty(14)
    probabilities = np.empty(14)
    workspace = np.empty(_CLASS_COUNT)
    losses = np.empty(prediction_offsets[-1])
    accuracy_losses = np.empty(prediction_offsets[-1] if include_accuracy else 0)
    attention = np.zeros((count if use_attention else 0, 8))
    no_derivative = np.empty((8, 0))
    no_logit_derivative = np.empty((14, 0))
    mask = attention_path_mask(paths) if use_attention else np.empty((0, 14))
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
        if use_path_gain and chosen_indices is not None:
            for start in range(0, batch_size, 64):
                stop = min(start + 64, batch_size)
                fill_node_conditionals_batch(beliefs[start:stop], conditionals[:stop-start], fill_conditionals)
                for row in range(start, stop):
                    trial = order[row]
                    _fill_path_choice_gain(beliefs[row], value_indices[trial], conditionals[row-start],
                                           kernels, chosen_indices[trial], gains[row])
        for row in range(batch_size):
            trial = order[row]
            belief = beliefs[row]
            _fill_belief_statistics(belief, value_levels, means, uncertainties)
            _fill_policy_logits(
                means, uncertainties, information[row if use_path_information else 0],
                use_path_information, current_fixations[row],
                policy_distances, policy_tree, descendants, ancestors, same_level,
                side, vertical, node_class, biases, params, logits, value_transform,
                switch_table[same_side_runs[row]],
                gains[row] if use_path_gain else None,
            )
            fixation = int(fixations[trial, step])
            prediction = prediction_offsets[trial] + step
            if prediction_features is not None:
                prediction_features[prediction, :, 0] = means
                prediction_features[prediction, :, 1] = uncertainties
                if use_path_information:
                    prediction_features[prediction, :, 2] = information[row]
                if use_path_gain:
                    prediction_features[prediction, :, 2 + int(use_path_information)] = gains[row]
            if use_attention or prediction_path_features is not None:
                readout_features = path_features(means, uncertainties, paths)
                if prediction_path_features is not None:
                    prediction_path_features[prediction] = readout_features
            if use_attention:
                w, dw, logs, dlogs, emissions, de = _attention_prediction(
                    logits, readout_features, params,
                    attention[row], no_derivative, step == 0, mask, no_logit_derivative)
                losses[prediction] = -logs[fixation - 1]
                attention[row], _ = filter_path_attention(w, dw, logs, dlogs, emissions, de, fixation - 1)
                logits = logs
                if attention_outputs is not None:
                    attention_outputs[0][trial, step] = np.exp(w)
                    attention_outputs[1][trial, step] = np.exp(attention[row])
            else:
                losses[prediction] = _nll_from_logits(logits, fixation - 1)
            if fixation_losses is not None:
                fixation_losses[trial, step] = losses[prediction]
            if include_accuracy:
                accuracy_losses[prediction] = _accuracy_loss_from_logits(
                    logits, fixation - 1, accuracy_tau)
            if outputs is not None:
                if use_attention:
                    probabilities[:] = np.exp(logits)
                else:
                    _probabilities_and_nll(logits, fixation - 1, probabilities)
                fixation_probabilities[trial, step] = probabilities
            observation_kernels = kernels[fixation]
            if fixation_duration_ms is not None:
                observation_kernels = _duration_kernel(
                    observation_kernels, fixation_duration_ms[trial, step], params[_parameter_index.observation_tau_ms])
            _update_all_enumerated(belief, value_indices[trial], observation_kernels, workspace)
            if params[_parameter_index.retention] != 1.0:
                _forget_unfixated(belief, fixation, prior, params[_parameter_index.retention])
            same_side_runs[row] = _advance_same_side_run(
                current_fixations[row], fixation, same_side_runs[row], side)
            current_fixations[row] = fixation
            if outputs is not None:
                _fill_belief_statistics(belief, value_levels, means, uncertainties)
                belief_trajectory[trial, step + 2] = belief
                value_trajectory[trial, step + 2] = means
                uncertainty_trajectory[trial, step + 2] = uncertainties

    if terminal_features is not None and paths is not None:
        for row in range(count):
            _fill_belief_statistics(beliefs[row], value_levels, means, uncertainties)
            terminal_features[order[row]] = path_features(means, uncertainties, paths)
            if use_attention and terminal_attention_logs is not None:
                trial = order[row]
                coefficients = params[_parameter_index.choice_beta_value:_parameter_index.choice_beta_uncertainty + 1]
                if prediction_offsets[trial] == prediction_offsets[trial + 1]:
                    attention[row], _ = attention_readout(terminal_features[trial], coefficients, _choice_indices, 0)
                terminal_attention_logs[trial], _ = attention_choice(
                    terminal_features[trial], coefficients, params[_parameter_index.choice_attention_bias],
                    attention[row], no_derivative, _choice_indices, _parameter_index.choice_attention_bias)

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
    node_class, biases,
):
    """Derive linear bias features through the same logit function used in replay."""
    features = np.zeros((15, 14, len(_bias_parameter_indices)))
    zeros = np.zeros(14)
    params = np.zeros(len(_parameter_names))
    logits = np.empty(14)
    for coefficient, parameter_index in enumerate(_bias_parameter_indices):
        params[parameter_index] = 1.0
        for current in range(15):
            _fill_policy_logits(zeros, zeros, zeros, False, current, distances,
                                tree_distances, descendants, ancestors, same_level,
                                side, vertical, node_class, biases, params,
                                logits, switch_value=1.0)
            features[current, :, coefficient] = logits
        params[parameter_index] = 0.0
    return features


@njit(cache=True)
def _cached_policy_score(
    features, current_fixations, targets, distances, tree_distances,
    descendants, ancestors, same_level, side, vertical,
    node_class, biases, use_path_information, params, bias_jacobian,
    accuracy_lambda, accuracy_tau, switch_values,
    value_transform=(0.0, 1.0),
    use_path_gain=False,
    attention_inputs=None,
):
    """Score cached decision states and differentiate loss in packed policy order."""
    gradient = np.zeros(params.size)
    logits = np.empty(14)
    residual = np.empty(14)
    no_information = np.zeros(14)
    loss = accuracy = 0.0
    trial = 0
    attention = np.empty((0, 8))
    attention_derivative = np.empty((0, 8, params.size))
    mask = np.empty((0, 14))
    if attention_inputs is not None:
        paths, path_cache, offsets, terminal, choice_targets, choice_weight, choice_result = attention_inputs
        attention = np.zeros((terminal.shape[0], 8))
        attention_derivative = np.zeros((terminal.shape[0], 8, params.size))
        mask = attention_path_mask(paths)
    for prediction in range(targets.size):
        means = features[prediction, :, 0]
        entropy = features[prediction, :, 1]
        information = features[prediction, :, 2] if use_path_information else no_information
        gain = features[prediction, :, 2 + int(use_path_information)] if use_path_gain else None
        current = current_fixations[prediction]
        target = targets[prediction]
        _fill_policy_logits(means, entropy, information, use_path_information, current,
                            distances, tree_distances, descendants, ancestors, same_level,
                            side, vertical, node_class, biases, params, logits, value_transform,
                            switch_values[prediction], gain)
        if attention_inputs is not None:
            while prediction >= offsets[trial + 1]:
                trial += 1
            jacobian = np.zeros((14, params.size))
            jacobian[:, _parameter_index.beta_value] = (means - value_transform[0]) * value_transform[1]
            jacobian[:, _parameter_index.beta_uncertainty] = entropy
            for coefficient, parameter_index in enumerate(_bias_parameter_indices):
                jacobian[:, parameter_index] = bias_jacobian[current, :, coefficient]
                if parameter_index == _parameter_index.beta_switch:
                    jacobian[:, parameter_index] *= switch_values[prediction]
            if use_path_information:
                jacobian[:, _parameter_index.beta_path_information] = information
            w, dw, logs, dlogs, emissions, de = _attention_prediction(
                logits, path_cache[prediction], params,
                attention[trial], attention_derivative[trial], prediction == offsets[trial], mask, jacobian)
            loss -= logs[target]
            gradient -= dlogs[target]
            if accuracy_lambda > 0.0:
                point_loss = _accuracy_loss_from_logits(logs, target, accuracy_tau)
                accuracy += point_loss
                competitor = 1 if target == 0 else 0
                for node in range(14):
                    if node != target and logs[node] > logs[competitor]:
                        competitor = node
                slope = accuracy_lambda * point_loss * (1.0 - point_loss) / accuracy_tau
                gradient += slope * (dlogs[competitor] - dlogs[target])
            attention[trial], attention_derivative[trial] = filter_path_attention(
                w, dw, logs, dlogs, emissions, de, target)
            continue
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
            gradient[_parameter_index.beta_value] += error * ((means[node] - value_transform[0]) * value_transform[1])
            gradient[_parameter_index.beta_uncertainty] += error * entropy[node]
            for coefficient, parameter_index in enumerate(_bias_parameter_indices):
                feature = bias_jacobian[current, node, coefficient]
                if parameter_index == _parameter_index.beta_switch:
                    feature *= switch_values[prediction]
                gradient[parameter_index] += error * feature
            if use_path_information:
                gradient[_parameter_index.beta_path_information] += error * information[node]
            if use_path_gain:
                gradient[_parameter_index.beta_path_gain] += error * gain[node]
    if attention_inputs is not None:
        coefficients = params[_parameter_index.choice_beta_value:_parameter_index.choice_beta_uncertainty + 1]
        choice_nll = 0.0
        for trial in range(terminal.shape[0]):
            if offsets[trial] == offsets[trial + 1]:
                attention[trial], attention_derivative[trial] = attention_readout(
                    terminal[trial], coefficients, _choice_indices, params.size)
            logs, derivative = attention_choice(
                terminal[trial], coefficients, params[_parameter_index.choice_attention_bias],
                attention[trial], attention_derivative[trial], _choice_indices, _parameter_index.choice_attention_bias)
            choice_nll -= logs[choice_targets[trial]]
            gradient -= choice_weight * derivative[choice_targets[trial]]
        choice_result[0] = choice_nll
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
    use_attention=False,
    terminal_attention_logs=None,
    fixation_duration_ms=None,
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
    mask = attention_path_mask(paths) if use_attention else np.empty((0, 14))
    no_derivative = np.empty((8, 0))
    no_logit_derivative = np.empty((14, 0))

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
        attention = np.zeros(8)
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
                node_class,
                biases,
                params,
                logits,
                value_transform,
                switch_table[same_side_run],
            )
            if use_attention:
                w, dw, logs, dlogs, emissions, de = _attention_prediction(
                    logits, path_features(means, uncertainties, paths), params,
                    attention, no_derivative, step == 0, mask, no_logit_derivative)
                probabilities[:] = np.exp(logs)
            else:
                _probabilities_and_nll(logits, 0, probabilities)
            fixation_index = _sample_categorical(probabilities)
            fixation = fixation_index + 1
            fixations[trial, step] = fixation
            fixation_probabilities[trial, step] = probabilities
            if use_attention:
                loss -= logs[fixation_index]
                attention, _ = filter_path_attention(w, dw, logs, dlogs, emissions, de, fixation_index)
            else:
                loss -= math.log(max(probabilities[fixation_index], 1e-300))

            observation_kernels = kernels[fixation]
            if fixation_duration_ms is not None:
                observation_kernels = _duration_kernel(
                    observation_kernels, fixation_duration_ms[trial, step], params[_parameter_index.observation_tau_ms])
            for node in range(node_count):
                true_value = int(value_indices[trial, node])
                observation = _sample_categorical(observation_kernels[node, :, true_value])
                observations[trial, step + 1, node] = observation
                _bayesian_update_inplace(belief[node], observation, observation_kernels[node])
            if params[_parameter_index.retention] != 1.0:
                _forget_unfixated(belief, fixation, prior, params[_parameter_index.retention])
            _fill_belief_statistics(belief, value_levels, means, uncertainties)
            belief_trajectory[trial, step + 2] = belief
            value_trajectory[trial, step + 2] = means
            uncertainty_trajectory[trial, step + 2] = uncertainties
            same_side_run = _advance_same_side_run(current_fixation, fixation, same_side_run, side)
            current_fixation = fixation
        if use_attention and terminal_attention_logs is not None:
            features = path_features(means, uncertainties, paths)
            coefficients = params[_parameter_index.choice_beta_value:_parameter_index.choice_beta_uncertainty + 1]
            if max_fixations == 0:
                attention, _ = attention_readout(features, coefficients, _choice_indices, 0)
            terminal_attention_logs[trial], _ = attention_choice(
                features, coefficients, params[_parameter_index.choice_attention_bias],
                attention, no_derivative, _choice_indices, _parameter_index.choice_attention_bias)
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
    node_values: np.ndarray | None = None,
    chosen_path: np.ndarray | None = None,
    attention_log_posterior: np.ndarray | None = None,
) -> np.ndarray:
    """Return base logits, or attention log marginal probabilities.

    With attention, current_fixation=0 starts a trial. Later predictions require
    the previous filtered log posterior (8,), never a smoothed state. Use
    decision.filter_path_attention after observing the fixation, or run_model
    / simulate_model for a complete causal rollout.
    """
    _validate_geometry(geometry)
    probabilities = np.asarray(belief, dtype=np.float64)
    if probabilities.shape != (14, _CLASS_COUNT):
        raise ValueError("belief must have shape (14, 6).")
    current = int(current_fixation)
    if current < 0 or current > 14:
        raise ValueError("current_fixation must be in [0, 14].")
    switch_value = 1.0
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
    packed = _pack_params(config, params)
    gain = None
    if config.path_choice_gain:
        if node_values is None or chosen_path is None:
            raise ValueError("path_choice_gain requires true node_values and chosen_path.")
        validate_information_geometry(geometry.paths)
        chosen = _chosen_path_indices(np.asarray(chosen_path)[None, :], geometry)[0]
        values = _encode_values(np.asarray(node_values)[None, :], config.value_levels)[0]
        conditional = node_path_conditionals(probabilities, geometry.paths)
        kernels = np.empty((15, 14, 6, 6))
        _fill_observation_kernels(geometry.distances, config.confusion, packed, kernels)
        gain = np.empty(14)
        _fill_path_choice_gain(probabilities, values, conditional, kernels, chosen, gain)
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
        np.sign(geometry.coordinates[:, 1]),
        geometry.node_class,
        _pack_biases(config),
        packed,
        logits,
        value_transform,
        switch_value,
        gain,
    )
    if config.path_attention:
        previous = np.zeros(8)
        if current != 0:
            if attention_log_posterior is None:
                raise ValueError("path_attention requires attention_log_posterior after the first fixation.")
            previous = np.asarray(attention_log_posterior, dtype=np.float64)
            if (previous.shape != (8,) or np.any(np.isnan(previous)) or np.any(previous > 0.0)
                    or not np.isclose(np.exp(previous).sum(), 1.0, rtol=0.0, atol=1e-12)):
                raise ValueError("attention_log_posterior must be normalized log probabilities of shape (8,).")
        elif attention_log_posterior is not None:
            raise ValueError("the first fixation initializes attention from center belief, not a previous posterior.")
        _, _, logits, _, _, _ = _attention_prediction(
            logits, path_features(means, uncertainties, geometry.paths), packed,
            previous, np.empty((8, 0)), current == 0,
            attention_path_mask(geometry.paths), np.empty((14, 0)))
    elif attention_log_posterior is not None:
        raise ValueError("attention_log_posterior requires path_attention.")
    return logits


def _chosen_path_indices(chosen_paths, geometry):
    if chosen_paths is None:
        raise ValueError("path_choice_gain or choice_model requires chosen_paths in the input data.")
    matches = np.all(np.asarray(chosen_paths)[:, None, :] == geometry.paths[None, :, :], axis=2)
    if np.any(matches.sum(axis=1) != 1):
        raise ValueError("chosen_paths must match the task's legal paths.")
    return np.ascontiguousarray(matches.argmax(axis=1), dtype=np.int64)


def _prepare_replay(data: CategoricalData, geometry: TaskGeometry, config: CategoricalConfig):
    """Prepare fixed replay inputs once; CategoricalData already validates trial arrays."""
    _validate_geometry(geometry)
    if config.duration_observation and data.fixation_duration_ms is None:
        raise ValueError("duration_observation requires fixation_duration_ms, including for empty trials.")
    arguments = (
        data.value_indices,
        data.fixations,
        geometry.distances,
        geometry.tree_distances,
        geometry.descendants,
        geometry.ancestors,
        geometry.same_level,
        geometry.side,
        np.sign(geometry.coordinates[:, 1]),
        geometry.node_class,
        config.value_levels,
        config.prior,
        config.confusion,
        _pack_biases(config),
        config.path_information,
    )
    fill_information = None
    if config.path_information:
        validate_information_geometry(geometry.paths)
        fill_information, _ = information_batch_kernel()
    schedule = _trial_schedule(data.lengths, data.max_fixations)
    policy_features = _prepare_policy_features(geometry, config)
    switch_table = _switch_feature_table(config, data.max_fixations)
    chosen_indices = None
    fill_conditionals = None
    if config.path_choice_gain:
        validate_information_geometry(geometry.paths)
        chosen_indices = _chosen_path_indices(data.chosen_paths, geometry)
        fill_conditionals, _ = conditionals_batch_kernel()
    gain_inputs = (config.path_choice_gain, chosen_indices, fill_conditionals)
    return arguments, schedule, fill_information, switch_table, policy_features, gain_inputs


def _prepare_score(
    data: CategoricalData, geometry: TaskGeometry, config: CategoricalConfig, *,
    include_accuracy: bool = False, accuracy_tau: float = 0.02,
    prediction_features: np.ndarray | None = None,
    terminal_features: np.ndarray | None = None,
    prediction_path_features: np.ndarray | None = None,
) -> Callable[[CategoricalParams], CategoricalScore]:
    """Bind the time-ordered trial batch scorer once per fit."""
    arguments, schedule, fill_information, switch_table, policy_features, gain_inputs = _prepare_replay(data, geometry, config)
    predictions = int(data.lengths.sum())
    choice_targets = _chosen_path_indices(data.chosen_paths, geometry) if config.choice_model else None
    if config.choice_model and terminal_features is None:
        terminal_features = np.empty((data.trial_count, 8, 2), dtype=np.float64)
    if terminal_features is not None and (
        terminal_features.shape != (data.trial_count, 8, 2)
        or terminal_features.dtype != np.float64
    ):
        raise ValueError("terminal_features must have shape (N, 8, 2) and dtype float64.")
    attention_logs = np.empty((data.trial_count, 8)) if config.path_attention else None

    def score(params: CategoricalParams) -> CategoricalScore:
        nll, accuracy = _replay_trials(
            *arguments, _pack_params(config, params), include_accuracy, accuracy_tau,
            schedule, fill_information, None, switch_table, prediction_features, policy_features, *gain_inputs,
            terminal_features, geometry.paths,
            config.path_attention, None, attention_logs, None, prediction_path_features,
            data.fixation_duration_ms if config.duration_observation else None,
        )
        choice_nll = probabilities = None
        if config.path_attention:
            choice_nll = float(choice_nll_from_logs(attention_logs, choice_targets))
            probabilities = np.exp(attention_logs)
        elif config.choice_model:
            choice_nll, probabilities, _, _ = _choice_statistics(
                terminal_features, choice_targets, (params.choice_beta_value, params.choice_beta_uncertainty))
        return CategoricalScore(
            float(nll), predictions, float(accuracy) if include_accuracy else None,
            choice_nll, data.trial_count if config.choice_model else 0, probabilities)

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
    *,
    include_attention: bool = False,
) -> CategoricalRun:
    """Teacher-force trials; opt-in attention priors/posteriors have shape (N,T,8).

    Padding is NaN. Priors precede the actual fixation; posteriors follow it.
    """
    if include_attention and not config.path_attention:
        raise ValueError("include_attention requires path_attention.")
    arguments, schedule, fill_information, switch_table, policy_features, gain_inputs = _prepare_replay(data, geometry, config)
    states = data.max_fixations + 2
    fixation_probabilities = np.full((data.trial_count, data.max_fixations, 14), np.nan, dtype=np.float64)
    belief_trajectory = np.full((data.trial_count, states, 14, _CLASS_COUNT), np.nan, dtype=np.float64)
    value_trajectory = np.full((data.trial_count, states, 14), np.nan, dtype=np.float64)
    uncertainty_trajectory = np.full((data.trial_count, states, 14), np.nan, dtype=np.float64)
    outputs = (
        fixation_probabilities,
        belief_trajectory,
        value_trajectory,
        uncertainty_trajectory,
    )
    packed = _pack_params(config, params)
    terminal_features = np.empty((data.trial_count, 8, 2)) if config.choice_model else None
    choice_targets = _chosen_path_indices(data.chosen_paths, geometry) if config.choice_model else None
    attention_outputs = (tuple(np.full((data.trial_count, data.max_fixations, 8), np.nan)
                               for _ in range(2)) if include_attention else None)
    fixation_losses = np.zeros((data.trial_count, data.max_fixations))
    attention_logs = np.empty((data.trial_count, 8)) if config.path_attention else None
    loss, _ = _replay_trials(
        *arguments, packed, False, 0.02,
        schedule, fill_information, outputs, switch_table, None, policy_features, *gain_inputs,
        terminal_features, geometry.paths,
        config.path_attention, attention_outputs, attention_logs, fixation_losses,
        None, data.fixation_duration_ms if config.duration_observation else None,
    )
    choice_nll = choice_probabilities = choice_logs = None
    if config.path_attention:
        choice_logs = attention_logs
        choice_probabilities = np.exp(choice_logs)
        choice_nll = float(choice_nll_from_logs(choice_logs, choice_targets))
    elif config.choice_model:
        choice_nll, choice_probabilities, _, choice_logs = _choice_statistics(
            terminal_features, choice_targets, (params.choice_beta_value, params.choice_beta_uncertainty))
    return CategoricalRun(
        score=CategoricalScore(
            float(loss), int(np.sum(data.lengths)), choice_nll=choice_nll,
            choice_count=data.trial_count if config.choice_model else 0,
            choice_probabilities=choice_probabilities),
        fixations=data.fixations.copy(),
        lengths=data.lengths.copy(),
        fixation_probabilities=fixation_probabilities,
        belief_trajectory=belief_trajectory,
        value_trajectory=value_trajectory,
        uncertainty_trajectory=uncertainty_trajectory,
        observations=None,
        terminal_features=terminal_features,
        choice_probabilities=choice_probabilities,
        choice_targets=choice_targets,
        choice_log_probabilities=choice_logs,
        attention_prior=None if attention_outputs is None else attention_outputs[0],
        attention_posterior=None if attention_outputs is None else attention_outputs[1],
        fixation_losses=fixation_losses,
    )


def simulate_model(
    node_values: np.ndarray,
    geometry: TaskGeometry,
    config: CategoricalConfig,
    params: CategoricalParams,
    max_fixations: int,
    seed: int,
    *,
    fixation_duration_ms: np.ndarray | None = None,
) -> CategoricalRun:
    """Simulate exploration; duration observation requires explicit (N,T) times in ms."""
    if config.path_choice_gain:
        raise ValueError("path_choice_gain uses future chosen paths and is unavailable for autonomous simulation.")
    _validate_geometry(geometry)
    values = np.asarray(node_values, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    value_indices = np.ascontiguousarray(_encode_values(values, config.value_levels), dtype=np.int8)
    steps = int(max_fixations)
    if steps < 0:
        raise ValueError("max_fixations must be non-negative.")
    trial_count = value_indices.shape[0]
    fixations = np.empty((trial_count, steps), dtype=np.int64)
    lengths = np.full(trial_count, steps, dtype=np.int64)
    if config.duration_observation and fixation_duration_ms is None:
        raise ValueError("duration_observation simulation requires explicit fixation_duration_ms.")
    if fixation_duration_ms is not None:
        fixation_duration_ms = _validated_durations(fixation_duration_ms, (trial_count, steps), lengths)
    fixation_probabilities = np.empty((trial_count, steps, 14), dtype=np.float64)
    belief_trajectory = np.empty((trial_count, steps + 2, 14, _CLASS_COUNT), dtype=np.float64)
    value_trajectory = np.empty((trial_count, steps + 2, 14), dtype=np.float64)
    uncertainty_trajectory = np.empty((trial_count, steps + 2, 14), dtype=np.float64)
    observations = np.empty((trial_count, steps + 1, 14), dtype=np.int8)
    attention_logs = np.empty((trial_count, 8)) if config.path_attention else None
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
        np.sign(geometry.coordinates[:, 1]),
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
        config.path_attention,
        attention_logs,
        fixation_duration_ms if config.duration_observation else None,
    )
    terminal_features = choice_probabilities = choice_logs = None
    if config.choice_model:
        terminal_features = np.empty((trial_count, 8, 2))
        for trial in range(trial_count):
            terminal_features[trial] = path_features(
                value_trajectory[trial, steps + 1], uncertainty_trajectory[trial, steps + 1], geometry.paths)
        choice_logs = (attention_logs if config.path_attention else choice_log_probabilities(
            terminal_features, (params.choice_beta_value, params.choice_beta_uncertainty)))
        choice_probabilities = np.exp(choice_logs)
    return CategoricalRun(
        score=CategoricalScore(float(loss), trial_count * steps, choice_probabilities=choice_probabilities),
        fixations=fixations,
        lengths=lengths,
        fixation_probabilities=fixation_probabilities,
        belief_trajectory=belief_trajectory,
        value_trajectory=value_trajectory,
        uncertainty_trajectory=uncertainty_trajectory,
        observations=config.value_levels[observations],
        terminal_features=terminal_features,
        choice_probabilities=choice_probabilities,
        choice_log_probabilities=choice_logs,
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
