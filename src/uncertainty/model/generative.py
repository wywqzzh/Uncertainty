"""Descriptive model mathematics, observed replay, and simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numba import njit

from uncertainty.task import TaskGeometry, TrialBatch, prepare_trials, validate_batch


@dataclass(frozen=True)
class ModelConfig:
    """Model structure and fixed numerical settings supplied by configuration."""

    prior_mean: float
    prior_std: float
    sigma_max_cap: float
    policy: Literal["direct", "lookahead"]
    lookahead_objective: Literal["expected_value", "sigma_confidence"] | None
    forgetting: bool
    enabled_biases: tuple[str, ...]

    def __post_init__(self) -> None:
        if not np.isfinite(self.prior_mean):
            raise ValueError("prior_mean must be finite.")
        if not np.isfinite(self.prior_std) or self.prior_std <= 0.0:
            raise ValueError("prior_std must be finite and positive.")
        if not np.isfinite(self.sigma_max_cap) or self.sigma_max_cap <= 0.0:
            raise ValueError("sigma_max_cap must be finite and positive.")
        if self.policy not in {"direct", "lookahead"}:
            raise ValueError("policy must be 'direct' or 'lookahead'.")
        if self.policy == "direct" and self.lookahead_objective is not None:
            raise ValueError("direct policy cannot define a lookahead objective.")
        if self.policy == "lookahead" and self.lookahead_objective not in {
            "expected_value", "sigma_confidence"
        }:
            raise ValueError("lookahead policy requires a valid lookahead objective.")
        order = ("distance", "side", "switch", "class", "tree")
        invalid = set(self.enabled_biases).difference(order)
        if invalid:
            raise ValueError(f"invalid enabled_biases: {sorted(invalid)}.")
        canonical = tuple(name for name in order if name in self.enabled_biases)
        object.__setattr__(self, "enabled_biases", canonical)


@dataclass(frozen=True)
class ExplorationParams:
    sigma_min: float
    sigma_max: float
    gamma: float
    retention: float | None
    beta_value: float | None
    beta_uncertainty: float | None
    beta_lookahead: float | None
    beta_path_value: float | None
    beta_path_uncertainty: float | None
    beta_distance: float | None
    beta_side: float | None
    beta_switch: float | None
    beta_class: tuple[float, float, float] | None
    beta_tree: float | None


@dataclass(frozen=True)
class StoppingParams:
    threshold: float
    sensitivity: float


@dataclass(frozen=True)
class ChoiceParams:
    beta_value: float
    beta_uncertainty: float
    beta_side: float | None


@dataclass(frozen=True)
class ModelParams:
    exploration: ExplorationParams
    stopping: StoppingParams | None
    choice: ChoiceParams | None


@dataclass(frozen=True)
class ModelScore:
    exploration_nll: float
    stopping_nll: float | None
    choice_nll: float | None

    @property
    def total_nll(self) -> float:
        return float(
            self.exploration_nll
            + (0.0 if self.stopping_nll is None else self.stopping_nll)
            + (0.0 if self.choice_nll is None else self.choice_nll)
        )


@dataclass(frozen=True)
class ModelRun:
    score: ModelScore
    fixations: np.ndarray
    lengths: np.ndarray
    chosen_paths: np.ndarray
    optimal_paths: np.ndarray
    chosen_values: np.ndarray
    fixation_probabilities: np.ndarray
    mu_trajectory: np.ndarray
    sigma_trajectory: np.ndarray
    path_mu_trajectory: np.ndarray
    path_sigma_trajectory: np.ndarray
    decision_certainty: np.ndarray
    stopping_probabilities: np.ndarray | None
    choice_probabilities: np.ndarray | None
    forced_stop: np.ndarray | None


def _finite_optional(name: str, value: float | None) -> None:
    if value is not None and not np.isfinite(value):
        raise ValueError(f"{name} must be finite when provided.")


def validate_parameters(config: ModelConfig, params: ModelParams) -> None:
    """Reject missing and inactive parameters before entering compiled code."""
    p = params.exploration
    if not np.isfinite(p.sigma_min) or p.sigma_min <= 0.0:
        raise ValueError("sigma_min must be finite and positive.")
    if not np.isfinite(p.sigma_max) or p.sigma_max < p.sigma_min:
        raise ValueError("sigma_max must be finite and at least sigma_min.")
    if p.sigma_max > config.sigma_max_cap:
        raise ValueError("sigma_max exceeds sigma_max_cap.")
    if not np.isfinite(p.gamma) or p.gamma < 0.0:
        raise ValueError("gamma must be finite and non-negative.")
    for name in (
        "retention", "beta_value", "beta_uncertainty", "beta_lookahead",
        "beta_path_value", "beta_path_uncertainty", "beta_distance",
        "beta_side", "beta_switch", "beta_tree",
    ):
        _finite_optional(name, getattr(p, name))
    if p.beta_class is not None and (
        len(p.beta_class) != 3 or not np.all(np.isfinite(np.asarray(p.beta_class)))
    ):
        raise ValueError("beta_class must contain three finite values.")

    expected: dict[str, bool] = {
        "retention": config.forgetting,
        "beta_value": config.policy == "direct",
        "beta_uncertainty": config.policy == "direct",
        "beta_lookahead": config.policy == "lookahead",
        "beta_path_value": config.lookahead_objective == "sigma_confidence",
        "beta_path_uncertainty": config.lookahead_objective == "sigma_confidence",
        "beta_distance": "distance" in config.enabled_biases,
        "beta_side": "side" in config.enabled_biases,
        "beta_switch": "switch" in config.enabled_biases,
        "beta_class": "class" in config.enabled_biases,
        "beta_tree": "tree" in config.enabled_biases,
    }
    for name, required in expected.items():
        present = getattr(p, name) is not None
        if required != present:
            state = "required" if required else "inactive"
            raise ValueError(f"{name} is {state} for this model configuration.")
    if p.retention is not None and not 0.0 <= p.retention <= 1.0:
        raise ValueError("retention must be in [0, 1].")

    if params.stopping is not None:
        values = (params.stopping.threshold, params.stopping.sensitivity)
        if not np.all(np.isfinite(values)) or params.stopping.sensitivity <= 0.0:
            raise ValueError("stopping parameters must be finite and sensitivity positive.")
    if params.choice is not None:
        values = (params.choice.beta_value, params.choice.beta_uncertainty)
        if not np.all(np.isfinite(values)) or params.choice.beta_value < 0.0:
            raise ValueError("choice parameters are invalid.")
        _finite_optional("choice beta_side", params.choice.beta_side)


def _pack_config(config: ModelConfig) -> np.ndarray:
    policy_code = 0 if config.policy == "direct" else 1
    objective_code = 0 if config.lookahead_objective == "expected_value" else 1
    return np.asarray(
        [
            policy_code,
            objective_code,
            int(config.forgetting),
            int("distance" in config.enabled_biases),
            int("side" in config.enabled_biases),
            int("switch" in config.enabled_biases),
            int("class" in config.enabled_biases),
            int("tree" in config.enabled_biases),
        ],
        dtype=np.int8,
    )


def _pack_params(config: ModelConfig, params: ModelParams) -> np.ndarray:
    validate_parameters(config, params)
    p = params.exploration
    classes = (0.0, 0.0, 0.0) if p.beta_class is None else p.beta_class
    return np.asarray(
        [
            config.prior_mean, config.prior_std, p.sigma_min, p.sigma_max, p.gamma,
            1.0 if p.retention is None else p.retention,
            0.0 if p.beta_value is None else p.beta_value,
            0.0 if p.beta_uncertainty is None else p.beta_uncertainty,
            0.0 if p.beta_lookahead is None else p.beta_lookahead,
            0.0 if p.beta_path_value is None else p.beta_path_value,
            0.0 if p.beta_path_uncertainty is None else p.beta_path_uncertainty,
            0.0 if p.beta_distance is None else p.beta_distance,
            0.0 if p.beta_side is None else p.beta_side,
            0.0 if p.beta_switch is None else p.beta_switch,
            classes[0], classes[1], classes[2],
            0.0 if p.beta_tree is None else p.beta_tree,
        ],
        dtype=np.float64,
    )


@njit(cache=True)
def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


@njit(cache=True)
def _fill_noise_matrix(
    distances: np.ndarray,
    sigma_min: float,
    sigma_max: float,
    gamma: float,
    output: np.ndarray,
) -> None:
    dmax = float(np.max(distances))
    for source in range(distances.shape[0]):
        for node_index in range(output.shape[1]):
            ratio = distances[source, node_index + 1] / dmax
            sigma_obs = sigma_min + (sigma_max - sigma_min) * ratio ** gamma
            output[source, node_index] = max(sigma_obs * sigma_obs, 1e-16)


@njit(cache=True, inline="always")
def _update_belief(
    mu: np.ndarray,
    sigma: np.ndarray,
    node_values: np.ndarray,
    noise_variance: np.ndarray,
) -> None:
    for node_index in range(mu.shape[0]):
        prior_variance = sigma[node_index] * sigma[node_index]
        obs_variance = noise_variance[node_index]
        posterior_variance = 1.0 / (1.0 / prior_variance + 1.0 / obs_variance)
        mu[node_index] = posterior_variance * (
            mu[node_index] / prior_variance + node_values[node_index] / obs_variance
        )
        sigma[node_index] = math.sqrt(posterior_variance)


@njit(cache=True, inline="always")
def _forget_belief(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation: int,
    prior_mean: float,
    prior_std: float,
    retention: float,
) -> None:
    if retention >= 1.0:
        return
    prior_precision = 1.0 / (prior_std * prior_std)
    prior_information = prior_mean * prior_precision
    fixated_index = fixation - 1
    for node_index in range(mu.shape[0]):
        if node_index == fixated_index:
            continue
        if retention <= 0.0:
            mu[node_index] = prior_mean
            sigma[node_index] = prior_std
            continue
        precision = 1.0 / (sigma[node_index] * sigma[node_index])
        information = mu[node_index] * precision
        new_precision = prior_precision + retention * (precision - prior_precision)
        new_information = prior_information + retention * (information - prior_information)
        mu[node_index] = new_information / new_precision
        sigma[node_index] = math.sqrt(1.0 / new_precision)


@njit(cache=True)
def _path_statistics(
    mu: np.ndarray,
    sigma: np.ndarray,
    paths: np.ndarray,
    path_mu: np.ndarray,
    path_sigma: np.ndarray,
) -> None:
    for path_index in range(paths.shape[0]):
        total_mu = 0.0
        total_variance = 0.0
        for position in range(paths.shape[1]):
            node_index = paths[path_index, position]
            total_mu += mu[node_index]
            total_variance += sigma[node_index] * sigma[node_index]
        path_mu[path_index] = total_mu
        path_sigma[path_index] = math.sqrt(max(total_variance, 1e-16))


@njit(cache=True)
def _decision_certainty(path_mu: np.ndarray, path_sigma: np.ndarray) -> float:
    order = np.argsort(path_mu)
    best = order[-1]
    second = order[-2]
    return (path_mu[best] - path_mu[second]) / math.sqrt(
        path_sigma[best] * path_sigma[best]
        + path_sigma[second] * path_sigma[second]
        + 1e-8
    )


@njit(cache=True)
def _margin_confidence(
    mu: np.ndarray,
    sigma_variance: np.ndarray,
    paths: np.ndarray,
    beta_value: float,
    beta_uncertainty: float,
    scores: np.ndarray,
) -> float:
    max_score = -1e300
    for path_index in range(paths.shape[0]):
        path_mu = 0.0
        path_variance = 0.0
        for position in range(paths.shape[1]):
            node_index = paths[path_index, position]
            path_mu += mu[node_index]
            path_variance += sigma_variance[node_index]
        score = beta_value * path_mu - beta_uncertainty * math.sqrt(max(path_variance, 1e-16))
        scores[path_index] = score
        max_score = max(max_score, score)
    total = 0.0
    for score in scores:
        total += math.exp(score - max_score)
    return 1.0 / total


@njit(cache=True)
def _fill_expected_value_advantages(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise: np.ndarray,
    paths: np.ndarray,
    path_mask: np.ndarray,
    prior_mean: float,
    prior_std: float,
    retention: float,
    use_forgetting: bool,
    output: np.ndarray,
    forgotten_mu: np.ndarray,
    forgotten_path_mu: np.ndarray,
) -> None:
    path_count = paths.shape[0]
    node_count = mu.shape[0]
    current_best = -1e300
    for path_index in range(path_count):
        value = 0.0
        for position in range(paths.shape[1]):
            value += mu[paths[path_index, position]]
        current_best = max(current_best, value)

    if use_forgetting and retention < 1.0:
        prior_precision = 1.0 / (prior_std * prior_std)
        prior_information = prior_mean * prior_precision
        for node_index in range(node_count):
            if retention <= 0.0:
                forgotten_mu[node_index] = prior_mean
            else:
                precision = 1.0 / max(sigma[node_index] * sigma[node_index], 1e-16)
                information = mu[node_index] * precision
                new_precision = prior_precision + retention * (precision - prior_precision)
                new_information = prior_information + retention * (information - prior_information)
                forgotten_mu[node_index] = new_information / new_precision
    else:
        forgotten_mu[:] = mu

    for path_index in range(path_count):
        value = 0.0
        for position in range(paths.shape[1]):
            value += forgotten_mu[paths[path_index, position]]
        forgotten_path_mu[path_index] = value

    for candidate_index in range(node_count):
        prior_variance = max(sigma[candidate_index] * sigma[candidate_index], 1e-16)
        obs_variance = max(noise[candidate_index + 1, candidate_index], 1e-16)
        posterior_variance = 1.0 / (1.0 / prior_variance + 1.0 / obs_variance)
        posterior_mean_std = math.sqrt(max(prior_variance - posterior_variance, 0.0))
        containing = -1e300
        excluding = -1e300
        delta = mu[candidate_index] - forgotten_mu[candidate_index]
        for path_index in range(path_count):
            if path_mask[path_index, candidate_index + 1]:
                containing = max(containing, forgotten_path_mu[path_index] + delta)
            else:
                excluding = max(excluding, forgotten_path_mu[path_index])
        if posterior_mean_std <= 1e-12:
            q_value = max(excluding, containing)
        else:
            z = (containing - excluding) / posterior_mean_std
            cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            q_value = excluding + (containing - excluding) * cdf + posterior_mean_std * pdf
        output[candidate_index] = q_value - current_best


@njit(cache=True)
def _fill_sigma_confidence_advantages(
    mu: np.ndarray,
    sigma: np.ndarray,
    noise: np.ndarray,
    paths: np.ndarray,
    prior_mean: float,
    prior_std: float,
    retention: float,
    use_forgetting: bool,
    beta_value: float,
    beta_uncertainty: float,
    output: np.ndarray,
    original_variance: np.ndarray,
    temporary_mu: np.ndarray,
    temporary_variance: np.ndarray,
    path_scores: np.ndarray,
) -> None:
    node_count = mu.shape[0]
    for node_index in range(node_count):
        original_variance[node_index] = sigma[node_index] * sigma[node_index]
    baseline = _margin_confidence(
        mu, original_variance, paths, beta_value, beta_uncertainty, path_scores
    )
    prior_precision = 1.0 / (prior_std * prior_std)
    prior_information = prior_mean * prior_precision
    for candidate_index in range(node_count):
        for node_index in range(node_count):
            if node_index == candidate_index or not use_forgetting or retention >= 1.0:
                temporary_mu[node_index] = mu[node_index]
                temporary_variance[node_index] = max(original_variance[node_index], 1e-16)
            elif retention <= 0.0:
                temporary_mu[node_index] = prior_mean
                temporary_variance[node_index] = prior_std * prior_std
            else:
                precision = 1.0 / max(original_variance[node_index], 1e-16)
                information = mu[node_index] * precision
                new_precision = prior_precision + retention * (precision - prior_precision)
                new_information = prior_information + retention * (information - prior_information)
                temporary_mu[node_index] = new_information / new_precision
                temporary_variance[node_index] = 1.0 / new_precision
        prior_variance = max(original_variance[candidate_index], 1e-16)
        obs_variance = max(noise[candidate_index + 1, candidate_index], 1e-16)
        temporary_variance[candidate_index] = 1.0 / (
            1.0 / prior_variance + 1.0 / obs_variance
        )
        temporary_mu[candidate_index] = mu[candidate_index]
        output[candidate_index] = (
            _margin_confidence(
                temporary_mu, temporary_variance, paths, beta_value,
                beta_uncertainty, path_scores,
            )
            - baseline
        )


@njit(cache=True, inline="always")
def _fill_policy_logits(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    side: np.ndarray,
    node_class: np.ndarray,
    paths: np.ndarray,
    path_mask: np.ndarray,
    noise: np.ndarray,
    policy_code: int,
    objective_code: int,
    use_forgetting: bool,
    use_distance: bool,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
    use_tree: bool,
    params: np.ndarray,
    logits: np.ndarray,
    advantages: np.ndarray,
    workspace_node_a: np.ndarray,
    workspace_node_b: np.ndarray,
    workspace_node_c: np.ndarray,
    workspace_path: np.ndarray,
) -> None:
    # params: prior mean/std, noise min/max/gamma, retention, policy weights, biases.
    if policy_code == 1:
        if objective_code == 0:
            _fill_expected_value_advantages(
                mu, sigma, noise, paths, path_mask, params[0], params[1], params[5],
                use_forgetting, advantages, workspace_node_a, workspace_path,
            )
        else:
            _fill_sigma_confidence_advantages(
                mu, sigma, noise, paths, params[0], params[1], params[5],
                use_forgetting, params[9], params[10], advantages,
                workspace_node_a, workspace_node_b, workspace_node_c, workspace_path,
            )

    class_mean = (2.0 * params[14] + 4.0 * params[15] + 4.0 * params[16]) / 14.0

    current_side = side[current_fixation] if current_fixation != 0 else 0.0
    for node_index in range(mu.shape[0]):
        node = node_index + 1
        if policy_code == 0:
            value = params[6] * mu[node_index] + params[7] * sigma[node_index]
        else:
            value = params[8] * advantages[node_index]
        if use_distance:
            value -= params[11] * distances[current_fixation, node]
        if use_side:
            value += params[12] * (side[node] - 0.5)
        if use_switch and current_fixation != 0:
            value += params[13] * (0.5 if side[node] != current_side else -0.5)
        if use_class:
            cls = node_class[node]
            if cls == 0:
                value += params[14]
            elif cls == 1:
                value += params[15]
            elif cls == 2:
                value += params[16]
            value -= class_mean
        if use_tree:
            value += params[17] * tree_distances[current_fixation, node]
        logits[node_index] = value


@njit(cache=True, inline="always")
def _softmax_and_nll(logits: np.ndarray, target: int, probabilities: np.ndarray) -> float:
    maximum = float(np.max(logits))
    total = 0.0
    for index in range(logits.shape[0]):
        probabilities[index] = math.exp(logits[index] - maximum)
        total += probabilities[index]
    for index in range(logits.shape[0]):
        probabilities[index] /= total
    return math.log(total) + maximum - logits[target]


@njit(cache=True, inline="always")
def _nll_from_logits(logits: np.ndarray, target: int) -> float:
    maximum = logits[0]
    for index in range(1, logits.shape[0]):
        maximum = max(maximum, logits[index])
    total = 0.0
    for index in range(logits.shape[0]):
        total += math.exp(logits[index] - maximum)
    return math.log(total) + maximum - logits[target]


@njit(cache=True)
def _score_trials(
    node_values: np.ndarray,
    fixations: np.ndarray,
    lengths: np.ndarray,
    chosen_indices: np.ndarray,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    paths: np.ndarray,
    path_mask: np.ndarray,
    side: np.ndarray,
    node_class: np.ndarray,
    config: np.ndarray,
    params: np.ndarray,
    stopping: np.ndarray,
    choice: np.ndarray,
) -> np.ndarray:
    node_count = node_values.shape[1]
    path_count = paths.shape[0]
    noise = np.empty((node_count + 1, node_count), dtype=np.float64)
    _fill_noise_matrix(distances, params[2], params[3], params[4], noise)
    policy_code = int(config[0])
    objective_code = int(config[1])
    use_forgetting = config[2] == 1
    use_distance = config[3] == 1
    use_side = config[4] == 1
    use_switch = config[5] == 1
    use_class = config[6] == 1
    use_tree = config[7] == 1
    has_stopping = stopping.shape[0] == 2
    has_choice = choice.shape[0] >= 2
    losses = np.zeros(3, dtype=np.float64)

    mu = np.empty(node_count, dtype=np.float64)
    sigma = np.empty(node_count, dtype=np.float64)
    path_mu = np.empty(path_count, dtype=np.float64)
    path_sigma = np.empty(path_count, dtype=np.float64)
    logits = np.empty(node_count, dtype=np.float64)
    advantages = np.empty(node_count, dtype=np.float64)
    workspace_node_a = np.empty(node_count, dtype=np.float64)
    workspace_node_b = np.empty(node_count, dtype=np.float64)
    workspace_node_c = np.empty(node_count, dtype=np.float64)
    workspace_path = np.empty(path_count, dtype=np.float64)
    path_logits = np.empty(path_count, dtype=np.float64)

    for trial_index in range(node_values.shape[0]):
        mu[:] = params[0]
        sigma[:] = params[1]
        _update_belief(mu, sigma, node_values[trial_index], noise[0])
        if has_stopping:
            _path_statistics(mu, sigma, paths, path_mu, path_sigma)
            certainty = _decision_certainty(path_mu, path_sigma)
            stop_prob = _sigmoid(stopping[1] * (certainty - stopping[0]))
            stop_prob = min(max(stop_prob, 1e-12), 1.0 - 1e-12)
            label = 1.0 if lengths[trial_index] == 0 else 0.0
            losses[1] -= label * math.log(stop_prob) + (1.0 - label) * math.log1p(-stop_prob)

        current_fixation = 0
        for step in range(lengths[trial_index]):
            _fill_policy_logits(
                mu, sigma, current_fixation, distances, tree_distances,
                side, node_class, paths, path_mask, noise,
                policy_code, objective_code, use_forgetting, use_distance,
                use_side, use_switch, use_class, use_tree, params,
                logits, advantages, workspace_node_a, workspace_node_b,
                workspace_node_c, workspace_path,
            )
            fixation = fixations[trial_index, step]
            losses[0] += _nll_from_logits(logits, fixation - 1)
            _update_belief(mu, sigma, node_values[trial_index], noise[fixation])
            if use_forgetting:
                _forget_belief(mu, sigma, fixation, params[0], params[1], params[5])
            if has_stopping:
                _path_statistics(mu, sigma, paths, path_mu, path_sigma)
                certainty = _decision_certainty(path_mu, path_sigma)
                stop_prob = _sigmoid(stopping[1] * (certainty - stopping[0]))
                stop_prob = min(max(stop_prob, 1e-12), 1.0 - 1e-12)
                label = 1.0 if step + 1 == lengths[trial_index] else 0.0
                losses[1] -= label * math.log(stop_prob) + (1.0 - label) * math.log1p(-stop_prob)
            current_fixation = fixation

        if has_choice:
            if not has_stopping:
                _path_statistics(mu, sigma, paths, path_mu, path_sigma)
            maximum = -1e300
            for path_index in range(path_count):
                value = choice[0] * path_mu[path_index] + choice[1] * path_sigma[path_index]
                if choice[3] == 1.0:
                    value += choice[2] * (side[paths[path_index, 0] + 1] - 0.5)
                path_logits[path_index] = value
                maximum = max(maximum, value)
            total = 0.0
            for path_index in range(path_count):
                total += math.exp(path_logits[path_index] - maximum)
            losses[2] += math.log(total) + maximum - path_logits[chosen_indices[trial_index]]
    return losses


@njit(cache=True)
def _score_direct_exploration(
    node_values: np.ndarray,
    fixations: np.ndarray,
    lengths: np.ndarray,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    side: np.ndarray,
    node_class: np.ndarray,
    params: np.ndarray,
    use_forgetting: bool,
    use_distance: bool,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
    use_tree: bool,
) -> float:
    node_count = node_values.shape[1]
    noise = np.empty((node_count + 1, node_count), dtype=np.float64)
    _fill_noise_matrix(distances, params[2], params[3], params[4], noise)

    mu = np.empty(node_count, dtype=np.float64)
    sigma = np.empty(node_count, dtype=np.float64)
    logits = np.empty(node_count, dtype=np.float64)
    class_mean = (2.0 * params[14] + 4.0 * params[15] + 4.0 * params[16]) / 14.0
    loss = 0.0
    for trial_index in range(node_values.shape[0]):
        mu[:] = params[0]
        sigma[:] = params[1]
        _update_belief(mu, sigma, node_values[trial_index], noise[0])
        current_fixation = 0
        for step in range(lengths[trial_index]):
            current_side = side[current_fixation] if current_fixation != 0 else 0.0
            for node_index in range(node_count):
                node = node_index + 1
                value = params[6] * mu[node_index] + params[7] * sigma[node_index]
                if use_distance:
                    value -= params[11] * distances[current_fixation, node]
                if use_side:
                    value += params[12] * (side[node] - 0.5)
                if use_switch and current_fixation != 0:
                    value += params[13] * (0.5 if side[node] != current_side else -0.5)
                if use_class:
                    cls = node_class[node]
                    if cls == 0:
                        value += params[14]
                    elif cls == 1:
                        value += params[15]
                    elif cls == 2:
                        value += params[16]
                    value -= class_mean
                if use_tree:
                    value += params[17] * tree_distances[current_fixation, node]
                logits[node_index] = value
            fixation = fixations[trial_index, step]
            loss += _nll_from_logits(logits, fixation - 1)
            _update_belief(mu, sigma, node_values[trial_index], noise[fixation])
            if use_forgetting:
                _forget_belief(mu, sigma, fixation, params[0], params[1], params[5])
            current_fixation = fixation
    return loss


@njit(cache=True)
def _score_lookahead_exploration(
    node_values: np.ndarray,
    fixations: np.ndarray,
    lengths: np.ndarray,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    paths: np.ndarray,
    path_mask: np.ndarray,
    side: np.ndarray,
    node_class: np.ndarray,
    params: np.ndarray,
    objective_code: int,
    use_forgetting: bool,
    use_distance: bool,
    use_side: bool,
    use_switch: bool,
    use_class: bool,
    use_tree: bool,
) -> float:
    node_count = node_values.shape[1]
    noise = np.empty((node_count + 1, node_count), dtype=np.float64)
    _fill_noise_matrix(distances, params[2], params[3], params[4], noise)

    mu = np.empty(node_count, dtype=np.float64)
    sigma = np.empty(node_count, dtype=np.float64)
    logits = np.empty(node_count, dtype=np.float64)
    advantages = np.empty(node_count, dtype=np.float64)
    workspace_node_a = np.empty(node_count, dtype=np.float64)
    workspace_node_b = np.empty(node_count, dtype=np.float64)
    workspace_node_c = np.empty(node_count, dtype=np.float64)
    workspace_path = np.empty(paths.shape[0], dtype=np.float64)
    loss = 0.0
    for trial_index in range(node_values.shape[0]):
        mu[:] = params[0]
        sigma[:] = params[1]
        _update_belief(mu, sigma, node_values[trial_index], noise[0])
        current_fixation = 0
        for step in range(lengths[trial_index]):
            _fill_policy_logits(
                mu, sigma, current_fixation, distances, tree_distances,
                side, node_class, paths, path_mask, noise,
                1, objective_code, use_forgetting, use_distance, use_side,
                use_switch, use_class, use_tree, params, logits, advantages,
                workspace_node_a, workspace_node_b, workspace_node_c, workspace_path,
            )
            fixation = fixations[trial_index, step]
            loss += _nll_from_logits(logits, fixation - 1)
            _update_belief(mu, sigma, node_values[trial_index], noise[fixation])
            if use_forgetting:
                _forget_belief(mu, sigma, fixation, params[0], params[1], params[5])
            current_fixation = fixation
    return loss


@njit(cache=True)
def _run_trials(
    node_values: np.ndarray,
    fixations: np.ndarray,
    lengths: np.ndarray,
    chosen_indices: np.ndarray,
    distances: np.ndarray,
    tree_distances: np.ndarray,
    paths: np.ndarray,
    path_mask: np.ndarray,
    side: np.ndarray,
    node_class: np.ndarray,
    config: np.ndarray,
    params: np.ndarray,
    stopping: np.ndarray,
    choice: np.ndarray,
    fixation_probabilities: np.ndarray,
    mu_trajectory: np.ndarray,
    sigma_trajectory: np.ndarray,
    path_mu_trajectory: np.ndarray,
    path_sigma_trajectory: np.ndarray,
    certainty_trajectory: np.ndarray,
    stopping_probabilities: np.ndarray,
    choice_probabilities: np.ndarray,
) -> np.ndarray:
    node_count = node_values.shape[1]
    path_count = paths.shape[0]
    noise = np.empty((node_count + 1, node_count), dtype=np.float64)
    _fill_noise_matrix(distances, params[2], params[3], params[4], noise)
    policy_code = int(config[0])
    objective_code = int(config[1])
    use_forgetting = config[2] == 1
    use_distance = config[3] == 1
    use_side = config[4] == 1
    use_switch = config[5] == 1
    use_class = config[6] == 1
    use_tree = config[7] == 1
    has_stopping = stopping.shape[0] == 2
    has_choice = choice.shape[0] >= 2
    losses = np.zeros(3, dtype=np.float64)

    mu = np.empty(node_count, dtype=np.float64)
    sigma = np.empty(node_count, dtype=np.float64)
    path_mu = np.empty(path_count, dtype=np.float64)
    path_sigma = np.empty(path_count, dtype=np.float64)
    logits = np.empty(node_count, dtype=np.float64)
    probabilities = np.empty(node_count, dtype=np.float64)
    advantages = np.empty(node_count, dtype=np.float64)
    workspace_node_a = np.empty(node_count, dtype=np.float64)
    workspace_node_b = np.empty(node_count, dtype=np.float64)
    workspace_node_c = np.empty(node_count, dtype=np.float64)
    workspace_path = np.empty(path_count, dtype=np.float64)
    path_logits = np.empty(path_count, dtype=np.float64)
    for trial_index in range(node_values.shape[0]):
        mu[:] = params[0]
        sigma[:] = params[1]
        _update_belief(mu, sigma, node_values[trial_index], noise[0])
        _path_statistics(mu, sigma, paths, path_mu, path_sigma)
        certainty = _decision_certainty(path_mu, path_sigma)
        mu_trajectory[trial_index, 0] = mu
        sigma_trajectory[trial_index, 0] = sigma
        path_mu_trajectory[trial_index, 0] = path_mu
        path_sigma_trajectory[trial_index, 0] = path_sigma
        certainty_trajectory[trial_index, 0] = certainty
        if has_stopping:
            stop_prob = _sigmoid(stopping[1] * (certainty - stopping[0]))
            stop_prob = min(max(stop_prob, 1e-12), 1.0 - 1e-12)
            label = 1.0 if lengths[trial_index] == 0 else 0.0
            losses[1] -= label * math.log(stop_prob) + (1.0 - label) * math.log1p(-stop_prob)
            stopping_probabilities[trial_index, 0] = stop_prob

        current_fixation = 0
        for step in range(lengths[trial_index]):
            _fill_policy_logits(
                mu, sigma, current_fixation, distances, tree_distances,
                side, node_class, paths, path_mask, noise,
                policy_code, objective_code, use_forgetting, use_distance,
                use_side, use_switch, use_class, use_tree, params,
                logits, advantages, workspace_node_a, workspace_node_b,
                workspace_node_c, workspace_path,
            )
            fixation = fixations[trial_index, step]
            losses[0] += _softmax_and_nll(logits, fixation - 1, probabilities)
            fixation_probabilities[trial_index, step] = probabilities

            _update_belief(mu, sigma, node_values[trial_index], noise[fixation])
            if use_forgetting:
                _forget_belief(mu, sigma, fixation, params[0], params[1], params[5])
            _path_statistics(mu, sigma, paths, path_mu, path_sigma)
            certainty = _decision_certainty(path_mu, path_sigma)
            mu_trajectory[trial_index, step + 1] = mu
            sigma_trajectory[trial_index, step + 1] = sigma
            path_mu_trajectory[trial_index, step + 1] = path_mu
            path_sigma_trajectory[trial_index, step + 1] = path_sigma
            certainty_trajectory[trial_index, step + 1] = certainty
            if has_stopping:
                stop_prob = _sigmoid(stopping[1] * (certainty - stopping[0]))
                stop_prob = min(max(stop_prob, 1e-12), 1.0 - 1e-12)
                label = 1.0 if step + 1 == lengths[trial_index] else 0.0
                losses[1] -= label * math.log(stop_prob) + (1.0 - label) * math.log1p(-stop_prob)
                stopping_probabilities[trial_index, step + 1] = stop_prob
            current_fixation = fixation

        if has_choice:
            max_logit = -1e300
            for path_index in range(path_count):
                value = choice[0] * path_mu[path_index] + choice[1] * path_sigma[path_index]
                if choice[3] == 1.0:
                    value += choice[2] * (side[paths[path_index, 0] + 1] - 0.5)
                path_logits[path_index] = value
                max_logit = max(max_logit, value)
            total = 0.0
            for path_index in range(path_count):
                total += math.exp(path_logits[path_index] - max_logit)
            losses[2] += math.log(total) + max_logit - path_logits[chosen_indices[trial_index]]
            for path_index in range(path_count):
                choice_probabilities[trial_index, path_index] = (
                    math.exp(path_logits[path_index] - max_logit) / total
                )
    return losses


def _chosen_indices(batch: TrialBatch, geometry: TaskGeometry) -> np.ndarray:
    lookup = {tuple(int(node) for node in path): index for index, path in enumerate(geometry.paths)}
    return np.asarray(
        [lookup[tuple(int(node) for node in path)] for path in batch.chosen_paths],
        dtype=np.int64,
    )


def _stage_arrays(params: ModelParams) -> tuple[np.ndarray, np.ndarray]:
    stopping = (
        np.empty(0, dtype=np.float64)
        if params.stopping is None
        else np.asarray([params.stopping.threshold, params.stopping.sensitivity], dtype=np.float64)
    )
    choice = (
        np.empty(0, dtype=np.float64)
        if params.choice is None
        else np.asarray(
            [
                params.choice.beta_value,
                params.choice.beta_uncertainty,
                0.0 if params.choice.beta_side is None else params.choice.beta_side,
                0.0 if params.choice.beta_side is None else 1.0,
            ],
            dtype=np.float64,
        )
    )
    return stopping, choice


def _run(
    batch: TrialBatch,
    geometry: TaskGeometry,
    config: ModelConfig,
    params: ModelParams,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    packed_config = _pack_config(config)
    packed_params = _pack_params(config, params)
    path_indices = np.ascontiguousarray(geometry.paths - 1, dtype=np.int64)
    stopping, choice = _stage_arrays(params)
    n, t = batch.fixations.shape
    p = geometry.path_count
    fix_prob = np.full((n, t, geometry.node_count), np.nan, dtype=np.float64)
    mu = np.full((n, t + 1, geometry.node_count), np.nan, dtype=np.float64)
    sigma = np.full_like(mu, np.nan)
    path_mu = np.full((n, t + 1, p), np.nan, dtype=np.float64)
    path_sigma = np.full_like(path_mu, np.nan)
    certainty = np.full((n, t + 1), np.nan, dtype=np.float64)
    stop_prob = np.full((n, t + 1), np.nan, dtype=np.float64)
    choice_prob = np.full((n, p), np.nan, dtype=np.float64)
    chosen_indices = (
        _chosen_indices(batch, geometry)
        if params.choice is not None
        else np.empty(0, dtype=np.int64)
    )
    losses = _run_trials(
        batch.node_values, batch.fixations, batch.lengths, chosen_indices,
        geometry.distances, geometry.tree_distances, path_indices, geometry.path_mask, geometry.side,
        geometry.node_class, packed_config, packed_params, stopping, choice,
        fix_prob, mu, sigma, path_mu, path_sigma, certainty, stop_prob, choice_prob,
    )
    return losses, (fix_prob, mu, sigma, path_mu, path_sigma, certainty, stop_prob, choice_prob)


def score_model(
    batch: TrialBatch,
    geometry: TaskGeometry,
    config: ModelConfig,
    params: ModelParams,
) -> ModelScore:
    """Evaluate likelihood for a batch already validated by the task layer."""
    packed_params = _pack_params(config, params)
    if config.policy == "direct" and params.stopping is None and params.choice is None:
        return ModelScore(
            exploration_nll=float(
                _score_direct_exploration(
                    batch.node_values, batch.fixations, batch.lengths,
                    geometry.distances, geometry.tree_distances, geometry.side,
                    geometry.node_class, packed_params, config.forgetting,
                    "distance" in config.enabled_biases,
                    "side" in config.enabled_biases,
                    "switch" in config.enabled_biases,
                    "class" in config.enabled_biases,
                    "tree" in config.enabled_biases,
                )
            ),
            stopping_nll=None,
            choice_nll=None,
        )
    path_indices = np.ascontiguousarray(geometry.paths - 1, dtype=np.int64)
    if config.policy == "lookahead" and params.stopping is None and params.choice is None:
        return ModelScore(
            exploration_nll=float(
                _score_lookahead_exploration(
                    batch.node_values, batch.fixations, batch.lengths,
                    geometry.distances, geometry.tree_distances, path_indices,
                    geometry.path_mask, geometry.side, geometry.node_class,
                    packed_params,
                    0 if config.lookahead_objective == "expected_value" else 1,
                    config.forgetting,
                    "distance" in config.enabled_biases,
                    "side" in config.enabled_biases,
                    "switch" in config.enabled_biases,
                    "class" in config.enabled_biases,
                    "tree" in config.enabled_biases,
                )
            ),
            stopping_nll=None,
            choice_nll=None,
        )
    packed_config = _pack_config(config)
    stopping, choice = _stage_arrays(params)
    chosen_indices = (
        _chosen_indices(batch, geometry)
        if params.choice is not None
        else np.empty(0, dtype=np.int64)
    )
    losses = _score_trials(
        batch.node_values, batch.fixations, batch.lengths, chosen_indices,
        geometry.distances, geometry.tree_distances, path_indices, geometry.path_mask, geometry.side,
        geometry.node_class, packed_config, packed_params, stopping, choice,
    )
    return ModelScore(
        exploration_nll=float(losses[0]),
        stopping_nll=None if params.stopping is None else float(losses[1]),
        choice_nll=None if params.choice is None else float(losses[2]),
    )


@njit(cache=True)
def _score_stopping_arrays(
    certainty: np.ndarray,
    lengths: np.ndarray,
    threshold: float,
    sensitivity: float,
) -> float:
    loss = 0.0
    for trial_index in range(lengths.shape[0]):
        for step in range(lengths[trial_index] + 1):
            probability = _sigmoid(sensitivity * (certainty[trial_index, step] - threshold))
            probability = min(max(probability, 1e-12), 1.0 - 1e-12)
            label = 1.0 if step == lengths[trial_index] else 0.0
            loss -= label * math.log(probability) + (1.0 - label) * math.log1p(-probability)
    return loss


def score_stopping(run: ModelRun, params: StoppingParams) -> float:
    """Score stopping decisions from one already-computed belief replay."""
    if not np.isfinite(params.threshold) or not np.isfinite(params.sensitivity) or params.sensitivity <= 0.0:
        raise ValueError("stopping parameters must be finite and sensitivity positive.")
    return float(
        _score_stopping_arrays(
            np.asarray(run.decision_certainty, dtype=np.float64),
            np.asarray(run.lengths, dtype=np.int64),
            float(params.threshold),
            float(params.sensitivity),
        )
    )


@njit(cache=True)
def _score_choice_arrays(
    final_path_mu: np.ndarray,
    final_path_sigma: np.ndarray,
    path_side: np.ndarray,
    chosen_indices: np.ndarray,
    beta_value: float,
    beta_uncertainty: float,
    beta_side: float,
    use_side: bool,
) -> float:
    loss = 0.0
    for trial_index in range(final_path_mu.shape[0]):
        maximum = -1e300
        for path_index in range(final_path_mu.shape[1]):
            logit = beta_value * final_path_mu[trial_index, path_index] + beta_uncertainty * final_path_sigma[trial_index, path_index]
            if use_side:
                logit += beta_side * path_side[path_index]
            maximum = max(maximum, logit)
        total = 0.0
        chosen_logit = 0.0
        for path_index in range(final_path_mu.shape[1]):
            logit = beta_value * final_path_mu[trial_index, path_index] + beta_uncertainty * final_path_sigma[trial_index, path_index]
            if use_side:
                logit += beta_side * path_side[path_index]
            total += math.exp(logit - maximum)
            if path_index == chosen_indices[trial_index]:
                chosen_logit = logit
        loss += math.log(total) + maximum - chosen_logit
    return loss


def score_choice(run: ModelRun, geometry: TaskGeometry, params: ChoiceParams) -> float:
    """Score final path choices from one already-computed belief replay."""
    if params.beta_value < 0.0 or not np.all(np.isfinite((params.beta_value, params.beta_uncertainty))):
        raise ValueError("choice parameters are invalid.")
    lookup = {tuple(int(node) for node in path): index for index, path in enumerate(geometry.paths)}
    chosen = np.asarray(
        [lookup[tuple(int(node) for node in path)] for path in run.chosen_paths],
        dtype=np.int64,
    )
    rows = np.arange(run.lengths.shape[0], dtype=np.int64)
    final_mu = run.path_mu_trajectory[rows, run.lengths]
    final_sigma = run.path_sigma_trajectory[rows, run.lengths]
    return float(
        _score_choice_arrays(
            np.asarray(final_mu, dtype=np.float64),
            np.asarray(final_sigma, dtype=np.float64),
            np.asarray(geometry.side[geometry.paths[:, 0]] - 0.5, dtype=np.float64),
            chosen,
            float(params.beta_value),
            float(params.beta_uncertainty),
            0.0 if params.beta_side is None else float(params.beta_side),
            params.beta_side is not None,
        )
    )


def run_model(
    batch: TrialBatch,
    geometry: TaskGeometry,
    config: ModelConfig,
    params: ModelParams,
) -> ModelRun:
    """Teacher-force observed fixations and return probabilities and belief trajectories."""
    validate_batch(batch, geometry)
    losses, arrays = _run(batch, geometry, config, params)
    fix_prob, mu, sigma, path_mu, path_sigma, certainty, stop_prob, choice_prob = arrays
    chosen_values = np.asarray(
        [sum(batch.node_values[i, node - 1] for node in batch.chosen_paths[i]) for i in range(batch.trial_count)],
        dtype=np.float64,
    )
    return ModelRun(
        score=ModelScore(
            float(losses[0]),
            None if params.stopping is None else float(losses[1]),
            None if params.choice is None else float(losses[2]),
        ),
        fixations=batch.fixations,
        lengths=batch.lengths,
        chosen_paths=batch.chosen_paths,
        optimal_paths=batch.optimal_paths,
        chosen_values=chosen_values,
        fixation_probabilities=fix_prob,
        mu_trajectory=mu,
        sigma_trajectory=sigma,
        path_mu_trajectory=path_mu,
        path_sigma_trajectory=path_sigma,
        decision_certainty=certainty,
        stopping_probabilities=None if params.stopping is None else stop_prob,
        choice_probabilities=None if params.choice is None else choice_prob,
        forced_stop=None,
    )


def observation_variance(
    fixation: int,
    distances: np.ndarray,
    sigma_min: float,
    sigma_max: float,
    gamma: float,
) -> np.ndarray:
    """Return observation variance from one fixation to task nodes 1..14."""
    matrix = np.asarray(distances, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("distances must be a square matrix including center node 0.")
    node = int(fixation)
    if node < 0 or node >= matrix.shape[0]:
        raise ValueError("fixation is outside the distance matrix.")
    output = np.empty((matrix.shape[0], matrix.shape[0] - 1), dtype=np.float64)
    _fill_noise_matrix(matrix, float(sigma_min), float(sigma_max), float(gamma), output)
    return output[node].copy()


def update_belief(
    mu: np.ndarray,
    sigma: np.ndarray,
    node_values: np.ndarray,
    noise_variance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a Bayesian belief update using expected node values."""
    new_mu = np.asarray(mu, dtype=np.float64).copy()
    new_sigma = np.asarray(sigma, dtype=np.float64).copy()
    _update_belief(new_mu, new_sigma, np.asarray(node_values, dtype=np.float64), np.asarray(noise_variance, dtype=np.float64))
    return new_mu, new_sigma


def forget_belief(
    mu: np.ndarray,
    sigma: np.ndarray,
    fixation: int,
    prior_mean: float,
    prior_std: float,
    retention: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return natural-parameter forgetting for nodes other than the fixation."""
    new_mu = np.asarray(mu, dtype=np.float64).copy()
    new_sigma = np.asarray(sigma, dtype=np.float64).copy()
    _forget_belief(new_mu, new_sigma, int(fixation), float(prior_mean), float(prior_std), float(retention))
    return new_mu, new_sigma


def path_statistics(
    mu: np.ndarray,
    sigma: np.ndarray,
    paths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return independent-node path means and standard deviations."""
    path_array = np.ascontiguousarray(np.asarray(paths, dtype=np.int64) - 1)
    path_mu = np.empty(path_array.shape[0], dtype=np.float64)
    path_sigma = np.empty(path_array.shape[0], dtype=np.float64)
    _path_statistics(np.asarray(mu, dtype=np.float64), np.asarray(sigma, dtype=np.float64), path_array, path_mu, path_sigma)
    return path_mu, path_sigma


def policy_logits(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    geometry: TaskGeometry,
    config: ModelConfig,
    params: ExplorationParams,
) -> np.ndarray:
    """Return logits for all 14 candidate fixations."""
    model_params = ModelParams(params, None, None)
    packed = _pack_params(config, model_params)
    path_indices = np.ascontiguousarray(geometry.paths - 1, dtype=np.int64)
    noise = np.empty((geometry.node_count + 1, geometry.node_count), dtype=np.float64)
    _fill_noise_matrix(geometry.distances, params.sigma_min, params.sigma_max, params.gamma, noise)
    logits = np.empty(geometry.node_count, dtype=np.float64)
    advantages = np.empty(geometry.node_count, dtype=np.float64)
    workspace_node_a = np.empty(geometry.node_count, dtype=np.float64)
    workspace_node_b = np.empty(geometry.node_count, dtype=np.float64)
    workspace_node_c = np.empty(geometry.node_count, dtype=np.float64)
    workspace_path = np.empty(geometry.path_count, dtype=np.float64)
    _fill_policy_logits(
        np.asarray(mu, dtype=np.float64), np.asarray(sigma, dtype=np.float64),
        int(current_fixation), geometry.distances, geometry.tree_distances,
        geometry.side, geometry.node_class, path_indices, geometry.path_mask, noise,
        0 if config.policy == "direct" else 1,
        0 if config.lookahead_objective == "expected_value" else 1,
        config.forgetting,
        "distance" in config.enabled_biases,
        "side" in config.enabled_biases,
        "switch" in config.enabled_biases,
        "class" in config.enabled_biases,
        "tree" in config.enabled_biases,
        packed, logits, advantages, workspace_node_a, workspace_node_b,
        workspace_node_c, workspace_path,
    )
    return logits


def direct_logits(*args, **kwargs) -> np.ndarray:
    """Return policy logits and require a direct ModelConfig."""
    config = args[4] if len(args) > 4 else kwargs["config"]
    if config.policy != "direct":
        raise ValueError("direct_logits requires policy='direct'.")
    return policy_logits(*args, **kwargs)


def expected_value_lookahead(*args, **kwargs) -> np.ndarray:
    """Return logits for expected-value focal lookahead."""
    config = args[4] if len(args) > 4 else kwargs["config"]
    if config.lookahead_objective != "expected_value":
        raise ValueError("expected_value_lookahead requires its matching objective.")
    return policy_logits(*args, **kwargs)


def sigma_confidence_lookahead(*args, **kwargs) -> np.ndarray:
    """Return logits for sigma-confidence focal lookahead."""
    config = args[4] if len(args) > 4 else kwargs["config"]
    if config.lookahead_objective != "sigma_confidence":
        raise ValueError("sigma_confidence_lookahead requires its matching objective.")
    return policy_logits(*args, **kwargs)


def stopping_probability(certainty: float, params: StoppingParams) -> float:
    """Return the probability of stopping at one belief state."""
    return float(_sigmoid(params.sensitivity * (float(certainty) - params.threshold)))


def choice_probabilities(
    path_mu: np.ndarray,
    path_sigma: np.ndarray,
    params: ChoiceParams,
    path_side: np.ndarray | None = None,
) -> np.ndarray:
    """Return softmax probabilities over final paths."""
    logits = params.beta_value * np.asarray(path_mu, dtype=np.float64) + params.beta_uncertainty * np.asarray(path_sigma, dtype=np.float64)
    if params.beta_side is not None:
        if path_side is None:
            raise ValueError("path_side is required when choice beta_side is enabled.")
        side_values = np.asarray(path_side, dtype=np.float64)
        if side_values.shape != logits.shape:
            raise ValueError("path_side must have the same shape as path_mu.")
        logits = logits + params.beta_side * side_values
    shifted = logits - float(np.max(logits))
    weights = np.exp(shifted)
    return weights / float(np.sum(weights))


def simulate_model(
    node_values: np.ndarray,
    geometry: TaskGeometry,
    config: ModelConfig,
    params: ModelParams,
    max_fixations: int,
    seed: int,
) -> ModelRun:
    """Generate complete trials with the same state transitions used by replay."""
    validate_parameters(config, params)
    if params.stopping is None or params.choice is None:
        raise ValueError("simulation requires stopping and choice parameters.")
    values = np.asarray(node_values, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != geometry.node_count:
        raise ValueError("node_values must have shape (N, 14) or (14,).")
    if int(max_fixations) < 0:
        raise ValueError("max_fixations must be non-negative.")

    rng = np.random.default_rng(int(seed))
    packed = _pack_params(config, params)
    noise = np.empty((geometry.node_count + 1, geometry.node_count), dtype=np.float64)
    _fill_noise_matrix(geometry.distances, packed[2], packed[3], packed[4], noise)
    trials: list[dict[str, object]] = []
    forced = np.zeros(values.shape[0], dtype=np.bool_)
    for trial_index, trial_values in enumerate(values):
        mu = np.full(geometry.node_count, config.prior_mean, dtype=np.float64)
        sigma = np.full(geometry.node_count, config.prior_std, dtype=np.float64)
        _update_belief(mu, sigma, trial_values, noise[0])
        path_mu, path_sigma = path_statistics(mu, sigma, geometry.paths)
        sequence: list[int] = []
        current = 0
        stopped = rng.random() < stopping_probability(
            float(_decision_certainty(path_mu, path_sigma)), params.stopping
        )
        while not stopped and len(sequence) < int(max_fixations):
            logits = policy_logits(mu, sigma, current, geometry, config, params.exploration)
            weights = np.exp(logits - float(np.max(logits)))
            probabilities = weights / float(np.sum(weights))
            fixation = int(rng.choice(geometry.node_count, p=probabilities)) + 1
            sequence.append(fixation)
            _update_belief(mu, sigma, trial_values, noise[fixation])
            if config.forgetting:
                _forget_belief(mu, sigma, fixation, config.prior_mean, config.prior_std, params.exploration.retention)  # type: ignore[arg-type]
            path_mu, path_sigma = path_statistics(mu, sigma, geometry.paths)
            current = fixation
            stopped = rng.random() < stopping_probability(
                float(_decision_certainty(path_mu, path_sigma)), params.stopping
            )
        forced[trial_index] = not stopped and len(sequence) == int(max_fixations)
        choice_probability = choice_probabilities(
            path_mu,
            path_sigma,
            params.choice,
            geometry.side[geometry.paths[:, 0]] - 0.5,
        )
        chosen_index = int(rng.choice(geometry.path_count, p=choice_probability))
        true_path_values = np.asarray(
            [sum(trial_values[node - 1] for node in path) for path in geometry.paths],
            dtype=np.float64,
        )
        optimal_index = int(np.argmax(true_path_values))
        trials.append(
            {
                "trial_id": trial_index,
                "node_values": trial_values,
                "fixation_seq": sequence,
                "chosen_path": geometry.paths[chosen_index],
                "optimal_path": geometry.paths[optimal_index],
            }
        )
    result = run_model(prepare_trials(trials, geometry), geometry, config, params)
    return ModelRun(**{**result.__dict__, "forced_stop": forced})


__all__ = [
    "ChoiceParams", "ExplorationParams", "ModelConfig", "ModelParams", "ModelRun",
    "ModelScore", "StoppingParams", "choice_probabilities", "direct_logits",
    "expected_value_lookahead", "forget_belief", "observation_variance",
    "path_statistics", "policy_logits", "run_model",
    "score_choice", "score_model", "score_stopping", "sigma_confidence_lookahead", "simulate_model",
    "stopping_probability", "update_belief", "validate_parameters",
]
