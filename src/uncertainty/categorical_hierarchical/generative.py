"""Independent categorical beliefs with path-then-node exploration decisions."""

from __future__ import annotations

from dataclasses import dataclass

import math
import numpy as np
from numba import njit

from uncertainty.task import TaskGeometry, TrialBatch


def _readonly(values, dtype) -> np.ndarray:
    result = np.array(values, dtype=dtype, order="C", copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class HierarchicalConfig:
    value_levels: np.ndarray
    prior: np.ndarray
    confusion: np.ndarray
    path_biases: tuple[str, ...]
    node_biases: tuple[str, ...]
    normalize_features: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.normalize_features, bool):
            raise TypeError("normalize_features must be true or false.")
        if not np.array_equal(self.value_levels, np.arange(1, 7)):
            raise ValueError("value_levels must be the integers 1..6.")
        prior = np.asarray(self.prior, dtype=np.float64)
        confusion = np.asarray(self.confusion, dtype=np.float64)
        if (prior.shape != (6,) or not np.all(np.isfinite(prior))
                or np.any(prior <= 0) or not np.isclose(prior.sum(), 1, rtol=0, atol=1e-12)):
            raise ValueError("prior must contain six positive probabilities summing to one.")
        if (confusion.shape != (6, 6) or not np.all(np.isfinite(confusion))
                or np.any(confusion < 0) or np.any(np.diag(confusion) != 0)
                or not np.allclose(confusion.sum(axis=0), 1, rtol=0, atol=1e-12)):
            raise ValueError("confusion must be nonnegative, zero-diagonal and column-stochastic.")
        for field, order in (
            ("path_biases", ("side", "branch", "leaf", "same_side", "same_branch", "same_path")),
            ("node_biases", ("distance", "class", "tree", "descendant", "ancestor", "same_level")),
        ):
            names = tuple(getattr(self, field))
            if len(set(names)) != len(names) or set(names).difference(order):
                raise ValueError(f"invalid or duplicate {field}: {names}.")
            object.__setattr__(self, field, tuple(name for name in order if name in names))
        for name in ("value_levels", "prior", "confusion"):
            object.__setattr__(self, name, _readonly(getattr(self, name), np.float64))


@dataclass(frozen=True)
class HierarchicalData:
    value_indices: np.ndarray
    fixations: np.ndarray
    lengths: np.ndarray
    trial_ids: np.ndarray

    def __post_init__(self) -> None:
        values, fixations, lengths, ids = map(np.asarray, (
            self.value_indices, self.fixations, self.lengths, self.trial_ids))
        if (values.ndim != 2 or values.shape[1] != 14 or not np.all(np.isfinite(values))
                or np.any(values != np.floor(values)) or np.any(values < 0) or np.any(values > 5)):
            raise ValueError("value_indices must have shape (N,14) and integer entries 0..5.")
        count = len(values)
        if (fixations.ndim != 2 or fixations.shape[0] != count
                or lengths.shape != (count,) or ids.shape != (count,)):
            raise ValueError("fixations, lengths and trial_ids have incompatible shapes.")
        for array in (fixations, lengths, ids):
            if not np.all(np.isfinite(array)) or np.any(array != np.floor(array)):
                raise ValueError("fixations, lengths and trial_ids must be integers.")
        if np.any(lengths < 0) or np.any(lengths > fixations.shape[1]) or len(np.unique(ids)) != count:
            raise ValueError("invalid lengths or duplicate trial_ids.")
        active = np.arange(fixations.shape[1])[None, :] < lengths[:, None]
        if (np.any(fixations[active] < 1) or np.any(fixations[active] > 14)
                or np.any(fixations[~active] != -1)):
            raise ValueError("active fixations must be 1..14, with trailing -1 padding.")
        for name in ("value_indices", "fixations", "lengths", "trial_ids"):
            dtype = np.int8 if name == "value_indices" else np.int64
            object.__setattr__(self, name, _readonly(getattr(self, name), dtype))

    @property
    def trial_count(self) -> int:
        return len(self.lengths)

    @property
    def max_fixations(self) -> int:
        return self.fixations.shape[1]


@dataclass(frozen=True)
class HierarchicalParams:
    q_near: float
    a_far: float
    gamma: float
    beta_path_value: float
    beta_path_entropy: float
    beta_node_entropy: float
    beta_path_side: float | None = None
    beta_path_branch: float | None = None
    beta_path_leaf: float | None = None
    beta_path_same_side: float | None = None
    beta_path_same_branch: float | None = None
    beta_path_same_path: float | None = None
    beta_node_distance: float | None = None
    beta_node_class: tuple[float, float, float] | None = None
    beta_node_tree: float | None = None
    beta_node_descendant: float | None = None
    beta_node_ancestor: float | None = None
    beta_node_same_level: float | None = None


@dataclass(frozen=True)
class HierarchicalScore:
    exploration_nll: float
    prediction_count: int
    ranking_loss: float | None = None


@dataclass(frozen=True)
class HierarchicalRun:
    score: HierarchicalScore
    fixations: np.ndarray
    lengths: np.ndarray
    fixation_probabilities: np.ndarray
    path_probabilities: np.ndarray
    conditional_probabilities: np.ndarray
    belief_trajectory: np.ndarray
    value_trajectory: np.ndarray
    uncertainty_trajectory: np.ndarray
    observations: np.ndarray | None


def _encode_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != 2 or values.shape[1] != 14 or not np.all(np.isfinite(values))
            or np.any(values != np.floor(values)) or np.any(values < 1) or np.any(values > 6)):
        raise ValueError("node_values must have shape (N,14) with integers 1..6.")
    return np.ascontiguousarray(values - 1, dtype=np.int8)


def prepare_data(batch: TrialBatch, config: HierarchicalConfig) -> HierarchicalData:
    """Encode values once; retain external fixation IDs and trial ordering."""
    return HierarchicalData(_encode_values(batch.node_values), batch.fixations,
                            batch.lengths, batch.trial_ids)


def _pack_params(config: HierarchicalConfig, params: HierarchicalParams) -> np.ndarray:
    core = [params.q_near, params.a_far, params.gamma,
            params.beta_path_value, params.beta_path_entropy, params.beta_node_entropy]
    minimum = config.confusion.max() / (1 + config.confusion.max())
    if (not np.all(np.isfinite(core)) or not minimum <= params.q_near <= 1
            or not 0 <= params.a_far <= 1 or params.gamma <= 0):
        raise ValueError("invalid observation or core policy parameters.")
    path, node = [], []
    for level, names, destination in (
        ("path", ("side", "branch", "leaf", "same_side", "same_branch", "same_path"), path),
        ("node", ("distance", "class", "tree", "descendant", "ancestor", "same_level"), node),
    ):
        for name in names:
            value = getattr(params, f"beta_{level}_{name}")
            if (value is not None) != (name in getattr(config, f"{level}_biases")):
                raise ValueError(f"beta_{level}_{name} must match the enabled biases.")
            if name == "class":
                values = np.zeros(3) if value is None else np.asarray(value, dtype=np.float64)
                if values.shape != (3,):
                    raise ValueError("beta_node_class must contain three coefficients.")
                destination.extend(values)
            else:
                destination.append(0.0 if value is None else float(value))
    # Observation [0:3], path [3:11], node [11:20]; bias arrays follow the same order.
    packed = np.asarray(core[:5] + path + [params.beta_node_entropy] + node, dtype=np.float64)
    if not np.all(np.isfinite(packed)):
        raise ValueError("policy parameters must be finite.")
    return packed


def _value_transform(config: HierarchicalConfig) -> tuple[float, float]:
    if not config.normalize_features:
        return 0.0, 1.0
    low, high = config.value_levels[0], config.value_levels[-1]
    return float(3 * (low + high) / 2), float(2 / (3 * (high - low)))


def _prepare_structure(geometry: TaskGeometry, normalize_features: bool = False):
    """Build fixed path membership and bias features once per fit."""
    paths = np.asarray(geometry.paths)
    if (paths.shape != (8, 3) or np.any(paths < 1) or np.any(paths > 14)
            or geometry.distances.shape != (15, 15)):
        raise ValueError("the hierarchical model requires the 14-node, eight-path task.")
    prefixes, prefix_index = np.unique(paths[:, :2], axis=0, return_inverse=True)
    if prefixes.shape != (4, 2) or np.unique(paths).size != 14:
        raise ValueError("paths must cover 14 nodes with four shared two-node prefixes.")
    root = np.zeros(15, dtype=np.int64)
    branch = np.zeros(15, dtype=np.int64)
    leaf = np.zeros(15, dtype=np.int64)
    for first, second, last in paths:
        root[[first, second, last]] = first
        branch[[second, last]] = second
        leaf[last] = last
    path_bias = np.zeros((15, 8, 6))
    for current in range(15):
        for p, (first, second, last) in enumerate(paths):
            path_bias[current, p, 0] = geometry.side[first] - 0.5
            path_bias[current, p, 1] = 0.5 if geometry.coordinates[second, 1] > geometry.coordinates[first, 1] else -0.5
            path_bias[current, p, 2] = 0.5 if geometry.coordinates[last, 1] > geometry.coordinates[second, 1] else -0.5
            path_bias[current, p, 3:] = (root[current] == first,
                                         branch[current] == second, leaf[current] == last)
    node_bias = np.empty((15, 14, 8))
    node_bias[:, :, 0] = -geometry.distances[:, 1:]
    classes = geometry.node_class[1:]
    for k in range(3):
        node_bias[:, :, k + 1] = (classes == k) - np.mean(classes == k)
    for k, matrix in enumerate((geometry.tree_distances, geometry.descendants,
                               geometry.ancestors, geometry.same_level), start=4):
        node_bias[:, :, k] = matrix[:, 1:]
    if normalize_features:
        node_bias[:, :, 0] /= np.max(geometry.distances)
        node_bias[:, :, 4] /= np.max(np.abs(geometry.tree_distances))
    return (np.ascontiguousarray(paths - 1, dtype=np.int64),
            np.ascontiguousarray(prefixes - 1, dtype=np.int64),
            np.ascontiguousarray(prefix_index, dtype=np.int64), path_bias, node_bias)


@njit(cache=True)
def _fill_observation_matrix(distance, maximum, confusion, q_near, a_far, gamma, output):
    weight = a_far + (1 - a_far) * (1 - distance / maximum) ** gamma
    for observation in range(6):
        for value in range(6):
            near = q_near if observation == value else (1 - q_near) * confusion[observation, value]
            output[observation, value] = weight * near + (1 - weight) / 6


@njit(cache=True)
def _fill_observation_kernels(distances, confusion, params, kernels):
    maximum = np.max(distances)
    for current in range(15):
        for node in range(14):
            _fill_observation_matrix(distances[current, node + 1], maximum, confusion,
                                     params[0], params[1], params[2], kernels[current, node])


@njit(cache=True, inline="always")
def _enumerated_update_inplace(belief, true_value, kernel, workspace):
    workspace[:] = 0.0
    for observation in range(6):
        weight = kernel[observation, true_value]
        if weight == 0:
            continue
        denominator = 0.0
        for value in range(6):
            denominator += belief[value] * kernel[observation, value]
        if denominator <= 0:
            raise ValueError("observation has zero predictive probability.")
        for value in range(6):
            workspace[value] += weight * belief[value] * kernel[observation, value] / denominator
    total = workspace.sum()
    for value in range(6):
        belief[value] = workspace[value] / total


@njit(cache=True, inline="always")
def _update_all_enumerated(belief, values, kernels, workspace):
    for node in range(14):
        _enumerated_update_inplace(belief[node], values[node], kernels[node], workspace)


@njit(cache=True)
def _fill_state_features(belief, paths, prefixes, prefix_index,
                         pair_distributions, distributions, path_features, node_entropy, means,
                         value_transform=(0.0, 1.0)):
    for node in range(14):
        means[node] = 0.0
        entropy = 0.0
        for value in range(6):
            probability = belief[node, value]
            means[node] += (value + 1) * probability
            if probability > 0:
                entropy -= probability * math.log(probability)
        node_entropy[node] = entropy / math.log(6)
    pair_distributions[:] = 0.0
    for pair in range(4):
        for a in range(6):
            for b in range(6):
                pair_distributions[pair, a + b] += belief[prefixes[pair, 0], a] * belief[prefixes[pair, 1], b]
    distributions[:] = 0.0
    for p in range(8):
        for pair_sum in range(11):
            for value in range(6):
                distributions[p, pair_sum + value] += pair_distributions[prefix_index[p], pair_sum] * belief[paths[p, 2], value]
        mean, entropy = 0.0, 0.0
        for score in range(16):
            probability = distributions[p, score]
            mean += (score + 3) * probability
            if probability > 0:
                entropy -= probability * math.log(probability)
        path_features[p, 0] = (mean - value_transform[0]) * value_transform[1]
        path_features[p, 1] = entropy / math.log(16)


@njit(cache=True)
def _fill_policy_probabilities(path_features, node_entropy, current, paths,
                               path_bias, node_bias, params, path_log, conditional_log, node_log):
    for p in range(8):
        path_log[p] = params[3] * path_features[p, 0] + params[4] * path_features[p, 1]
        for k in range(6):
            path_log[p] += params[5 + k] * path_bias[current, p, k]
    maximum = np.max(path_log)
    normalizer = 0.0
    for p in range(8):
        normalizer += math.exp(path_log[p] - maximum)
    for p in range(8):
        path_log[p] = (path_log[p] - maximum) - math.log(normalizer)
    # A node score is reused by every path containing that node.
    for node in range(14):
        node_log[node] = params[11] * node_entropy[node]
        for k in range(8):
            node_log[node] += params[12 + k] * node_bias[current, node, k]
    for p in range(8):
        maximum = max(node_log[paths[p, 0]], node_log[paths[p, 1]], node_log[paths[p, 2]])
        normalizer = 0.0
        for r in range(3):
            conditional_log[p, r] = node_log[paths[p, r]] - maximum
            normalizer += math.exp(conditional_log[p, r])
        for r in range(3):
            conditional_log[p, r] -= math.log(normalizer)
    node_log[:] = -np.inf
    for p in range(8):
        for r in range(3):
            node = paths[p, r]
            term = path_log[p] + conditional_log[p, r]
            node_log[node] = np.logaddexp(node_log[node], term)


@njit(cache=True, inline="always")
def _loss_terms(node_log, target, include_ranking):
    rival = -1
    ranking = 0.0
    if include_ranking:
        for node in range(14):
            if node != target and (rival < 0 or node_log[node] > node_log[rival]):
                rival = node
        gap = node_log[rival] - node_log[target]
        ranking = max(gap, 0.0) + math.log1p(math.exp(-abs(gap)))
    return -node_log[target], ranking, rival


@njit(cache=True)
def _replay_trials(values, fixations, lengths, prior, confusion, distances, structure,
                   params, include_ranking, outputs=None, features=None, compute_score=True,
                   value_transform=(0.0, 1.0)):
    paths, prefixes, prefix_index, path_bias, node_bias = structure
    kernels = np.empty((15, 14, 6, 6))
    _fill_observation_kernels(distances, confusion, params, kernels)
    belief, workspace = np.empty((14, 6)), np.empty(6)
    pair_distributions, distributions = np.empty((4, 11)), np.empty((8, 16))
    path_features, node_entropy, means = np.empty((8, 2)), np.empty(14), np.empty(14)
    path_log, conditional_log, node_log = np.empty(8), np.empty((8, 3)), np.empty(14)
    nll, ranking, prediction = 0.0, 0.0, 0
    for trial in range(len(lengths)):
        belief[:] = prior
        current = 0
        # State 0 is the prior; state 1 follows the center observation.
        for state in range(lengths[trial] + 2):
            if state == 1:
                _update_all_enumerated(belief, values[trial], kernels[0], workspace)
            if outputs is not None or 1 <= state <= lengths[trial]:
                _fill_state_features(belief, paths, prefixes, prefix_index, pair_distributions,
                                     distributions, path_features, node_entropy, means, value_transform)
            if outputs is not None:
                outputs[3][trial, state] = belief
                outputs[4][trial, state] = means
                outputs[5][trial, state] = node_entropy
            if state == 0 or state > lengths[trial]:
                continue
            step = state - 1
            target = fixations[trial, step] - 1
            if features is not None:
                features[0][prediction] = path_features
                features[1][prediction] = node_entropy
                features[2][prediction] = current
                features[3][prediction] = target
            if compute_score:
                _fill_policy_probabilities(path_features, node_entropy, current, paths,
                                           path_bias, node_bias, params, path_log, conditional_log, node_log)
                loss, rank, _ = _loss_terms(node_log, target, include_ranking)
                nll += loss
                ranking += rank
                if outputs is not None:
                    outputs[0][trial, step] = np.exp(node_log)
                    outputs[1][trial, step] = np.exp(path_log)
                    outputs[2][trial, step] = np.exp(conditional_log)
            current = target + 1
            _update_all_enumerated(belief, values[trial], kernels[current], workspace)
            prediction += 1
    return nll, ranking


@njit(cache=True)
def _cached_policy_loss_gradient(features, structure, params, rank_lambda, with_gradient=True):
    """Differentiate the node mixture via responsibilities over its parent paths."""
    path_features, node_entropies, currents, targets = features
    paths, _, _, path_bias, node_bias = structure
    path_log, conditional_log, node_log = np.empty(8), np.empty((8, 3)), np.empty(14)
    log_adj, path_adj, node_adj = np.empty(14), np.empty(8), np.empty(14)
    gradient = np.zeros(20)
    nll, ranking = 0.0, 0.0
    for prediction in range(len(targets)):
        current, target = currents[prediction], targets[prediction]
        _fill_policy_probabilities(path_features[prediction], node_entropies[prediction], current,
                                   paths, path_bias, node_bias, params, path_log, conditional_log, node_log)
        loss, rank, rival = _loss_terms(node_log, target, rank_lambda > 0)
        nll += loss
        ranking += rank
        if not with_gradient:
            continue
        log_adj[:] = 0.0
        log_adj[target] = -1.0
        if rank_lambda > 0:
            gap = node_log[rival] - node_log[target]
            sigmoid = 1 / (1 + math.exp(-gap)) if gap >= 0 else math.exp(gap) / (1 + math.exp(gap))
            log_adj[rival] += rank_lambda * sigmoid
            log_adj[target] -= rank_lambda * sigmoid
        path_adj[:] = 0.0
        node_adj[:] = 0.0
        total = 0.0
        for p in range(8):
            for r in range(3):
                node = paths[p, r]
                contribution = log_adj[node] * math.exp(path_log[p] + conditional_log[p, r] - node_log[node])
                path_adj[p] += contribution
                node_adj[node] += contribution
            total += path_adj[p]
            for r in range(3):
                node_adj[paths[p, r]] -= math.exp(conditional_log[p, r]) * path_adj[p]
        for p in range(8):
            path_adj[p] -= math.exp(path_log[p]) * total
            for k in range(2):
                gradient[3 + k] += path_adj[p] * path_features[prediction, p, k]
            for k in range(6):
                gradient[5 + k] += path_adj[p] * path_bias[current, p, k]
        for node in range(14):
            gradient[11] += node_adj[node] * node_entropies[prediction, node]
            for k in range(8):
                gradient[12 + k] += node_adj[node] * node_bias[current, node, k]
    return nll, ranking, gradient


@njit(cache=True, inline="always")
def _sample_categorical(probabilities):
    draw, cumulative = np.random.random(), 0.0
    for index in range(len(probabilities)):
        cumulative += probabilities[index]
        if draw < cumulative:
            return index
    return len(probabilities) - 1


@njit(cache=True)
def _simulate_trials(values, prior, confusion, distances, structure, params, seed, fixations, outputs, observations,
                     value_transform=(0.0, 1.0)):
    np.random.seed(seed)
    paths, prefixes, prefix_index, path_bias, node_bias = structure
    kernels = np.empty((15, 14, 6, 6))
    _fill_observation_kernels(distances, confusion, params, kernels)
    belief = np.empty((14, 6))
    pair_distributions, distributions = np.empty((4, 11)), np.empty((8, 16))
    path_features, node_entropy, means = np.empty((8, 2)), np.empty(14), np.empty(14)
    path_log, conditional_log, node_log = np.empty(8), np.empty((8, 3)), np.empty(14)
    nll = 0.0
    for trial in range(len(values)):
        belief[:] = prior
        current = 0
        for state in range(fixations.shape[1] + 2):
            if state > 0:
                for node in range(14):
                    kernel = kernels[current, node]
                    observation = _sample_categorical(kernel[:, values[trial, node]])
                    observations[trial, state - 1, node] = observation
                    denominator = 0.0
                    for value in range(6):
                        belief[node, value] *= kernel[observation, value]
                        denominator += belief[node, value]
                    if denominator <= 0:
                        raise ValueError("sampled observation has zero predictive probability.")
                    belief[node] /= denominator
            _fill_state_features(belief, paths, prefixes, prefix_index, pair_distributions,
                                 distributions, path_features, node_entropy, means, value_transform)
            outputs[3][trial, state] = belief
            outputs[4][trial, state] = means
            outputs[5][trial, state] = node_entropy
            if state == 0 or state > fixations.shape[1]:
                continue
            step = state - 1
            _fill_policy_probabilities(path_features, node_entropy, current, paths, path_bias,
                                       node_bias, params, path_log, conditional_log, node_log)
            outputs[0][trial, step] = np.exp(node_log)
            outputs[1][trial, step] = np.exp(path_log)
            outputs[2][trial, step] = np.exp(conditional_log)
            target = _sample_categorical(outputs[0][trial, step])
            nll -= node_log[target]
            current = target + 1
            fixations[trial, step] = current
    return nll


def observation_matrix(distance: float, max_distance: float, confusion: np.ndarray,
                       q_near: float, a_far: float, gamma: float) -> np.ndarray:
    if not np.isfinite(max_distance) or max_distance <= 0 or not 0 <= distance <= max_distance:
        raise ValueError("distance must lie in [0, max_distance], with a positive finite maximum.")
    config = HierarchicalConfig(np.arange(1, 7), np.full(6, 1 / 6), confusion, (), ())
    _pack_params(config, HierarchicalParams(q_near, a_far, gamma, 0, 0, 0))
    output = np.empty((6, 6))
    _fill_observation_matrix(distance, max_distance, config.confusion, q_near, a_far, gamma, output)
    return output


def _validated_belief(belief, shape) -> np.ndarray:
    array = np.asarray(belief, dtype=np.float64)
    if (array.shape != shape or not np.all(np.isfinite(array)) or np.any(array < 0)
            or not np.allclose(array.sum(axis=-1), 1, rtol=0, atol=1e-12)):
        raise ValueError(f"belief must have shape {shape} with probability rows.")
    return np.ascontiguousarray(array)


def enumerated_update(belief: np.ndarray, true_value: int, kernel: np.ndarray) -> np.ndarray:
    """Return the six-observation mean posterior; true_value is a category index 0..5."""
    result = _validated_belief(belief, (6,)).copy()
    kernel = np.ascontiguousarray(kernel, dtype=np.float64)
    if (kernel.shape != (6, 6) or not np.all(np.isfinite(kernel)) or np.any(kernel < 0)
            or not np.allclose(kernel.sum(axis=0), 1, rtol=0, atol=1e-12)
            or int(true_value) != true_value or not 0 <= true_value < 6):
        raise ValueError("invalid observation kernel or true category index.")
    _enumerated_update_inplace(result, int(true_value), kernel, np.empty(6))
    return result


def path_statistics(belief: np.ndarray, geometry: TaskGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return path-total distributions (scores 3..18), means and normalized entropies."""
    belief = _validated_belief(belief, (14, 6))
    paths, prefixes, prefix_index, _, _ = _prepare_structure(geometry)
    distributions, features = np.empty((8, 16)), np.empty((8, 2))
    _fill_state_features(belief, paths, prefixes, prefix_index, np.empty((4, 11)),
                         distributions, features, np.empty(14), np.empty(14))
    return distributions, features[:, 0].copy(), features[:, 1].copy()


def policy_probabilities(belief: np.ndarray, current_node: int, geometry: TaskGeometry,
                         config: HierarchicalConfig, params: HierarchicalParams
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return path (8,), within-path (8,3) and final node (14,) probabilities."""
    belief = _validated_belief(belief, (14, 6))
    if int(current_node) != current_node or not 0 <= current_node <= 14:
        raise ValueError("current_node must be an integer in 0..14.")
    paths, prefixes, prefix_index, path_bias, node_bias = _prepare_structure(geometry, config.normalize_features)
    features, entropies = np.empty((8, 2)), np.empty(14)
    _fill_state_features(belief, paths, prefixes, prefix_index, np.empty((4, 11)),
                         np.empty((8, 16)), features, entropies, np.empty(14), _value_transform(config))
    path_log, conditional_log, node_log = np.empty(8), np.empty((8, 3)), np.empty(14)
    _fill_policy_probabilities(features, entropies, int(current_node), paths, path_bias,
                               node_bias, _pack_params(config, params), path_log, conditional_log, node_log)
    return np.exp(path_log), np.exp(conditional_log), np.exp(node_log)


def _allocate_outputs(count: int, steps: int):
    return tuple(np.full(shape, np.nan) for shape in (
        (count, steps, 14), (count, steps, 8), (count, steps, 8, 3),
        (count, steps + 2, 14, 6), (count, steps + 2, 14), (count, steps + 2, 14)))


def score_model(data: HierarchicalData, geometry: TaskGeometry, config: HierarchicalConfig,
                params: HierarchicalParams, *, include_ranking: bool = False) -> HierarchicalScore:
    """Score actual fixations without allocating belief trajectories or feature caches."""
    nll, ranking = _replay_trials(data.value_indices, data.fixations, data.lengths, config.prior,
                                 config.confusion, geometry.distances, _prepare_structure(geometry, config.normalize_features),
                                 _pack_params(config, params), include_ranking, value_transform=_value_transform(config))
    return HierarchicalScore(float(nll), int(data.lengths.sum()), float(ranking) if include_ranking else None)


def run_model(data: HierarchicalData, geometry: TaskGeometry, config: HierarchicalConfig,
              params: HierarchicalParams) -> HierarchicalRun:
    outputs = _allocate_outputs(data.trial_count, data.max_fixations)
    nll, _ = _replay_trials(data.value_indices, data.fixations, data.lengths, config.prior,
                           config.confusion, geometry.distances, _prepare_structure(geometry, config.normalize_features),
                           _pack_params(config, params), False, outputs, value_transform=_value_transform(config))
    return HierarchicalRun(HierarchicalScore(float(nll), int(data.lengths.sum())),
                            data.fixations.copy(), data.lengths.copy(), *outputs, None)


def simulate_model(node_values: np.ndarray, geometry: TaskGeometry, config: HierarchicalConfig,
                   params: HierarchicalParams, max_fixations: int, seed: int) -> HierarchicalRun:
    values = np.asarray(node_values)
    if values.ndim == 1:
        values = values[None, :]
    encoded = _encode_values(values)
    if int(max_fixations) != max_fixations or max_fixations < 0:
        raise ValueError("max_fixations must be a nonnegative integer.")
    if int(seed) != seed or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    steps = int(max_fixations)
    fixations = np.empty((len(values), steps), dtype=np.int64)
    outputs = _allocate_outputs(len(values), steps)
    observations = np.empty((len(values), steps + 1, 14), dtype=np.int8)
    nll = _simulate_trials(encoded, config.prior, config.confusion, geometry.distances,
                           _prepare_structure(geometry, config.normalize_features), _pack_params(config, params), int(seed),
                           fixations, outputs, observations, _value_transform(config))
    return HierarchicalRun(HierarchicalScore(float(nll), len(values) * steps), fixations,
                            np.full(len(values), steps, dtype=np.int64), *outputs, observations)
