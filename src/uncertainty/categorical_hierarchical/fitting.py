"""Configuration and cached optimization for the independent hierarchical policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from uncertainty.task import TaskGeometry
from .generative import (
    HierarchicalConfig, HierarchicalData, HierarchicalParams, HierarchicalScore,
    _pack_params, _prepare_structure, _replay_trials, _cached_policy_loss_gradient,
    score_model, _value_transform,
)


@dataclass(frozen=True)
class FreeParameter:
    name: str
    lower: float
    upper: float


@dataclass(frozen=True)
class FitConfig:
    free_parameters: tuple[FreeParameter, ...]
    fixed_parameters: Mapping[str, float]
    optimizer: Literal["de_lbfgsb", "profile_de_lbfgsb", "lbfgsb"]
    seed: int
    optimizer_options: Mapping[str, object]
    gamma_lambda: float = 0.0
    rank_lambda: float = 0.0


@dataclass(frozen=True)
class FitResult:
    params: HierarchicalParams
    score: HierarchicalScore
    free_parameter_names: tuple[str, ...]
    free_parameter_values: np.ndarray
    fixed_parameters: Mapping[str, float]
    regularization_penalty: float
    ranking_penalty: float
    success: bool
    message: str
    selected_stage: str
    stages: tuple[Mapping[str, object], ...]
    evaluations: int
    belief_replays: int
    seconds: float
    seed: int
    initial_parameter_values: np.ndarray | None = None

    @property
    def objective_value(self) -> float:
        return self.score.exploration_nll + self.regularization_penalty + self.ranking_penalty


def parse_model_config(mapping: Mapping[str, object]) -> HierarchicalConfig:
    expected = {"value_levels", "prior", "confusion_matrix", "path_biases", "node_biases"}
    if not expected.issubset(mapping) or set(mapping) - expected - {"normalize_features"}:
        raise ValueError(f"model configuration requires {sorted(expected)} and optional normalize_features.")
    return HierarchicalConfig(
        np.asarray(mapping["value_levels"]), np.asarray(mapping["prior"]),
        np.asarray(mapping["confusion_matrix"]), tuple(mapping["path_biases"]),
        tuple(mapping["node_biases"]),
        normalize_features=mapping.get("normalize_features", False),
    )


def _packed_names() -> tuple[str, ...]:
    return (
        "q_near", "a_far", "gamma", "beta_path_value", "beta_path_entropy",
        "beta_path_side", "beta_path_branch", "beta_path_leaf", "beta_path_same_side",
        "beta_path_same_branch", "beta_path_same_path", "beta_node_entropy",
        "beta_node_distance", "beta_node_class1", "beta_node_class2", "beta_node_class3",
        "beta_node_tree", "beta_node_descendant", "beta_node_ancestor", "beta_node_same_level",
    )


def parameter_names(model: HierarchicalConfig) -> tuple[str, ...]:
    enabled = {"q_near", "a_far", "gamma", "beta_path_value", "beta_path_entropy", "beta_node_entropy"}
    enabled.update(f"beta_path_{name}" for name in model.path_biases)
    for name in model.node_biases:
        enabled.update((f"beta_node_class{k}" for k in range(1, 4))
                       if name == "class" else (f"beta_node_{name}",))
    return tuple(name for name in _packed_names() if name in enabled)


def parse_fit_config(mapping: Mapping[str, object], model: HierarchicalConfig) -> FitConfig:
    required = {"optimizer", "seed", "optimizer_options", "parameters"}
    if required.difference(mapping) or set(mapping).difference(required | {"regularization"}):
        raise ValueError("fit requires optimizer, seed, optimizer_options and parameters; regularization is optional.")
    optimizer = mapping["optimizer"]
    if optimizer not in {"de_lbfgsb", "profile_de_lbfgsb", "lbfgsb"}:
        raise ValueError("optimizer must be de_lbfgsb, profile_de_lbfgsb or lbfgsb.")
    seed = mapping["seed"]
    if int(seed) != seed or not 0 <= seed < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    regularization = mapping.get("regularization", {})
    if set(regularization).difference({"gamma_lambda", "rank_lambda"}):
        raise ValueError("regularization accepts gamma_lambda and rank_lambda only.")
    gamma_lambda = float(regularization.get("gamma_lambda", 0.0))
    rank_lambda = float(regularization.get("rank_lambda", 0.0))
    if not np.all(np.isfinite([gamma_lambda, rank_lambda])) or min(gamma_lambda, rank_lambda) < 0:
        raise ValueError("regularization coefficients must be finite and nonnegative.")
    names, rules = parameter_names(model), mapping["parameters"]
    if set(rules) != set(names):
        raise ValueError(f"parameter mismatch: missing={set(names) - set(rules)}, inactive={set(rules) - set(names)}.")
    fixed, free = {}, []
    minimum = model.confusion.max() / (1 + model.confusion.max())
    for name in names:
        rule = rules[name]
        if set(rule) == {"fixed"}:
            lower = upper = float(rule["fixed"])
            fixed[name] = lower
        elif set(rule) == {"bounds"}:
            bounds = np.asarray(rule["bounds"], dtype=np.float64)
            if bounds.shape != (2,) or bounds[0] >= bounds[1]:
                raise ValueError(f"{name} requires increasing [lower, upper] bounds.")
            lower, upper = map(float, bounds)
            free.append(FreeParameter(name, lower, upper))
        else:
            raise ValueError(f"{name} requires only fixed or bounds; initial is not supported.")
        if not np.all(np.isfinite([lower, upper])):
            raise ValueError(f"{name} must be finite.")
        if name == "q_near" and not minimum <= lower <= upper <= 1:
            raise ValueError("q_near must make the true category at least as likely as each error.")
        if name == "a_far" and not 0 <= lower <= upper <= 1:
            raise ValueError("a_far must lie in [0,1].")
        if name == "gamma" and lower <= 0:
            raise ValueError("gamma must be positive.")
    options = dict(mapping["optimizer_options"])
    _optimizer_options(options)
    return FitConfig(tuple(free), fixed, optimizer, int(seed), options, gamma_lambda, rank_lambda)


def generate_lbfgsb_starts(fit: FitConfig, count: int) -> np.ndarray:
    """Paired LHS starts: small/full policy weights share observation parameters."""
    if int(count) != count or count < 1:
        raise ValueError("start count must be a positive integer.")
    count = int(count)
    starts = np.empty((count, len(fit.free_parameters)), dtype=np.float64)
    if not fit.free_parameters:
        return starts
    unit = qmc.LatinHypercube(d=len(fit.free_parameters), seed=fit.seed).random((count + 1) // 2)
    for column, parameter in enumerate(fit.free_parameters):
        lower, upper = parameter.lower, parameter.upper
        sample = unit[:, column]
        full = lower + (upper - lower) * sample
        if parameter.name == "gamma":
            full = np.exp(np.log(lower) + (np.log(upper) - np.log(lower)) * sample)
        if parameter.name.startswith("beta_"):
            # If bounds exclude [-2, 2], the nearest permitted boundary is the small start.
            small_lower, small_upper = np.clip([-2.0, 2.0], lower, upper)
            small = small_lower + (small_upper - small_lower) * sample
        else:
            small = full
        starts[0::2, column] = small
        starts[1::2, column] = full[:count // 2]
    return starts


def decode_parameters(values: np.ndarray, model: HierarchicalConfig, fit: FitConfig) -> HierarchicalParams:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(fit.free_parameters),) or not np.all(np.isfinite(values)):
        raise ValueError("free parameter vector has the wrong shape or nonfinite values.")
    decoded = dict(fit.fixed_parameters)
    decoded.update((p.name, float(value)) for p, value in zip(fit.free_parameters, values, strict=True))
    if "class" in model.node_biases:
        decoded["beta_node_class"] = tuple(decoded.pop(f"beta_node_class{k}") for k in range(1, 4))
    return HierarchicalParams(**decoded)


def exploration_objective(values: np.ndarray, data: HierarchicalData, geometry: TaskGeometry,
                           model: HierarchicalConfig, fit: FitConfig) -> float:
    params = decode_parameters(values, model, fit)
    score = score_model(data, geometry, model, params, include_ranking=fit.rank_lambda > 0)
    return (score.exploration_nll + (fit.rank_lambda * score.ranking_loss if fit.rank_lambda > 0 else 0)
            + score.prediction_count * fit.gamma_lambda * params.gamma)


def _optimizer_options(options):
    de_names = {"population_init": "init", "population_size": "popsize", "de_maxiter": "maxiter",
                "de_tolerance": "tol", "de_absolute_tolerance": "atol",
                "mutation": "mutation", "recombination": "recombination"}
    local_names = {"lbfgsb_maxiter": "maxiter", "ftol": "ftol", "gtol": "gtol", "maxfun": "maxfun", "maxls": "maxls"}
    unknown = set(options).difference(set(de_names) | set(local_names) | {"policy_starts"})
    if unknown:
        raise ValueError(f"unknown optimizer options: {sorted(unknown)}.")
    starts = options.get("policy_starts", 5)
    if int(starts) != starts or starts < 1:
        raise ValueError("policy_starts must be a positive integer.")
    de = {"workers": 1, "updating": "immediate", "polish": False}
    de.update((target, options[source]) for source, target in de_names.items() if source in options)
    local = {target: options[source] for source, target in local_names.items() if source in options}
    return de, local, int(starts)


def _prepare_objective(data, geometry, model, fit):
    """Keep one feature cache; finite-difference probes use a separate replay buffer."""
    structure = _prepare_structure(geometry, model.normalize_features)
    value_transform = _value_transform(model)
    count = int(data.lengths.sum())
    features = (np.empty((count, 8, 2)), np.empty((count, 14)),
                np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64))
    indices = np.array([_packed_names().index(p.name) for p in fit.free_parameters], dtype=np.int64)
    observation_indices = np.flatnonzero(indices < 3)
    cached_observation = None
    statistics = {"evaluations": 0, "belief_replays": 0}

    def evaluate(values, with_gradient=False, *, policy_only=False):
        nonlocal cached_observation
        packed = _pack_params(model, decode_parameters(values, model, fit))
        observation = tuple(packed[:3])
        if observation != cached_observation:
            _replay_trials(data.value_indices, data.fixations, data.lengths, model.prior,
                           model.confusion, geometry.distances, structure, packed, False,
                           features=features, compute_score=False, value_transform=value_transform)
            cached_observation = observation
            statistics["belief_replays"] += 1
        nll, ranking, gradient = _cached_policy_loss_gradient(features, structure, packed, fit.rank_lambda, with_gradient)
        statistics["evaluations"] += 1
        base_loss = nll + fit.rank_lambda * ranking
        objective = base_loss + count * fit.gamma_lambda * packed[2]
        if not with_gradient:
            return float(objective)
        gradient = gradient[indices]
        for index in (() if policy_only else observation_indices):
            value, parameter = values[index], fit.free_parameters[index]
            step = np.sqrt(np.finfo(float).eps) * max(1.0, abs(value))
            direction = 1 if parameter.upper - value >= value - parameter.lower else -1
            shifted = min(parameter.upper, value + step) if direction > 0 else max(parameter.lower, value - step)
            perturbed = np.array(values, copy=True, dtype=np.float64)
            perturbed[index] = shifted
            probe_params = _pack_params(model, decode_parameters(perturbed, model, fit))
            probe_nll, probe_rank = _replay_trials(
                data.value_indices, data.fixations, data.lengths, model.prior, model.confusion,
                geometry.distances, structure, probe_params, fit.rank_lambda > 0,
                value_transform=value_transform)
            gradient[index] = (probe_nll + fit.rank_lambda * probe_rank - base_loss) / (shifted - value)
            if indices[index] == 2:
                gradient[index] += count * fit.gamma_lambda
            statistics["belief_replays"] += 1
            statistics["evaluations"] += 1
        return float(objective), gradient

    return evaluate, statistics


def _prepare_profile_objective(evaluate, fit, local_options, start_count):
    """Fix the policy starts once, not as a function of outer evaluation order."""
    observation = np.array([i for i, p in enumerate(fit.free_parameters)
                            if p.name in {"q_near", "a_far", "gamma"}], dtype=np.int64)
    policy = np.array([i for i in range(len(fit.free_parameters)) if i not in observation], dtype=np.int64)
    bounds = np.array([(p.lower, p.upper) for p in fit.free_parameters], dtype=np.float64)
    policy_bounds = bounds[policy]
    rng = np.random.default_rng(fit.seed)
    starts = np.empty((start_count, len(policy)))
    starts[0] = np.clip(0.0, policy_bounds[:, 0], policy_bounds[:, 1])
    starts[1:] = rng.uniform(policy_bounds[:, 0], policy_bounds[:, 1], size=starts[1:].shape)
    best = {"objective": np.inf, "values": None, "success": False,
            "message": "", "inner_calls": 0, "inner_failures": 0}

    def profile(observation_values):
        complete = np.empty(len(fit.free_parameters))
        complete[observation] = observation_values
        local_best, local_values, local_success, local_message = np.inf, None, False, ""

        def local_objective(policy_values):
            complete[policy] = policy_values
            # Observation coordinates are held fixed: only the analytic policy gradient is needed.
            value, gradient = evaluate(complete, True, policy_only=True)
            return value, gradient[policy]

        for start in starts:
            initial, _ = local_objective(start)
            if initial < local_best:
                local_best, local_values = initial, complete.copy()
                local_success, local_message = False, "initial policy point"
            result = minimize(local_objective, start.copy(), jac=True, method="L-BFGS-B",
                              bounds=policy_bounds, options=local_options)
            best["inner_calls"] += 1
            best["inner_failures"] += not bool(result.success)
            if np.isfinite(result.fun) and result.fun <= local_best:
                complete[policy] = result.x
                local_best, local_values = float(result.fun), complete.copy()
                local_success, local_message = bool(result.success), str(result.message)
        if local_best < best["objective"]:
            best.update(objective=local_best, values=local_values, success=local_success, message=local_message)
        return local_best

    return profile, observation, best


def fit_exploration(data: HierarchicalData, geometry: TaskGeometry,
                    model: HierarchicalConfig, fit: FitConfig, *,
                    initial_values: np.ndarray | None = None) -> FitResult:
    """Fit one start with L-BFGS-B, optionally preceded by joint or profile DE."""
    started = perf_counter()
    evaluate, statistics = _prepare_objective(data, geometry, model, fit)
    de_options, local_options, start_count = _optimizer_options(fit.optimizer_options)
    bounds = [(p.lower, p.upper) for p in fit.free_parameters]
    if fit.optimizer == "lbfgsb":
        initial_values = (generate_lbfgsb_starts(fit, 1)[0] if initial_values is None
                          else np.array(initial_values, dtype=np.float64, copy=True))
        if (initial_values.shape != (len(bounds),) or not np.all(np.isfinite(initial_values))
                or any(not lower <= value <= upper for value, (lower, upper) in zip(initial_values, bounds))):
            raise ValueError("initial_values must contain one finite in-bounds value per free parameter.")
    elif initial_values is not None:
        raise ValueError("initial_values is only used by the lbfgsb optimizer.")
    observation_count = sum(p.name in {"q_near", "a_far", "gamma"} for p in fit.free_parameters)
    policy_count = len(bounds) - observation_count
    stages = []
    values, selected, success, message = np.empty(0), "fixed", True, "all parameters fixed"
    if not bounds:
        best_loss = evaluate(values)
    else:
        stage_start = perf_counter()
        use_profile = policy_count > 0 and (observation_count == 0 or fit.optimizer == "profile_de_lbfgsb")
        if fit.optimizer == "lbfgsb":
            values = initial_values.copy()
            best_loss = evaluate(values)
            selected, success, message = "initial", False, "initial point; optimization not yet converged"
            details = {}
        elif use_profile:
            profile, observation, best = _prepare_profile_objective(evaluate, fit, local_options, start_count)
            if observation.size:
                result = differential_evolution(profile, [bounds[i] for i in observation], seed=fit.seed, **de_options)
                selected = "profile_de"
                success = bool(result.success) and best["success"]
                message = f"DE: {result.message}; policy: {best['message']}"
            else:
                profile(np.empty(0))
                selected, success, message = "policy_multistart", best["success"], best["message"]
            values, best_loss = best["values"].copy(), float(best["objective"])
            details = {"inner_calls": best["inner_calls"], "inner_failures": best["inner_failures"]}
            if observation.size:
                details["de_success"] = bool(result.success)
                details["de_message"] = str(result.message)
        else:
            result = differential_evolution(evaluate, bounds, seed=fit.seed, **de_options)
            values, best_loss = np.asarray(result.x), float(result.fun)
            selected, success, message = "de", bool(result.success), str(result.message)
            details = {}
        stages.append({"name": selected, "success": success, "message": message,
                       "objective_value": best_loss, "seconds": perf_counter() - stage_start, **details})
        stage_start = perf_counter()
        result = minimize(lambda x: evaluate(x, True), values, jac=True, method="L-BFGS-B",
                          bounds=bounds, options=local_options)
        stages.append({"name": "lbfgsb", "success": bool(result.success), "message": str(result.message),
                       "objective_value": float(result.fun), "seconds": perf_counter() - stage_start})
        if np.isfinite(result.fun) and result.fun <= best_loss:
            values, selected = np.asarray(result.x), "lbfgsb"
            success, message = bool(result.success), str(result.message)
    params = decode_parameters(values, model, fit)
    score = score_model(data, geometry, model, params, include_ranking=fit.rank_lambda > 0)
    return FitResult(
        params, score, tuple(p.name for p in fit.free_parameters), values.copy(), dict(fit.fixed_parameters),
        score.prediction_count * fit.gamma_lambda * params.gamma,
        fit.rank_lambda * score.ranking_loss if fit.rank_lambda > 0 else 0.0,
        bool(success), message, selected, tuple(stages), statistics["evaluations"] + 1,
        statistics["belief_replays"] + 1, perf_counter() - started, fit.seed,
        initial_values,
    )
