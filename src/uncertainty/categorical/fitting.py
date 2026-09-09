"""Configuration parsing and DE plus L-BFGS-B fitting for the categorical model."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

from uncertainty.task import TaskGeometry, relative_direction_features

from .generative import (
    CategoricalConfig,
    CategoricalData,
    CategoricalParams,
    CategoricalScore,
    score_model,
    _prepare_score,
    _prepare_policy_features,
    _pack_biases,
    _pack_params,
    _policy_bias_jacobian,
    _cached_policy_score,
    _switch_feature_table,
    _prediction_switch_values,
    _class_time_table,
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
    accuracy_lambda: float = 0.0
    accuracy_tau: float = 0.02


@dataclass(frozen=True)
class FitResult:
    params: CategoricalParams
    score: CategoricalScore
    free_parameter_names: tuple[str, ...]
    free_parameter_values: np.ndarray
    fixed_parameters: Mapping[str, float]
    success: bool
    message: str
    evaluations: int
    seed: int
    regularization_penalty: float = 0.0
    converged: bool | None = None
    de_converged: bool | None = None
    lbfgsb_converged: bool | None = None
    de_message: str | None = None
    lbfgsb_message: str | None = None
    selected_stage: str | None = None
    accuracy_penalty: float = 0.0
    initial_parameter_values: np.ndarray | None = None

    @property
    def objective_value(self) -> float:
        return self.score.exploration_nll + self.regularization_penalty + self.accuracy_penalty


def parse_model_config(mapping: Mapping[str, object]) -> CategoricalConfig:
    """Build a strict categorical configuration from a YAML-derived mapping."""
    required = {"value_levels", "prior", "confusion_matrix", "enabled_biases"}
    missing = required.difference(mapping)
    extra = set(mapping).difference(required | {
        "path_information", "normalize_features", "switch_mode", "switch_center", "switch_tau",
        "forgetting", "separate_first_biases", "class_mode", "class_probabilities"})
    if missing:
        raise ValueError(f"categorical model configuration is missing: {sorted(missing)}.")
    if extra:
        raise ValueError(f"categorical model configuration has unknown fields: {sorted(extra)}.")
    path_information = mapping.get("path_information", False)
    if not isinstance(path_information, bool):
        raise TypeError("path_information must be true or false.")

    raw_biases = mapping["enabled_biases"]
    if isinstance(raw_biases, str):
        biases = (
            ()
            if raw_biases.strip().lower() in {"", "none"}
            else tuple(name.strip().lower() for name in raw_biases.split(",") if name.strip())
        )
    else:
        try:
            biases = tuple(str(name).strip().lower() for name in raw_biases)  # type: ignore[union-attr]
        except TypeError as exc:
            raise TypeError("enabled_biases must be a sequence or comma-separated string.") from exc
    return CategoricalConfig(
        value_levels=np.asarray(mapping["value_levels"], dtype=np.float64),
        prior=np.asarray(mapping["prior"], dtype=np.float64),
        confusion=np.asarray(mapping["confusion_matrix"], dtype=np.float64),
        enabled_biases=biases,
        path_information=path_information,
        normalize_features=mapping.get("normalize_features", False),
        switch_mode=mapping.get("switch_mode", "static"),
        switch_center=mapping.get("switch_center"),
        switch_tau=mapping.get("switch_tau"),
        forgetting=mapping.get("forgetting", False),
        separate_first_biases=mapping.get("separate_first_biases", False),
        class_mode=mapping.get("class_mode", "fixed"),
        class_probabilities=mapping.get("class_probabilities"),
    )


def parameter_names(model: CategoricalConfig) -> tuple[str, ...]:
    """Return the stable parameter order implied by one categorical model."""
    names = ["q_near", "a_far", "gamma", "beta_value", "beta_uncertainty"]
    if model.forgetting:
        names.insert(3, "retention")
    if model.path_information:
        names.append("beta_path_information")
    bias_names = {
        "distance": ("beta_distance",),
        "side": ("beta_side",),
        "switch": ("beta_switch",),
        "class": (("beta_class1", "beta_class2", "beta_class3")
                  if model.class_mode == "fixed" else ("beta_class_time",)),
        "tree": ("beta_tree",),
        "descendant": ("beta_descendant",),
        "ancestor": ("beta_ancestor",),
        "same_level": ("beta_same_level",),
        "vertical": ("beta_vertical",),
        "relative_vertical": ("beta_relative_vertical",),
        "relative_horizontal": ("beta_relative_horizontal",),
        "target_vertical": ("beta_vertical_left", "beta_vertical_right"),
    }
    for bias in model.enabled_biases:
        names.extend(bias_names[bias])
    if model.separate_first_biases:
        names.extend(("beta_first_distance", "beta_first_side", "beta_first_vertical",
                      "beta_first_class1", "beta_first_class2", "beta_first_class3"))
    return tuple(names)


def _validate_parameter_domain(name: str, lower: float, upper: float, model: CategoricalConfig) -> None:
    if name in {"q_near", "a_far", "retention"} and (lower < 0.0 or upper > 1.0):
        raise ValueError(f"{name} bounds must lie in [0, 1].")
    largest_confusion = float(np.max(model.confusion))
    if name == "q_near" and lower < largest_confusion / (1.0 + largest_confusion):
        raise ValueError("q_near bounds must make the true category at least as likely as every error.")
    if name == "gamma" and lower <= 0.0:
        raise ValueError("gamma bounds must be strictly positive.")
    if name == "beta_path_information" and (lower < 0.0 or upper > 100.0):
        raise ValueError("beta_path_information bounds must lie in [0, 100].")


def parse_fit_config(mapping: Mapping[str, object], model: CategoricalConfig) -> FitConfig:
    """Parse fixed and bounded parameters for the categorical exploration fit."""
    required = {"optimizer", "seed", "optimizer_options", "parameters"}
    missing = required.difference(mapping)
    extra = set(mapping).difference(required | {"regularization"})
    if missing:
        raise ValueError(f"categorical fit configuration is missing: {sorted(missing)}.")
    if extra:
        raise ValueError(f"categorical fit configuration has unknown fields: {sorted(extra)}.")
    optimizer = str(mapping["optimizer"]).lower()
    if optimizer not in {"de_lbfgsb", "profile_de_lbfgsb", "lbfgsb"}:
        raise ValueError("categorical optimizer must be 'de_lbfgsb', 'profile_de_lbfgsb' or 'lbfgsb'.")
    regularization = mapping.get("regularization", {})
    if not isinstance(regularization, Mapping):
        raise TypeError("fit.regularization must be a mapping.")
    if set(regularization).difference({"gamma_lambda", "accuracy_lambda", "accuracy_tau"}):
        raise ValueError(
            "fit.regularization accepts only gamma_lambda, accuracy_lambda and accuracy_tau.")
    gamma_lambda = float(regularization.get("gamma_lambda", 0.0))
    if not np.isfinite(gamma_lambda) or gamma_lambda < 0:
        raise ValueError("gamma_lambda must be finite and nonnegative.")
    accuracy_lambda = float(regularization.get("accuracy_lambda", 0.0))
    accuracy_tau = float(regularization.get("accuracy_tau", 0.02))
    if not np.isfinite(accuracy_lambda) or accuracy_lambda < 0:
        raise ValueError("accuracy_lambda must be finite and nonnegative.")
    if not np.isfinite(accuracy_tau) or accuracy_tau <= 0:
        raise ValueError("accuracy_tau must be finite and positive.")
    rules = mapping["parameters"]
    if not isinstance(rules, Mapping):
        raise TypeError("fit.parameters must be a mapping.")
    expected = parameter_names(model)
    missing_parameters = set(expected).difference(rules)
    extra_parameters = set(rules).difference(expected)
    if missing_parameters:
        raise ValueError(f"parameters are missing: {sorted(missing_parameters)}.")
    if extra_parameters:
        raise ValueError(f"parameters are inactive or unknown: {sorted(extra_parameters)}.")

    free: list[FreeParameter] = []
    fixed: dict[str, float] = {}
    for name in expected:
        rule = rules[name]
        if not isinstance(rule, Mapping):
            raise TypeError(f"parameter {name!r} must be a mapping.")
        if "initial" in rule:
            raise ValueError(f"parameter {name!r}: initial is not supported.")
        has_fixed = "fixed" in rule
        has_bounds = "bounds" in rule
        if has_fixed == has_bounds:
            raise ValueError(f"parameter {name!r} must define exactly one of fixed or bounds.")
        if has_fixed:
            if set(rule) != {"fixed"}:
                raise ValueError(f"fixed parameter {name!r} cannot define other fields.")
            value = float(rule["fixed"])
            if not np.isfinite(value):
                raise ValueError(f"fixed parameter {name!r} must be finite.")
            _validate_parameter_domain(name, value, value, model)
            fixed[name] = value
        else:
            if set(rule) != {"bounds"}:
                raise ValueError(f"free parameter {name!r} accepts only bounds.")
            bounds = np.asarray(rule["bounds"], dtype=np.float64)
            if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
                raise ValueError(f"parameter {name!r} must have two finite increasing bounds.")
            _validate_parameter_domain(name, float(bounds[0]), float(bounds[1]), model)
            free.append(FreeParameter(name, float(bounds[0]), float(bounds[1])))

    options = mapping["optimizer_options"]
    if not isinstance(options, Mapping):
        raise TypeError("optimizer_options must be a mapping.")
    return FitConfig(
        free_parameters=tuple(free),
        fixed_parameters=fixed,
        optimizer=optimizer,
        seed=int(mapping["seed"]),
        optimizer_options=dict(options),
        gamma_lambda=gamma_lambda,
        accuracy_lambda=accuracy_lambda,
        accuracy_tau=accuracy_tau,
    )


def generate_lbfgsb_starts(fit: FitConfig, count: int) -> np.ndarray:
    """Generate independent Latin-hypercube starts across all free parameters."""
    if int(count) != count or count < 1:
        raise ValueError("start count must be a positive integer.")
    count = int(count)
    starts = np.empty((count, len(fit.free_parameters)), dtype=np.float64)
    if not fit.free_parameters:
        return starts
    unit = qmc.LatinHypercube(d=len(fit.free_parameters), seed=fit.seed).random(count)
    for column, parameter in enumerate(fit.free_parameters):
        lower, upper = parameter.lower, parameter.upper
        sample = unit[:, column]
        if parameter.name == "gamma":
            starts[:, column] = np.exp(
                np.log(lower) + (np.log(upper) - np.log(lower)) * sample
            )
        else:
            starts[:, column] = lower + (upper - lower) * sample
    return starts


def _decoded_values(values: np.ndarray, fit: FitConfig) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(fit.free_parameters),):
        raise ValueError(
            f"parameter vector must have shape ({len(fit.free_parameters)},), got {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("optimizer parameter vector must be finite.")
    decoded = {name: float(value) for name, value in fit.fixed_parameters.items()}
    for value, parameter in zip(array, fit.free_parameters, strict=True):
        decoded[parameter.name] = float(value)
    return decoded


def decode_parameters(
    values: np.ndarray,
    model: CategoricalConfig,
    fit: FitConfig,
) -> CategoricalParams:
    """Decode optimizer coordinates into one complete parameter object."""
    decoded = _decoded_values(values, fit)
    enabled = set(model.enabled_biases)
    return CategoricalParams(
        q_near=decoded["q_near"],
        a_far=decoded["a_far"],
        gamma=decoded["gamma"],
        retention=decoded["retention"] if model.forgetting else None,
        beta_value=decoded["beta_value"],
        beta_uncertainty=decoded["beta_uncertainty"],
        beta_path_information=(decoded["beta_path_information"] if model.path_information else None),
        beta_distance=decoded.get("beta_distance") if "distance" in enabled else None,
        beta_side=decoded.get("beta_side") if "side" in enabled else None,
        beta_switch=decoded.get("beta_switch") if "switch" in enabled else None,
        beta_class=(
            (decoded["beta_class1"], decoded["beta_class2"], decoded["beta_class3"])
            if "class" in enabled and model.class_mode == "fixed"
            else None
        ),
        beta_tree=decoded.get("beta_tree") if "tree" in enabled else None,
        beta_descendant=decoded.get("beta_descendant") if "descendant" in enabled else None,
        beta_ancestor=decoded.get("beta_ancestor") if "ancestor" in enabled else None,
        beta_same_level=decoded.get("beta_same_level") if "same_level" in enabled else None,
        beta_vertical=decoded.get("beta_vertical") if "vertical" in enabled else None,
        beta_relative_vertical=decoded.get("beta_relative_vertical") if "relative_vertical" in enabled else None,
        beta_relative_horizontal=decoded.get("beta_relative_horizontal") if "relative_horizontal" in enabled else None,
        beta_vertical_left=decoded.get("beta_vertical_left") if "target_vertical" in enabled else None,
        beta_vertical_right=decoded.get("beta_vertical_right") if "target_vertical" in enabled else None,
        beta_first_distance=decoded.get("beta_first_distance"),
        beta_first_side=decoded.get("beta_first_side"),
        beta_first_vertical=decoded.get("beta_first_vertical"),
        beta_first_class=(tuple(decoded[f"beta_first_class{i}"] for i in range(1, 4))
                          if model.separate_first_biases else None),
        beta_class_time=decoded.get("beta_class_time"),
    )


def exploration_objective(
    values: np.ndarray,
    data: CategoricalData,
    geometry: TaskGeometry,
    model: CategoricalConfig,
    fit: FitConfig,
    *,
    scorer: Callable[[CategoricalParams], CategoricalScore] | None = None,
) -> float:
    """Return NLL + bounded accuracy penalty + gamma penalty."""
    params = decode_parameters(values, model, fit)
    score = (
        score_model(
            data, geometry, model, params,
            include_accuracy=fit.accuracy_lambda > 0,
            accuracy_tau=fit.accuracy_tau,
        )
        if scorer is None
        else scorer(params)
    )
    accuracy_penalty = (
        fit.accuracy_lambda * score.accuracy_loss if fit.accuracy_lambda > 0 else 0.0)
    return score.exploration_nll + score.prediction_count * fit.gamma_lambda * params.gamma + accuracy_penalty


def _de_options(options: Mapping[str, object]) -> dict[str, object]:
    translated: dict[str, object] = {
        "workers": 1,
        "updating": "immediate",
        "polish": False,
    }
    names = {
        "population_init": "init",
        "population_size": "popsize",
        "de_maxiter": "maxiter",
        "de_tolerance": "tol",
        "de_absolute_tolerance": "atol",
        "mutation": "mutation",
        "recombination": "recombination",
    }
    unknown = set(options).difference(names).difference({"lbfgsb_maxiter", "ftol", "gtol", "maxfun", "maxls"})
    if unknown:
        raise ValueError(f"unknown optimizer options: {sorted(unknown)}.")
    for source, target in names.items():
        if source in options:
            translated[target] = options[source]
    return translated


def _lbfgsb_options(options: Mapping[str, object]) -> dict[str, object]:
    translated: dict[str, object] = {}
    if "lbfgsb_maxiter" in options:
        translated["maxiter"] = int(options["lbfgsb_maxiter"])
    for name in ("ftol", "gtol", "maxfun", "maxls"):
        if name in options:
            translated[name] = options[name]
    return translated


def _prepare_local_objective(data, geometry, model, fit, scorer):
    """Cache one observation-parameter tuple; differentiate policy coefficients exactly."""
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    targets = np.ascontiguousarray(data.fixations[active] - 1)
    previous = np.zeros_like(data.fixations)
    previous[:, 1:] = data.fixations[:, :-1]
    current = np.ascontiguousarray(previous[active])
    switch_values = _prediction_switch_values(
        data.fixations, data.lengths, geometry.side, _switch_feature_table(model, data.max_fixations))
    class_table = _class_time_table(model, int(data.lengths.max(initial=0)))
    prediction_steps = np.nonzero(active)[1] if class_table is not None else None
    features = np.empty((targets.size, 14, 3 if model.path_information else 2))
    record = _prepare_score(
        data, geometry, model,
        include_accuracy=fit.accuracy_lambda > 0,
        accuracy_tau=fit.accuracy_tau,
        prediction_features=features,
    )
    biases = _pack_biases(model)
    distances, tree, value_transform = _prepare_policy_features(geometry, model)
    vertical = 0.5 * np.sign(geometry.coordinates[:, 1])
    relative_directions = relative_direction_features()
    bias_jacobian = _policy_bias_jacobian(
        distances, tree,
        geometry.descendants, geometry.ancestors, geometry.same_level,
        geometry.side, vertical, relative_directions, geometry.node_class, biases,
    )
    packed_names = (
        "q_near", "a_far", "gamma", "beta_value", "beta_uncertainty", "beta_distance",
        "beta_side", "beta_switch", "beta_class1", "beta_class2", "beta_class3",
        "beta_tree", "beta_path_information", "beta_descendant", "beta_ancestor",
        "beta_same_level", "retention", "beta_vertical",
        "beta_relative_vertical", "beta_relative_horizontal",
        "beta_first_distance", "beta_first_side", "beta_first_vertical",
        "beta_first_class1", "beta_first_class2", "beta_first_class3",
        "beta_vertical_left", "beta_vertical_right", "beta_class_time",
    )
    indices = np.array([packed_names.index(p.name) for p in fit.free_parameters], dtype=int)
    observation_indices = np.flatnonzero((indices < 3) | (indices == 16))
    cached_observation = None

    def objective_gradient(values):
        nonlocal cached_observation
        params = decode_parameters(values, model, fit)
        observation = (params.q_near, params.a_far, params.gamma, params.retention)
        if observation != cached_observation:
            record(params)
            cached_observation = observation
        nll, accuracy, packed_gradient = _cached_policy_score(
            features, current, targets, distances, tree,
            geometry.descendants, geometry.ancestors, geometry.same_level,
            geometry.side, vertical, relative_directions, geometry.node_class, biases, model.path_information,
            _pack_params(model, params), bias_jacobian,
            fit.accuracy_lambda, fit.accuracy_tau, switch_values, value_transform,
            class_table, prediction_steps,
        )
        objective = (
            nll + targets.size * fit.gamma_lambda * params.gamma
            + fit.accuracy_lambda * accuracy
        )
        gradient = packed_gradient[indices]
        for index in observation_indices:
            parameter = fit.free_parameters[index]
            value = values[index]
            step = 1e-8
            if value + step == value:
                step = np.sqrt(np.finfo(float).eps) * max(1.0, abs(value))
            shifted = value + step
            if shifted > parameter.upper:
                shifted = value - step
                if shifted < parameter.lower:
                    shifted = (parameter.upper if parameter.upper - value >= value - parameter.lower
                               else parameter.lower)
            perturbed = np.array(values, dtype=np.float64, copy=True)
            perturbed[index] = shifted
            # Use the ordinary scorer so probes cannot overwrite the cached base features.
            probe = exploration_objective(perturbed, data, geometry, model, fit, scorer=scorer)
            gradient[index] = (probe - objective) / (shifted - value)
        return objective, gradient

    return objective_gradient


def _prepare_profile_objective(data, geometry, model, fit, scorer):
    """Optimize policy coefficients for each observation and memory model."""
    observation_indices = np.array([
        index for index, parameter in enumerate(fit.free_parameters)
        if parameter.name in {"q_near", "a_far", "gamma", "retention"}
    ], dtype=np.int64)
    if not {"q_near", "a_far", "gamma"}.issubset(
        parameter.name for parameter in fit.free_parameters
    ):
        raise ValueError("profile_de_lbfgsb requires q_near, a_far, and gamma to be free.")
    observation_set = set(observation_indices.tolist())
    policy_indices = np.array([
        index for index in range(len(fit.free_parameters)) if index not in observation_set
    ], dtype=np.int64)
    if not policy_indices.size:
        raise ValueError("profile_de_lbfgsb requires at least one free policy parameter.")
    policy_parameters = tuple(fit.free_parameters[index] for index in policy_indices)
    policy_bounds = [(parameter.lower, parameter.upper) for parameter in policy_parameters]
    policy_start = np.array([np.clip(0.0, lower, upper) for lower, upper in policy_bounds])
    best = {"objective": np.inf, "values": None, "evaluations": 0, "failures": 0, "calls": 0}

    def objective(observation_values: np.ndarray) -> float:
        best["calls"] += 1
        fixed = dict(fit.fixed_parameters)
        fixed.update({
            fit.free_parameters[index].name: float(value)
            for index, value in zip(observation_indices, observation_values, strict=True)
        })
        policy_fit = replace(fit, free_parameters=policy_parameters, fixed_parameters=fixed)
        local = _prepare_local_objective(data, geometry, model, policy_fit, scorer)
        initial_objective, _ = local(policy_start)
        result = minimize(
            local,
            policy_start.copy(),
            method="L-BFGS-B",
            jac=True,
            bounds=policy_bounds,
            options=_lbfgsb_options(fit.optimizer_options),
        )
        use_result = np.isfinite(result.fun) and float(result.fun) <= initial_objective
        policy_values = np.asarray(result.x if use_result else policy_start, dtype=np.float64)
        value = float(result.fun) if use_result else float(initial_objective)
        complete = np.empty(len(fit.free_parameters), dtype=np.float64)
        complete[observation_indices] = observation_values
        complete[policy_indices] = policy_values
        best["evaluations"] += int(result.nfev) + 1
        best["failures"] += not bool(result.success)
        if value < best["objective"]:
            best["objective"] = value
            best["values"] = complete.copy()
        return value

    return objective, observation_indices, best


def fit_exploration(
    data: CategoricalData,
    geometry: TaskGeometry,
    model: CategoricalConfig,
    fit: FitConfig,
    *,
    initial_values: np.ndarray | None = None,
) -> FitResult:
    """Fit one start with L-BFGS-B, optionally preceded by joint or profile DE."""
    bounds = [(parameter.lower, parameter.upper) for parameter in fit.free_parameters]
    if fit.optimizer == "lbfgsb":
        initial_values = (generate_lbfgsb_starts(fit, 1)[0] if initial_values is None
                          else np.array(initial_values, dtype=np.float64, copy=True))
        if (initial_values.shape != (len(bounds),) or not np.all(np.isfinite(initial_values))
                or any(not lower <= value <= upper for value, (lower, upper) in zip(initial_values, bounds))):
            raise ValueError("initial_values must contain one finite in-bounds value per free parameter.")
    elif initial_values is not None:
        raise ValueError("initial_values is only used by the lbfgsb optimizer.")
    scorer = _prepare_score(
        data, geometry, model,
        include_accuracy=fit.accuracy_lambda > 0,
        accuracy_tau=fit.accuracy_tau,
    )
    de_converged = lbfgsb_converged = None
    de_message = lbfgsb_message = None
    selected_stage = "fixed"
    converged = None

    def objective(values: np.ndarray) -> float:
        try:
            return exploration_objective(values, data, geometry, model, fit, scorer=scorer)
        except (FloatingPointError, OverflowError):
            return np.inf

    if not bounds:
        values = np.empty(0, dtype=np.float64)
        score = float(objective(values))
        success = np.isfinite(score)
        message = "all parameters fixed"
        evaluations = 1
    else:
        profile = None
        if fit.optimizer == "lbfgsb":
            _de_options(fit.optimizer_options)  # Validate the shared option names without running DE.
            values = initial_values.copy()
            best_objective = float(objective(values))
            success, converged = False, False
            selected_stage, message = "initial", "initial point; optimization not yet converged"
            evaluations = 1
        elif fit.optimizer == "profile_de_lbfgsb":
            profile_objective, observation_indices, profile = _prepare_profile_objective(
                data, geometry, model, fit, scorer
            )
            global_result = differential_evolution(
                profile_objective,
                [bounds[index] for index in observation_indices],
                seed=fit.seed,
                **_de_options(fit.optimizer_options),
            )
            profile_objective(np.asarray(global_result.x, dtype=np.float64))
            values = np.asarray(profile["values"], dtype=np.float64)
            best_objective = float(profile["objective"])
        else:
            global_result = differential_evolution(
                objective,
                bounds,
                seed=fit.seed,
                **_de_options(fit.optimizer_options),
            )
            values = np.asarray(global_result.x, dtype=np.float64)
            best_objective = float(global_result.fun)
        if fit.optimizer != "lbfgsb":
            success = bool(global_result.success) or np.isfinite(best_objective)
            message = f"DE: {global_result.message}"
            if profile is not None:
                message += f"; profile inner failures: {profile['failures']}"
            evaluations = int(profile["evaluations"]) if profile is not None else int(global_result.nfev)
            de_converged = bool(global_result.success)
            de_message = str(global_result.message)
            selected_stage, converged = "de", de_converged

        local_result = minimize(
            _prepare_local_objective(data, geometry, model, fit, scorer),
            values,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options=_lbfgsb_options(fit.optimizer_options),
        )
        observation_count = sum(p.name in {"q_near", "a_far", "gamma"} for p in fit.free_parameters)
        evaluations += int(local_result.nfev) * (1 + observation_count)
        lbfgsb_converged = bool(local_result.success)
        lbfgsb_message = str(local_result.message)
        if np.isfinite(local_result.fun) and float(local_result.fun) <= best_objective:
            values = np.asarray(local_result.x, dtype=np.float64)
            best_objective = float(local_result.fun)
            success = (lbfgsb_converged if fit.optimizer == "lbfgsb"
                       else bool(local_result.success) or np.isfinite(best_objective))
            selected_stage, converged = "lbfgsb", lbfgsb_converged
        message += f"; L-BFGS-B: {local_result.message}"

    params = decode_parameters(values, model, fit)
    score = scorer(params)
    return FitResult(
        params=params,
        score=score,
        free_parameter_names=tuple(parameter.name for parameter in fit.free_parameters),
        free_parameter_values=values.copy(),
        fixed_parameters=dict(fit.fixed_parameters),
        success=bool(success),
        message=message,
        evaluations=evaluations,
        seed=fit.seed,
        regularization_penalty=score.prediction_count * fit.gamma_lambda * params.gamma,
        converged=converged,
        de_converged=de_converged,
        lbfgsb_converged=lbfgsb_converged,
        de_message=de_message,
        lbfgsb_message=lbfgsb_message,
        selected_stage=selected_stage,
        accuracy_penalty=(
            fit.accuracy_lambda * score.accuracy_loss if fit.accuracy_lambda > 0 else 0.0),
        initial_parameter_values=initial_values,
    )


__all__ = [
    "FitConfig",
    "FitResult",
    "FreeParameter",
    "decode_parameters",
    "exploration_objective",
    "fit_exploration",
    "generate_lbfgsb_starts",
    "parameter_names",
    "parse_fit_config",
    "parse_model_config",
]
