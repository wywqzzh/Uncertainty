"""Parameter configuration and optimization for the descriptive model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import differential_evolution, minimize

from uncertainty.task import TaskGeometry, TrialBatch, validate_batch
from .generative import (
    ChoiceParams, ExplorationParams, ModelConfig, ModelParams, ModelRun, ModelScore,
    StoppingParams, run_model, score_choice, score_model, score_stopping,
)


@dataclass(frozen=True)
class FreeParameter:
    name: str
    lower: float
    upper: float
    transform: Literal["identity", "log"]


@dataclass(frozen=True)
class FitConfig:
    stage: Literal["exploration", "stopping", "choice"]
    free_parameters: tuple[FreeParameter, ...]
    fixed_parameters: Mapping[str, float]
    optimizer: Literal["lbfgsb", "de", "de_lbfgsb", "cmaes"]
    seed: int
    restarts: int
    optimizer_options: Mapping[str, object]


@dataclass(frozen=True)
class FitResult:
    params: ModelParams
    score: ModelScore
    free_parameter_names: tuple[str, ...]
    free_parameter_values: np.ndarray
    fixed_parameters: Mapping[str, float]
    success: bool
    message: str
    evaluations: int
    seed: int


def parse_model_config(mapping: Mapping[str, object]) -> ModelConfig:
    """Build a strict model configuration from a YAML-derived mapping."""
    required = {
        "prior_mean", "prior_std", "sigma_max_cap", "policy",
        "lookahead_objective", "forgetting", "enabled_biases",
    }
    missing = required.difference(mapping)
    extra = set(mapping).difference(required)
    if missing:
        raise ValueError(f"model configuration is missing: {sorted(missing)}.")
    if extra:
        raise ValueError(f"model configuration has unknown fields: {sorted(extra)}.")
    raw_biases = mapping["enabled_biases"]
    if isinstance(raw_biases, str):
        biases = () if raw_biases.strip().lower() in {"", "none"} else tuple(
            name.strip().lower() for name in raw_biases.split(",") if name.strip()
        )
    else:
        try:
            biases = tuple(str(name).lower() for name in raw_biases)  # type: ignore[union-attr]
        except TypeError as exc:
            raise TypeError("enabled_biases must be a sequence or comma-separated string.") from exc
    raw_objective = mapping["lookahead_objective"]
    objective = None if raw_objective is None else str(raw_objective).lower()
    forgetting = mapping["forgetting"]
    if not isinstance(forgetting, (bool, np.bool_)):
        raise TypeError("forgetting must be a boolean.")
    return ModelConfig(
        prior_mean=float(mapping["prior_mean"]),
        prior_std=float(mapping["prior_std"]),
        sigma_max_cap=float(mapping["sigma_max_cap"]),
        policy=str(mapping["policy"]).lower(),  # type: ignore[arg-type]
        lookahead_objective=objective,  # type: ignore[arg-type]
        forgetting=bool(forgetting),
        enabled_biases=biases,
    )


def _exploration_parameter_names(model: ModelConfig) -> tuple[str, ...]:
    names = ["log_sigma_min", "sigma_max_fraction", "gamma"]
    if model.policy == "direct":
        names.extend(("beta_value", "beta_uncertainty"))
    else:
        names.append("beta_lookahead")
        if model.lookahead_objective == "sigma_confidence":
            names.extend(("beta_path_value", "beta_path_uncertainty"))
    if model.forgetting:
        names.append("retention")
    bias_names = {
        "distance": ("beta_distance",), "side": ("beta_side",),
        "switch": ("beta_switch",),
        "class": ("beta_class1", "beta_class2", "beta_class3"),
        "tree": ("beta_tree",),
    }
    for bias in model.enabled_biases:
        names.extend(bias_names[bias])
    return tuple(names)


def _stage_parameter_names(model: ModelConfig, stage: str) -> tuple[str, ...]:
    if stage == "exploration":
        return _exploration_parameter_names(model)
    if stage == "stopping":
        return ("threshold", "sensitivity")
    if stage == "choice":
        return ("beta_choice_value", "beta_choice_uncertainty")
    raise ValueError("stage must be 'exploration', 'stopping', or 'choice'.")


def parse_fit_config(
    mapping: Mapping[str, object],
    model: ModelConfig,
    stage: Literal["exploration", "stopping", "choice"] = "exploration",
) -> FitConfig:
    """Parse fixed/bounded parameters without per-parameter initial values."""
    required_fields = {"optimizer", "seed", "restarts", "optimizer_options", "parameters"}
    missing_fields = required_fields.difference(mapping)
    extra_fields = set(mapping).difference(required_fields)
    if missing_fields:
        raise ValueError(f"fit configuration is missing: {sorted(missing_fields)}.")
    if extra_fields:
        raise ValueError(f"fit configuration has unknown fields: {sorted(extra_fields)}.")
    optimizer = str(mapping["optimizer"]).lower()
    if optimizer not in {"lbfgsb", "de", "de_lbfgsb", "cmaes"}:
        raise ValueError(f"unknown optimizer: {optimizer!r}.")
    restarts = int(mapping["restarts"])
    if restarts < 1:
        raise ValueError("restarts must be at least one.")
    if optimizer == "de_lbfgsb" and restarts != 1:
        raise ValueError("de_lbfgsb requires restarts=1; use independent fit seeds instead.")

    rules = mapping["parameters"]
    if not isinstance(rules, Mapping):
        raise TypeError("fit.parameters must be a mapping.")
    expected = _stage_parameter_names(model, stage)
    if stage == "choice" and "beta_choice_side" in rules:
        expected += ("beta_choice_side",)
    missing = set(expected).difference(rules)
    extra = set(rules).difference(expected)
    if missing:
        raise ValueError(f"parameters are missing: {sorted(missing)}.")
    if extra:
        raise ValueError(f"parameters are inactive or unknown: {sorted(extra)}.")

    free: list[FreeParameter] = []
    fixed: dict[str, float] = {}
    for name in expected:
        rule = rules[name]
        if not isinstance(rule, Mapping):
            raise TypeError(f"parameter {name!r} must be a mapping.")
        if "initial" in rule:
            raise ValueError(f"parameter {name!r}: initial has been removed.")
        has_fixed, has_bounds = "fixed" in rule, "bounds" in rule
        if has_fixed == has_bounds:
            raise ValueError(f"parameter {name!r} must define exactly one of fixed or bounds.")
        if has_fixed:
            if set(rule) != {"fixed"}:
                raise ValueError(f"fixed parameter {name!r} cannot define other fields.")
            value = float(rule["fixed"])
            if not np.isfinite(value):
                raise ValueError(f"fixed parameter {name!r} must be finite.")
            fixed[name] = value
            continue
        if set(rule).difference({"bounds", "transform"}):
            raise ValueError(f"free parameter {name!r} has unknown fields.")
        bounds = np.asarray(rule["bounds"], dtype=np.float64)
        if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
            raise ValueError(f"parameter {name!r} must have two finite increasing bounds.")
        transform = str(rule.get("transform", "identity")).lower()
        if transform not in {"identity", "log"}:
            raise ValueError(f"parameter {name!r} has invalid transform {transform!r}.")
        free.append(
            FreeParameter(
                name=name,
                lower=float(bounds[0]),
                upper=float(bounds[1]),
                transform=transform,
            )
        )

    options = mapping["optimizer_options"]
    if not isinstance(options, Mapping):
        raise TypeError("optimizer_options must be a mapping.")
    return FitConfig(
        stage=stage,
        free_parameters=tuple(free),
        fixed_parameters=fixed,
        optimizer=optimizer,  # type: ignore[arg-type]
        seed=int(mapping["seed"]),
        restarts=restarts,
        optimizer_options=dict(options),
    )


def _decoded_values(values: np.ndarray, fit: FitConfig) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(fit.free_parameters),):
        raise ValueError(f"parameter vector must have shape ({len(fit.free_parameters)},), got {array.shape}.")
    decoded = {name: float(value) for name, value in fit.fixed_parameters.items()}
    for raw, parameter in zip(array, fit.free_parameters, strict=True):
        if not np.isfinite(raw):
            raise ValueError("optimizer parameter vector must be finite.")
        decoded[parameter.name] = float(np.exp(raw) if parameter.transform == "log" else raw)
    return decoded


def decode_parameters(values: np.ndarray, model: ModelConfig, fit: FitConfig) -> ModelParams:
    """Decode exploration optimizer coordinates into interpretable parameters."""
    if fit.stage != "exploration":
        raise ValueError("decode_parameters requires an exploration FitConfig.")
    decoded = _decoded_values(values, fit)
    log_sigma_min = decoded["log_sigma_min"]
    fraction = decoded["sigma_max_fraction"]
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("sigma_max_fraction must be in [0, 1].")
    sigma_min = float(np.exp(log_sigma_min))
    if sigma_min > model.sigma_max_cap:
        raise ValueError("sigma_min exceeds sigma_max_cap.")
    sigma_max = float(np.exp(log_sigma_min + fraction * (np.log(model.sigma_max_cap) - log_sigma_min)))
    enabled = set(model.enabled_biases)
    exploration = ExplorationParams(
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        gamma=decoded["gamma"],
        retention=decoded.get("retention"),
        beta_value=decoded.get("beta_value"),
        beta_uncertainty=decoded.get("beta_uncertainty"),
        beta_lookahead=decoded.get("beta_lookahead"),
        beta_path_value=decoded.get("beta_path_value"),
        beta_path_uncertainty=decoded.get("beta_path_uncertainty"),
        beta_distance=decoded.get("beta_distance") if "distance" in enabled else None,
        beta_side=decoded.get("beta_side") if "side" in enabled else None,
        beta_switch=decoded.get("beta_switch") if "switch" in enabled else None,
        beta_class=(decoded["beta_class1"], decoded["beta_class2"], decoded["beta_class3"])
        if "class" in enabled else None,
        beta_tree=decoded.get("beta_tree") if "tree" in enabled else None,
    )
    return ModelParams(exploration=exploration, stopping=None, choice=None)


def exploration_objective(
    values: np.ndarray,
    batch: TrialBatch,
    geometry: TaskGeometry,
    model: ModelConfig,
    fit: FitConfig,
) -> float:
    """Return exploration NLL for one optimizer parameter vector."""
    params = decode_parameters(values, model, fit)
    return score_model(batch, geometry, model, params).exploration_nll


def _bounds(fit: FitConfig) -> list[tuple[float, float]]:
    return [(parameter.lower, parameter.upper) for parameter in fit.free_parameters]


def _lbfgsb_options(options: Mapping[str, object]) -> dict[str, object]:
    translated: dict[str, object] = {}
    if "lbfgsb_maxiter" in options:
        translated["maxiter"] = int(options["lbfgsb_maxiter"])
    for name in ("ftol", "gtol", "maxfun", "maxls"):
        if name in options:
            translated[name] = options[name]
    return translated


def _de_options(options: Mapping[str, object]) -> dict[str, object]:
    translated: dict[str, object] = {"workers": 1, "updating": "immediate", "polish": False}
    names = {
        "population_init": "init", "population_size": "popsize",
        "de_maxiter": "maxiter", "de_tolerance": "tol",
        "de_absolute_tolerance": "atol", "mutation": "mutation",
        "recombination": "recombination",
    }
    for source, target in names.items():
        if source in options:
            translated[target] = options[source]
    return translated


def _random_start(rng: np.random.Generator, bounds: list[tuple[float, float]]) -> np.ndarray:
    lower = np.asarray([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.asarray([bound[1] for bound in bounds], dtype=np.float64)
    return rng.uniform(lower, upper)


def _optimize(objective, fit: FitConfig) -> tuple[np.ndarray, float, bool, str, int]:
    bounds = _bounds(fit)
    if not bounds:
        values = np.empty(0, dtype=np.float64)
        return values, float(objective(values)), True, "all parameters fixed", 1
    best_x: np.ndarray | None = None
    best_value, best_success = np.inf, False
    best_message, evaluations = "no valid optimization result", 0
    restart_count = 1 if fit.optimizer == "de_lbfgsb" else fit.restarts
    for restart in range(restart_count):
        restart_seed = int(fit.seed) + restart
        if fit.optimizer in {"de", "de_lbfgsb"}:
            result = differential_evolution(objective, bounds, seed=restart_seed, **_de_options(fit.optimizer_options))
            candidate_x, candidate_value = np.asarray(result.x, dtype=np.float64), float(result.fun)
            candidate_success, message = bool(result.success) or np.isfinite(candidate_value), str(result.message)
            evaluations += int(result.nfev)
            if fit.optimizer == "de_lbfgsb":
                local = minimize(objective, candidate_x, method="L-BFGS-B", bounds=bounds, options=_lbfgsb_options(fit.optimizer_options))
                evaluations += int(local.nfev)
                if np.isfinite(local.fun) and float(local.fun) <= candidate_value:
                    candidate_x, candidate_value = np.asarray(local.x, dtype=np.float64), float(local.fun)
                    candidate_success = bool(local.success) or np.isfinite(candidate_value)
                    message = f"DE: {message}; L-BFGS-B: {local.message}"
        elif fit.optimizer == "lbfgsb":
            rng = np.random.default_rng(restart_seed)
            result = minimize(objective, _random_start(rng, bounds), method="L-BFGS-B", bounds=bounds, options=_lbfgsb_options(fit.optimizer_options))
            candidate_x, candidate_value = np.asarray(result.x, dtype=np.float64), float(result.fun)
            candidate_success, message = bool(result.success) or np.isfinite(candidate_value), str(result.message)
            evaluations += int(result.nfev)
        else:
            try:
                import cma
            except ImportError as exc:
                raise ImportError("optimizer='cmaes' requires the optional cma package.") from exc
            rng = np.random.default_rng(restart_seed)
            start = _random_start(rng, bounds)
            span = np.asarray([upper - lower for lower, upper in bounds], dtype=np.float64)
            sigma_fraction = float(fit.optimizer_options.get("sigma_fraction", 0.25))
            cma_options = {"bounds": [[b[0] for b in bounds], [b[1] for b in bounds]], "seed": restart_seed, "verbose": -9}
            if "cma_maxiter" in fit.optimizer_options:
                cma_options["maxiter"] = int(fit.optimizer_options["cma_maxiter"])
            strategy = cma.CMAEvolutionStrategy(start.tolist(), sigma_fraction * float(np.mean(span)), cma_options)
            while not strategy.stop():
                candidates = strategy.ask()
                losses = [float(objective(np.asarray(candidate, dtype=np.float64))) for candidate in candidates]
                evaluations += len(losses)
                strategy.tell(candidates, losses)
            candidate_x, candidate_value = np.asarray(strategy.result.xbest, dtype=np.float64), float(strategy.result.fbest)
            candidate_success, message = np.isfinite(candidate_value), str(strategy.stop())
        if np.isfinite(candidate_value) and candidate_value < best_value:
            best_x, best_value = candidate_x.copy(), candidate_value
            best_success, best_message = candidate_success, message
    if best_x is None:
        raise RuntimeError("optimization did not produce a finite result.")
    return best_x, best_value, best_success, best_message, evaluations


def fit_exploration(batch: TrialBatch, geometry: TaskGeometry, model: ModelConfig, fit: FitConfig) -> FitResult:
    """Fit exploration parameters by repeatedly scoring the generative model."""
    if fit.stage != "exploration":
        raise ValueError("fit_exploration requires an exploration FitConfig.")
    validate_batch(batch, geometry)
    def objective(values: np.ndarray) -> float:
        try:
            return exploration_objective(values, batch, geometry, model, fit)
        except (FloatingPointError, OverflowError, ValueError):
            return np.inf
    values, _, success, message, evaluations = _optimize(objective, fit)
    params = decode_parameters(values, model, fit)
    return FitResult(params, score_model(batch, geometry, model, params), tuple(p.name for p in fit.free_parameters), values, dict(fit.fixed_parameters), success, message, evaluations, fit.seed)


def _stopping_params(values: np.ndarray, fit: FitConfig) -> StoppingParams:
    decoded = _decoded_values(values, fit)
    return StoppingParams(decoded["threshold"], decoded["sensitivity"])


def _choice_params(values: np.ndarray, fit: FitConfig) -> ChoiceParams:
    decoded = _decoded_values(values, fit)
    return ChoiceParams(
        beta_value=decoded["beta_choice_value"],
        beta_uncertainty=decoded["beta_choice_uncertainty"],
        beta_side=decoded.get("beta_choice_side"),
    )


def _stage_result(base: ModelParams, run: ModelRun, geometry: TaskGeometry, fit: FitConfig) -> FitResult:
    if fit.stage == "stopping":
        objective = lambda values: score_stopping(run, _stopping_params(values, fit))
    elif fit.stage == "choice":
        objective = lambda values: score_choice(run, geometry, _choice_params(values, fit))
    else:
        raise ValueError("stage result requires stopping or choice FitConfig.")
    values, loss, success, message, evaluations = _optimize(objective, fit)
    stopping = _stopping_params(values, fit) if fit.stage == "stopping" else base.stopping
    choice = _choice_params(values, fit) if fit.stage == "choice" else base.choice
    score = ModelScore(run.score.exploration_nll, loss if fit.stage == "stopping" else run.score.stopping_nll, loss if fit.stage == "choice" else run.score.choice_nll)
    return FitResult(ModelParams(base.exploration, stopping, choice), score, tuple(p.name for p in fit.free_parameters), values, dict(fit.fixed_parameters), success, message, evaluations, fit.seed)


def fit_stopping(run: ModelRun, geometry: TaskGeometry, params: ModelParams, fit: FitConfig) -> FitResult:
    """Fit stopping parameters from an already-computed belief replay."""
    if fit.stage != "stopping":
        raise ValueError("fit_stopping requires a stopping FitConfig.")
    return _stage_result(params, run, geometry, fit)


def fit_choice(run: ModelRun, geometry: TaskGeometry, params: ModelParams, fit: FitConfig) -> FitResult:
    """Fit choice parameters from an already-computed belief replay."""
    if fit.stage != "choice":
        raise ValueError("fit_choice requires a choice FitConfig.")
    return _stage_result(params, run, geometry, fit)


def fit_model(
    batch: TrialBatch,
    geometry: TaskGeometry,
    model: ModelConfig,
    exploration_fit: FitConfig,
    stopping_fit: FitConfig | None = None,
    choice_fit: FitConfig | None = None,
) -> FitResult:
    """Fit enabled stages in exploration, stopping, choice order."""
    result = fit_exploration(batch, geometry, model, exploration_fit)
    stage_results = [result]
    run = run_model(batch, geometry, model, result.params)
    if stopping_fit is not None:
        result = fit_stopping(run, geometry, result.params, stopping_fit)
        stage_results.append(result)
    if choice_fit is not None:
        run = run_model(batch, geometry, model, result.params)
        result = fit_choice(run, geometry, result.params, choice_fit)
        stage_results.append(result)
    final_score = score_model(batch, geometry, model, result.params)
    fixed: dict[str, float] = {}
    for stage_result in stage_results:
        fixed.update(stage_result.fixed_parameters)
    return FitResult(
        params=result.params,
        score=final_score,
        free_parameter_names=tuple(
            name for stage_result in stage_results for name in stage_result.free_parameter_names
        ),
        free_parameter_values=np.concatenate(
            [stage_result.free_parameter_values for stage_result in stage_results]
        ),
        fixed_parameters=fixed,
        success=all(stage_result.success for stage_result in stage_results),
        message="; ".join(stage_result.message for stage_result in stage_results),
        evaluations=sum(stage_result.evaluations for stage_result in stage_results),
        seed=exploration_fit.seed,
    )


__all__ = [
    "FitConfig", "FitResult", "FreeParameter", "decode_parameters",
    "exploration_objective", "fit_choice", "fit_exploration", "fit_model",
    "fit_stopping", "parse_fit_config", "parse_model_config",
]
