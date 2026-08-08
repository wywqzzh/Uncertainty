#!/usr/bin/env python
"""Plot diagnostics for the expected-observation multi-seed exploration fits."""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

for _thread_env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_env_name, "1")

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import joblib
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullLocator,
    PercentFormatter,
    StrMethodFormatter,
)
from scipy.special import ndtr
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.model.descriptive.params import (  # noqa: E402
    EXPLORE_BOUNDS_BASE,
    DESCRIPTIVE_SIGMA_MAX_CAP,
    exploration_optimizer_bounds,
    get_update_params,
    normalize_model_spec,
)
from uncertainty.model.descriptive.generative import (  # noqa: E402
    focal_confidence_integration_rule,
    focal_lookahead_q_values,
    path_selection_confidence,
)
from uncertainty.model.primitives import additive_power_obs_noise_sq  # noqa: E402
from uncertainty.outputs import exploration_belief_payload, load_fit_result  # noqa: E402
from uncertainty.paths import (  # noqa: E402
    EXPLORATION_DIR,
    exploration_data_dir,
    exploration_staging_figures_dir,
)
from uncertainty.plotting.descriptive_summary import compute_stepwise_top1_accuracy  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402


DEFAULT_DATASETS = (
    "Yaya_mask",
    "eyeMovement_Yaya_20sessions",
    "Xixi",
    "Xixi_new",
)
LOG_LIKELIHOOD_OUTPUT_FILENAME = "exploration_log_likelihood_ranked.png"
PARAMETER_OUTPUT_FILENAME = "exploration_parameter_mean_std_top_fits.png"
UNCERTAINTY_OUTPUT_FILENAME = "exploration_uncertainty_over_time_top_fits.png"
ACCURACY_OUTPUT_FILENAME = "exploration_prediction_accuracy_over_time_top_fits.png"
COMPENSATION_OUTPUT_FILENAME = "exploration_policy_scale_compensation.png"
SHAPE_VALIDATION_OUTPUT_FILENAME = "exploration_uncertainty_shape_similarity_validation.png"
MIN_LEADING_BASIN_NLL_GAP = 2.0
BOUNDARY_OUTPUT_FILENAME = "exploration_parameter_boundary_hit_rates.png"
NODE_COUNT = 14
_DATAFRAME_CACHE: dict[str, object] = {}
_SHAPE_REFERENCE_VECTOR: np.ndarray | None = None
_SHAPE_REFERENCE_CURVE: np.ndarray | None = None
_SHAPE_REFERENCE_BETA_U: float | None = None
SHAPE_METRIC_NAMES = (
    "1 - cosine",
    "Aligned NRMSE",
    "Temporal NRMSE",
    "Effective-logit error",
)
SHAPE_METRIC_THRESHOLDS = np.array([0.01, 0.05, 0.05, 0.05], dtype=np.float64)
SEPARATE_DISPLAY_PARAM_KEYS = (
    "sigma_min_obs_init",
    "sigma_max_obs_init",
    "sigma_min_obs_explore",
    "sigma_max_obs_explore",
    "gamma_obs",
    "beta_v",
    "beta_u",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
SEPARATE_DISPLAY_PARAM_LABELS = (
    "sigma_min\ninit",
    "sigma_max\ninit",
    "sigma_min\nexplore",
    "sigma_max\nexplore",
    "gamma_obs",
    "beta_v",
    "beta_u",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
LOOKAHEAD_SEPARATE_DISPLAY_PARAM_KEYS = (
    "sigma_min_obs_init",
    "sigma_max_obs_init",
    "sigma_min_obs_explore",
    "sigma_max_obs_explore",
    "gamma_obs",
    "beta_q",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
LOOKAHEAD_SEPARATE_DISPLAY_PARAM_LABELS = (
    "sigma_min\ninit",
    "sigma_max\ninit",
    "sigma_min\nexplore",
    "sigma_max\nexplore",
    "gamma_obs",
    "beta_q",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
SINGLE_DISPLAY_PARAM_KEYS = (
    "sigma_min_obs",
    "sigma_max_obs",
    "gamma_obs",
    "beta_v",
    "beta_u",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
SINGLE_DISPLAY_PARAM_LABELS = (
    "sigma_min",
    "sigma_max",
    "gamma_obs",
    "beta_v",
    "beta_u",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
LOOKAHEAD_SINGLE_DISPLAY_PARAM_KEYS = (
    "sigma_min_obs",
    "sigma_max_obs",
    "gamma_obs",
    "beta_q",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
LOOKAHEAD_SINGLE_DISPLAY_PARAM_LABELS = (
    "sigma_min",
    "sigma_max",
    "gamma_obs",
    "beta_q",
    "beta_d",
    "beta_side",
    "beta_switch",
    "beta_class1",
    "beta_class2",
    "beta_class3",
    "beta_tree",
)
# Retain the separate-mode aliases for direct callers that rely on the old default.
DISPLAY_PARAM_KEYS = SEPARATE_DISPLAY_PARAM_KEYS
DISPLAY_PARAM_LABELS = SEPARATE_DISPLAY_PARAM_LABELS


@dataclass(frozen=True)
class FitScore:
    dataset: str
    fit_seed: int
    log_likelihood: float
    path: Path
    params: dict[str, float] | None = None
    mean_uncertainty: np.ndarray | None = None
    step_accuracy: np.ndarray | None = None
    step_correct_counts: np.ndarray | None = None
    step_total_counts: np.ndarray | None = None
    step_nll_sum: np.ndarray | None = None
    overall_accuracy: float | None = None
    sigma_contrast: float | None = None
    sigma_contrast_init: float | None = None
    sigma_contrast_explore: float | None = None
    policy_signal_contrast: float | None = None
    update_mode: str | None = None
    optimizer_param_keys: tuple[str, ...] | None = None
    model_spec: dict[str, object] | None = None
    first_predicted_fixation: int = 1
    n_predictions: int | None = None
    optimizer_bounds: dict[str, tuple[float, float]] | None = None


@dataclass(frozen=True)
class ShapeSimilarity:
    fit_seed: int
    cosine: float
    aligned_nrmse: float
    temporal_nrmse: float
    effective_logit_error: float
    normalized_curve: np.ndarray


def parse_datasets(value: str) -> tuple[str, ...]:
    datasets = tuple(part.strip() for part in str(value).split(",") if part.strip())
    if not datasets:
        raise ValueError("At least one dataset is required.")
    return datasets


def parse_expected_counts(
    value: str | None,
    datasets: tuple[str, ...],
    default_count: int,
) -> dict[str, int]:
    if int(default_count) < 1:
        raise ValueError("--expected-count must be >= 1.")
    if value is None or not str(value).strip():
        return {dataset: int(default_count) for dataset in datasets}
    parsed: dict[str, int] = {}
    for item in str(value).split(","):
        dataset, separator, count_text = item.strip().partition("=")
        if not separator or not dataset or not count_text:
            raise ValueError(
                "--expected-counts must use comma-separated dataset=count entries."
            )
        if dataset in parsed:
            raise ValueError(f"Duplicate expected-count dataset: {dataset!r}.")
        count = int(count_text)
        if count < 1:
            raise ValueError(f"Expected count for {dataset} must be >= 1.")
        parsed[dataset] = count
    if set(parsed) != set(datasets):
        raise ValueError(
            "--expected-counts must contain every requested dataset exactly once."
        )
    return {dataset: parsed[dataset] for dataset in datasets}


def parse_top_counts(value: str, n_datasets: int) -> tuple[int, ...]:
    counts = tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
    if len(counts) != int(n_datasets):
        raise ValueError(
            f"Expected {n_datasets} top-fit counts, received {len(counts)}: {value!r}."
        )
    if any(count < 1 for count in counts):
        raise ValueError("All top-fit counts must be >= 1.")
    return counts


def display_parameters_for_update_mode(
    update_mode: str,
    forgetting: bool = False,
    exploration_policy: str = "direct",
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    mode = str(update_mode).lower()
    policy = str(exploration_policy).lower()
    if policy == "lookahead_focal":
        if mode == "single":
            keys = LOOKAHEAD_SINGLE_DISPLAY_PARAM_KEYS
            labels = LOOKAHEAD_SINGLE_DISPLAY_PARAM_LABELS
        elif mode == "separate":
            keys = LOOKAHEAD_SEPARATE_DISPLAY_PARAM_KEYS
            labels = LOOKAHEAD_SEPARATE_DISPLAY_PARAM_LABELS
        else:
            raise ValueError(
                "Lookahead diagnostics support update_mode='single' or 'separate'."
            )
        return (
            (keys + ("retention",), labels + ("retention",))
            if forgetting
            else (keys, labels)
        )
    if policy != "direct":
        raise ValueError(f"Unsupported exploration policy: {exploration_policy!r}.")
    if mode == "single":
        keys, labels = SINGLE_DISPLAY_PARAM_KEYS, SINGLE_DISPLAY_PARAM_LABELS
        return (
            (keys + ("retention",), labels + ("retention",))
            if forgetting
            else (keys, labels)
        )
    if mode == "separate":
        keys, labels = SEPARATE_DISPLAY_PARAM_KEYS, SEPARATE_DISPLAY_PARAM_LABELS
        return (
            (keys + ("retention",), labels + ("retention",))
            if forgetting
            else (keys, labels)
        )
    raise ValueError(f"Unsupported update_mode for this analysis: {update_mode!r}.")


def validate_score_update_mode(
    scores_by_dataset: dict[str, list[FitScore]],
    expected_update_mode: str | None = None,
) -> str:
    modes = {
        score.update_mode
        for scores in scores_by_dataset.values()
        for score in scores
    }
    if None in modes or len(modes) != 1:
        raise ValueError(f"Fit results must contain one consistent update_mode, got {modes}.")
    mode = str(next(iter(modes)))
    display_parameters_for_update_mode(mode)
    if expected_update_mode is not None and mode != str(expected_update_mode):
        raise ValueError(
            f"Expected update_mode={expected_update_mode!r}, found {mode!r}."
        )
    return mode


def validate_score_optional_config(
    scores_by_dataset: dict[str, list[FitScore]],
) -> tuple[bool, float | None]:
    configs = {
        (
            bool((score.model_spec or {}).get("forgetting", False)),
            (score.model_spec or {}).get("fixed_beta_u"),
        )
        for scores in scores_by_dataset.values()
        for score in scores
    }
    if len(configs) != 1:
        raise ValueError(
            "Fit results must contain one consistent forgetting/fixed_beta_u "
            f"configuration, got {configs}."
        )
    forgetting, fixed_beta_u = next(iter(configs))
    return forgetting, None if fixed_beta_u is None else float(fixed_beta_u)


def validate_score_forgetting(
    scores_by_dataset: dict[str, list[FitScore]],
) -> bool:
    forgetting_values = {
        bool((score.model_spec or {}).get("forgetting", False))
        for scores in scores_by_dataset.values()
        for score in scores
    }
    if len(forgetting_values) != 1:
        raise ValueError(
            "Fit results must contain one consistent forgetting configuration, "
            f"got {forgetting_values}."
        )
    return next(iter(forgetting_values))


def validate_score_policy(
    scores_by_dataset: dict[str, list[FitScore]],
) -> str:
    policies = {
        str((score.model_spec or {}).get("exploration_policy", "direct"))
        for scores in scores_by_dataset.values()
        for score in scores
    }
    if len(policies) != 1:
        raise ValueError(
            f"Fit results must contain one consistent exploration policy, got {policies}."
        )
    return next(iter(policies))


def discover_result_paths(
    input_dir: str | Path,
    datasets: tuple[str, ...],
    expected_count: int | dict[str, int] | None,
) -> dict[str, list[Path]]:
    root = Path(input_dir)
    discovered: dict[str, list[Path]] = {}
    for dataset in datasets:
        dataset_dir = root / dataset
        if not dataset_dir.is_dir():
            raise FileNotFoundError(f"Could not find fit-result directory: {dataset_dir}")
        paths = sorted(dataset_dir.glob("*.joblib"))
        dataset_expected = (
            expected_count.get(dataset)
            if isinstance(expected_count, dict)
            else expected_count
        )
        if dataset_expected is not None and len(paths) != int(dataset_expected):
            raise ValueError(
                f"Expected {dataset_expected} fit results for {dataset}, "
                f"found {len(paths)}."
            )
        if not paths:
            raise ValueError(f"No fit results found for {dataset} in {dataset_dir}.")
        discovered[dataset] = paths
    return discovered


def load_catalog_rank_scores(
    input_dir: str | Path,
    datasets: tuple[str, ...],
) -> dict[str, list[FitScore]] | None:
    """Load full pre-pruning likelihood ranks from a neighboring fit catalog."""
    root = Path(input_dir)
    catalog_path = root.parent / "fit_catalog.joblib"
    if not catalog_path.is_file():
        return None
    catalog = joblib.load(catalog_path)
    if (
        not isinstance(catalog, dict)
        or int(catalog.get("schema_version", -1)) != 1
        or not isinstance(catalog.get("models"), dict)
    ):
        raise ValueError(f"Invalid fit catalog: {catalog_path}")
    model = catalog["models"].get(root.name)
    if not isinstance(model, dict) or not isinstance(model.get("datasets"), dict):
        raise ValueError(f"Fit catalog does not contain model {root.name!r}.")
    experiment = str(catalog.get("experiment", "")).strip()
    if not experiment:
        raise ValueError(f"Fit catalog is missing its experiment path: {catalog_path}")
    experiment_root = EXPLORATION_DIR / experiment

    scores_by_dataset: dict[str, list[FitScore]] = {}
    for dataset in datasets:
        dataset_catalog = model["datasets"].get(dataset)
        if not isinstance(dataset_catalog, dict):
            raise ValueError(
                f"Fit catalog does not contain {root.name}/{dataset}."
            )
        records = dataset_catalog.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError(
                f"Fit catalog has no records for {root.name}/{dataset}."
            )
        scores: list[FitScore] = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid fit catalog record for {root.name}/{dataset}."
                )
            model_spec = normalize_model_spec(record.get("model_spec"))
            scores.append(
                FitScore(
                    dataset=dataset,
                    fit_seed=int(record["fit_seed"]),
                    log_likelihood=float(record["log_likelihood"]),
                    path=experiment_root / str(record["relative_path"]),
                    params={
                        str(key): float(value)
                        for key, value in record["params"].items()
                    },
                    update_mode=str(model_spec["update_mode"]),
                    optimizer_param_keys=tuple(record["optimizer_param_keys"]),
                    model_spec=model_spec,
                    optimizer_bounds={
                        str(key): tuple(float(value) for value in bounds)
                        for key, bounds in record["optimizer_bounds"].items()
                    },
                )
            )
        scores_by_dataset[dataset] = scores
    return scores_by_dataset


def decision_lookahead_signal_shape(
    belief_trajs: object,
    explore_params: dict[str, float],
    model_spec: dict[str, object],
    geom: dict,
) -> np.ndarray:
    """Return centered focal-lookahead advantages over all prediction states."""
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_trajs must be a non-empty list.")
    mu_states: list[np.ndarray] = []
    sigma_states: list[np.ndarray] = []
    for belief_traj in belief_trajs:
        if not isinstance(belief_traj, dict):
            raise ValueError("Each belief trajectory must be a dict.")
        mu_traj = np.asarray(belief_traj.get("mu_traj"), dtype=np.float64)
        sigma_traj = np.asarray(belief_traj.get("sigma_traj"), dtype=np.float64)
        fix_prob_seq = belief_traj.get("fix_prob_seq")
        if (
            mu_traj.ndim != 2
            or mu_traj.shape[1] != NODE_COUNT
            or sigma_traj.shape != mu_traj.shape
            or not isinstance(fix_prob_seq, list)
        ):
            raise ValueError("Invalid belief trajectory for lookahead-signal analysis.")
        n_decisions = len(fix_prob_seq)
        offset = int(belief_traj.get("prediction_state_offset", 0))
        if mu_traj.shape[0] < offset + n_decisions:
            raise ValueError("Belief trajectory does not contain all prediction states.")
        if n_decisions:
            mu_states.append(mu_traj[offset : offset + n_decisions])
            sigma_states.append(sigma_traj[offset : offset + n_decisions])
    if not mu_states:
        raise ValueError("No prediction states were available for lookahead analysis.")

    mu = np.concatenate(mu_states, axis=0)
    sigma = np.concatenate(sigma_states, axis=0)
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
        raise ValueError("Lookahead belief states must be finite with positive sigma.")
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if model_spec.get("lookahead_objective", "expected_reward") == "path_confidence":
        standard_normal, _, _ = focal_confidence_integration_rule(
            int(model_spec["lookahead_confidence_samples"]),
            int(model_spec["lookahead_confidence_seed"]),
            int(model_spec["lookahead_quadrature_order"]),
        )
        q_values = np.vstack(
            [
                focal_lookahead_q_values(
                    mu[state_idx],
                    sigma[state_idx],
                    geom,
                    explore_params,
                    model_spec,
                )
                for state_idx in range(mu.shape[0])
            ]
        )
        baseline = np.asarray(
            [
                path_selection_confidence(
                    mu[state_idx],
                    sigma[state_idx],
                    path_indices,
                    standard_normal,
                )
                for state_idx in range(mu.shape[0])
            ],
            dtype=np.float64,
        )
        advantages = q_values - baseline[:, None]
        centered = advantages - np.mean(advantages, axis=1, keepdims=True)
        if not np.all(np.isfinite(centered)):
            raise FloatingPointError("Lookahead confidence signals must be finite.")
        return centered.reshape(-1)

    current_best = np.max(np.sum(mu[:, path_indices], axis=2), axis=1)

    forgotten_mu = mu.copy()
    retention = float(explore_params.get("retention", 1.0))
    if bool(model_spec.get("forgetting", False)) and retention < 1.0:
        sigma_prior = float(explore_params["sigma_prior"])
        mu_prior = float(explore_params.get("mu_prior", 3.5))
        tau_prior = 1.0 / (sigma_prior * sigma_prior)
        h_prior = mu_prior * tau_prior
        if retention <= 0.0:
            forgotten_mu.fill(mu_prior)
        else:
            tau = 1.0 / np.square(sigma)
            h = mu * tau
            tau_new = tau_prior + retention * (tau - tau_prior)
            h_new = h_prior + retention * (h - h_prior)
            forgotten_mu = h_new / tau_new

    forgotten_path_mu = np.sum(forgotten_mu[:, path_indices], axis=2)
    q_values = np.empty_like(mu)
    update_params = get_update_params(explore_params, "explore", model_spec)
    observation_samples = (
        int(model_spec.get("observation_samples", 1))
        if model_spec.get("observation_mode", "expected") == "sampled_mean"
        else 1
    )
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    for candidate_idx in range(NODE_COUNT):
        contains = np.any(path_indices == candidate_idx, axis=1)
        candidate_delta = mu[:, candidate_idx] - forgotten_mu[:, candidate_idx]
        containing_mean = np.max(
            forgotten_path_mu[:, contains] + candidate_delta[:, None], axis=1
        )
        excluding_value = np.max(forgotten_path_mu[:, ~contains], axis=1)
        noise_sq = additive_power_obs_noise_sq(
            candidate_idx + 1,
            dist_matrix,
            *update_params,
            float(model_spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
        )
        effective_noise_sq = max(
            float(noise_sq[candidate_idx]) / observation_samples, 1e-16
        )
        prior_sq = np.maximum(np.square(sigma[:, candidate_idx]), 1e-16)
        posterior_sq = 1.0 / (1.0 / prior_sq + 1.0 / effective_noise_sq)
        posterior_mean_std = np.sqrt(np.maximum(prior_sq - posterior_sq, 0.0))
        deterministic = posterior_mean_std <= 1e-12
        z_value = np.zeros_like(posterior_mean_std)
        np.divide(
            containing_mean - excluding_value,
            posterior_mean_std,
            out=z_value,
            where=~deterministic,
        )
        q_value = (
            excluding_value
            + (containing_mean - excluding_value) * ndtr(z_value)
            + posterior_mean_std
            * np.exp(-0.5 * np.square(z_value))
            / np.sqrt(2.0 * np.pi)
        )
        q_value[deterministic] = np.maximum(
            excluding_value[deterministic], containing_mean[deterministic]
        )
        q_values[:, candidate_idx] = q_value

    advantages = q_values - current_best[:, None]
    centered = advantages - np.mean(advantages, axis=1, keepdims=True)
    if not np.all(np.isfinite(centered)):
        raise FloatingPointError("Lookahead policy signals must be finite.")
    return centered.reshape(-1)


def compute_seed_policy_signal_contrast(
    belief_trajs: object,
    explore_params: dict[str, float],
    model_spec: dict[str, object],
    geom: dict,
) -> float:
    if model_spec.get("exploration_policy", "direct") == "lookahead_focal":
        vector = decision_lookahead_signal_shape(
            belief_trajs, explore_params, model_spec, geom
        )
        return float(np.sqrt(np.mean(np.square(vector))))
    contrast, _, _ = compute_seed_sigma_contrasts(belief_trajs)
    return contrast


def load_fit_score(item: tuple[str, Path]) -> FitScore:
    dataset, path = item
    result = load_fit_result(path, require_complete=False)
    if result.get("status") != "exploration_complete":
        raise ValueError(f"Expected exploration_complete result: {path}")
    fit_seed = int(result["run"]["seed"])
    log_likelihood = float(result["exploration"]["ll"])
    if not np.isfinite(log_likelihood):
        raise ValueError(f"Non-finite exploration log likelihood in {path}.")
    model_spec = normalize_model_spec(result["run"].get("model_spec"))
    saved_bounds = result["exploration"].get("optimizer_bounds")
    optimizer_bounds = (
        exploration_optimizer_bounds(model_spec)
        if saved_bounds is None
        else {
            str(key): tuple(float(value) for value in bounds)
            for key, bounds in saved_bounds.items()
        }
    )
    params = {key: float(value) for key, value in result["exploration"]["params"].items()}
    mean_uncertainty = compute_seed_mean_uncertainty(
        result["exploration"]["belief"]["belief_trajs"],
        sigma_prior=params["sigma_prior"],
        include_initialization_state=(
            model_spec["initialization_mode"] == "center_observation"
        ),
    )
    belief_trajs = result["exploration"]["belief"]["belief_trajs"]
    sigma_contrast, sigma_contrast_init, sigma_contrast_explore = (
        compute_seed_sigma_contrasts(belief_trajs)
    )
    geom = build_geometry(l=float(result["run"].get("l", 1.0)))
    policy_signal_contrast = compute_seed_policy_signal_contrast(
        belief_trajs, params, model_spec, geom
    )
    source_path = str(result["dataset"]["source_path"])
    if source_path not in _DATAFRAME_CACHE:
        _DATAFRAME_CACHE[source_path] = joblib.load(source_path)
    accuracy_metrics = compute_stepwise_top1_accuracy(
        exploration_belief_payload(result),
        _DATAFRAME_CACHE[source_path],
    )
    return FitScore(
        dataset=dataset,
        fit_seed=fit_seed,
        log_likelihood=log_likelihood,
        path=path,
        params=params,
        mean_uncertainty=mean_uncertainty,
        step_accuracy=np.asarray(accuracy_metrics["accuracy"], dtype=np.float64),
        step_correct_counts=np.asarray(
            accuracy_metrics["correct_counts"], dtype=np.int64
        ),
        step_total_counts=np.asarray(
            accuracy_metrics["total_counts"], dtype=np.int64
        ),
        step_nll_sum=np.asarray(accuracy_metrics["step_nll_sum"], dtype=np.float64),
        overall_accuracy=float(accuracy_metrics["overall_accuracy"]),
        sigma_contrast=sigma_contrast,
        sigma_contrast_init=sigma_contrast_init,
        sigma_contrast_explore=sigma_contrast_explore,
        policy_signal_contrast=policy_signal_contrast,
        update_mode=str(model_spec["update_mode"]),
        optimizer_param_keys=(
            tuple(result["exploration"]["optimizer_param_keys"])
            if "optimizer_param_keys" in result["exploration"]
            else None
        ),
        model_spec=model_spec,
        first_predicted_fixation=int(accuracy_metrics["first_predicted_fixation"]),
        n_predictions=(
            int(result["dataset"]["n_exploration_predictions"])
            if isinstance(result.get("dataset"), dict)
            and "n_exploration_predictions" in result["dataset"]
            else None
        ),
        optimizer_bounds=optimizer_bounds,
    )


def load_fit_rank(item: tuple[str, Path]) -> FitScore:
    """Load only fields needed for likelihood ranking and mode validation."""
    dataset, path = item
    result = load_fit_result(path, require_complete=False)
    if result.get("status") != "exploration_complete":
        raise ValueError(f"Expected exploration_complete result: {path}")
    log_likelihood = float(result["exploration"]["ll"])
    if not np.isfinite(log_likelihood):
        raise ValueError(f"Non-finite exploration log likelihood in {path}.")
    model_spec = normalize_model_spec(result["run"].get("model_spec"))
    saved_bounds = result["exploration"].get("optimizer_bounds")
    return FitScore(
        dataset=dataset,
        fit_seed=int(result["run"]["seed"]),
        log_likelihood=log_likelihood,
        path=path,
        update_mode=str(model_spec["update_mode"]),
        optimizer_param_keys=(
            tuple(result["exploration"]["optimizer_param_keys"])
            if "optimizer_param_keys" in result["exploration"]
            else None
        ),
        model_spec=model_spec,
        n_predictions=(
            int(result["dataset"]["n_exploration_predictions"])
            if isinstance(result.get("dataset"), dict)
            and "n_exploration_predictions" in result["dataset"]
            else None
        ),
        optimizer_bounds=(
            exploration_optimizer_bounds(model_spec)
            if saved_bounds is None
            else {
                str(key): tuple(float(value) for value in bounds)
                for key, bounds in saved_bounds.items()
            }
        ),
    )


def load_all_scores(
    paths_by_dataset: dict[str, list[Path]],
    workers: int,
) -> dict[str, list[FitScore]]:
    items = [
        (dataset, path)
        for dataset, paths in paths_by_dataset.items()
        for path in paths
    ]
    if int(workers) == 1:
        loaded = [load_fit_score(item) for item in items]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            loaded = list(executor.map(load_fit_score, items, chunksize=1))

    scores_by_dataset = {dataset: [] for dataset in paths_by_dataset}
    for score in loaded:
        scores_by_dataset[score.dataset].append(score)
    for dataset, scores in scores_by_dataset.items():
        seeds = [score.fit_seed for score in scores]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate fit seeds found for {dataset}.")
    return scores_by_dataset


def load_all_rank_scores(
    paths_by_dataset: dict[str, list[Path]],
    workers: int,
) -> dict[str, list[FitScore]]:
    items = [
        (dataset, path)
        for dataset, paths in paths_by_dataset.items()
        for path in paths
    ]
    if int(workers) == 1:
        loaded = [load_fit_rank(item) for item in items]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as executor:
            loaded = list(executor.map(load_fit_rank, items, chunksize=1))
    scores_by_dataset = {dataset: [] for dataset in paths_by_dataset}
    for score in loaded:
        scores_by_dataset[score.dataset].append(score)
    return scores_by_dataset


def ranked_log_likelihoods(scores: list[FitScore]) -> np.ndarray:
    values = np.asarray([score.log_likelihood for score in scores], dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Log likelihoods must be a non-empty finite one-dimensional array.")
    return np.sort(values)[::-1]


def select_top_scores(scores: list[FitScore], count: int) -> list[FitScore]:
    if int(count) < 1 or int(count) > len(scores):
        raise ValueError(f"count must be in [1, {len(scores)}], got {count}.")
    return sorted(scores, key=lambda score: (-score.log_likelihood, score.fit_seed))[: int(count)]


def detect_high_quality_count(scores: list[FitScore]) -> tuple[int, float, float, bool]:
    """Select fits before the first practically significant adjacent NLL gap."""
    ranked = ranked_log_likelihoods(scores)
    if ranked.size == 1:
        return 1, 0.0, 0.0, False
    nll = -ranked
    gaps = np.diff(nll)
    median_gap = float(np.median(gaps))
    mad_gap = float(np.median(np.abs(gaps - median_gap)))
    robust_threshold = median_gap + 10.0 * 1.4826 * mad_gap
    threshold = max(float(MIN_LEADING_BASIN_NLL_GAP), robust_threshold)
    significant_indices = np.flatnonzero(gaps > threshold)
    if significant_indices.size == 0:
        return int(ranked.size), float(np.max(gaps)), threshold, False
    split_index = int(significant_indices[0])
    return split_index + 1, float(gaps[split_index]), threshold, True


def resolve_top_count_mapping(
    value: str,
    scores_by_dataset: dict[str, list[FitScore]],
    datasets: tuple[str, ...],
) -> dict[str, int]:
    """Resolve explicit counts or select each dataset's first high-quality basin."""
    if set(scores_by_dataset) != set(datasets):
        raise ValueError("Fit scores must contain every requested dataset exactly once.")
    if str(value).strip().lower() == "auto":
        return {
            dataset: detect_high_quality_count(scores_by_dataset[dataset])[0]
            for dataset in datasets
        }
    counts = parse_top_counts(value, len(datasets))
    mapping = dict(zip(datasets, counts, strict=True))
    for dataset, count in mapping.items():
        if count > len(scores_by_dataset[dataset]):
            raise ValueError(
                f"Top-fit count for {dataset} is {count}, but only "
                f"{len(scores_by_dataset[dataset])} fits are available."
            )
    return mapping


def parameter_mean_std(
    scores: list[FitScore],
    param_keys: tuple[str, ...] = DISPLAY_PARAM_KEYS,
) -> tuple[np.ndarray, np.ndarray]:
    if not scores:
        raise ValueError("At least one selected fit is required.")
    values = np.empty((len(scores), len(param_keys)), dtype=np.float64)
    for row, score in enumerate(scores):
        if score.params is None:
            raise ValueError(f"Fit score does not contain parameters: {score.path}")
        missing = [key for key in param_keys if key not in score.params]
        if missing:
            raise ValueError(f"Fit score {score.path} is missing parameters: {missing}")
        values[row] = [score.params[key] for key in param_keys]
    if not np.all(np.isfinite(values)):
        raise ValueError("Selected parameter values must all be finite.")
    return np.mean(values, axis=0), np.std(values, axis=0, ddof=0)


def parameter_boundary_hit_rates(
    scores: list[FitScore],
    relative_tolerance: float = 1e-3,
) -> tuple[tuple[str, ...], np.ndarray]:
    if not scores:
        raise ValueError("At least one selected fit is required.")
    keys = scores[0].optimizer_param_keys
    if keys is None:
        raise ValueError("Fit scores must contain optimizer_param_keys.")
    if any(score.optimizer_param_keys != keys for score in scores):
        raise ValueError("Selected fits must use identical optimizer parameter keys.")
    bounds = scores[0].optimizer_bounds
    if bounds is None:
        raise ValueError("Fit scores must contain optimizer_bounds.")
    if any(score.optimizer_bounds != bounds for score in scores):
        raise ValueError("Selected fits must use identical optimizer bounds.")
    hits = np.zeros((len(scores), len(keys)), dtype=np.float64)
    for row, score in enumerate(scores):
        if score.params is None:
            raise ValueError(f"Fit score does not contain parameters: {score.path}")
        for col, key in enumerate(keys):
            lower, upper = bounds[key]
            tolerance = float(relative_tolerance) * float(upper - lower)
            value = float(score.params[key])
            hits[row, col] = float(
                value <= float(lower) + tolerance or value >= float(upper) - tolerance
            )
    return keys, np.mean(hits, axis=0)


def compute_seed_mean_uncertainty(
    belief_trajs: object,
    sigma_prior: float,
    *,
    include_initialization_state: bool = False,
) -> np.ndarray:
    """Average sigma by belief state, preceded by the fixed trial prior.

    In ``center_observation`` models, ``sigma_traj[0]`` is the state after the
    center observation. Callers should include it so initialization is not
    visually merged with the first real-fixation update. In ``prior_only``
    models the same row duplicates the fixed prior and remains omitted.
    """
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_trajs must be a non-empty list.")
    sigma_trajs: list[np.ndarray] = []
    max_time = 0
    for belief_traj in belief_trajs:
        if not isinstance(belief_traj, dict) or "sigma_traj" not in belief_traj:
            raise ValueError("Each belief trajectory must contain sigma_traj.")
        sigma_traj = np.asarray(belief_traj["sigma_traj"], dtype=np.float64)
        if sigma_traj.ndim != 2 or sigma_traj.shape[1] != NODE_COUNT:
            raise ValueError(
                f"sigma_traj must have shape (T, {NODE_COUNT}), got {sigma_traj.shape}."
            )
        if sigma_traj.shape[0] < 1 or not np.all(np.isfinite(sigma_traj)):
            raise ValueError("sigma_traj must be non-empty and finite.")
        summarized_sigma = (
            sigma_traj if include_initialization_state else sigma_traj[1:]
        )
        if summarized_sigma.shape[0] == 0:
            continue
        sigma_trajs.append(summarized_sigma)
        max_time = max(max_time, int(summarized_sigma.shape[0]))

    prior = float(sigma_prior)
    if not np.isfinite(prior) or prior <= 0.0:
        raise ValueError(f"sigma_prior must be finite and positive, got {sigma_prior}.")
    if not sigma_trajs:
        return np.array([prior], dtype=np.float64)

    sums = np.zeros(max_time, dtype=np.float64)
    counts = np.zeros(max_time, dtype=np.int64)
    for sigma_traj in sigma_trajs:
        length = sigma_traj.shape[0]
        sums[:length] += np.sum(sigma_traj, axis=1)
        counts[:length] += NODE_COUNT
    if np.any(counts == 0):
        raise ValueError("Every uncertainty time point must contain observations.")
    return np.concatenate(([prior], sums / counts))


def compute_seed_sigma_contrasts(
    belief_trajs: object,
) -> tuple[float, float, float]:
    """Return RMS node-wise sigma contrasts over all, initial, and later decisions."""
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_trajs must be a non-empty list.")
    sums_sq = np.zeros(3, dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    for belief_traj in belief_trajs:
        if not isinstance(belief_traj, dict):
            raise ValueError("Each belief trajectory must be a dict.")
        sigma_traj = np.asarray(belief_traj.get("sigma_traj"), dtype=np.float64)
        fix_prob_seq = belief_traj.get("fix_prob_seq")
        if sigma_traj.ndim != 2 or sigma_traj.shape[1] != NODE_COUNT:
            raise ValueError(
                f"sigma_traj must have shape (T, {NODE_COUNT}), got {sigma_traj.shape}."
            )
        if not isinstance(fix_prob_seq, list):
            raise ValueError("fix_prob_seq must be a list.")
        n_decisions = len(fix_prob_seq)
        if n_decisions == 0:
            continue
        if sigma_traj.shape[0] < n_decisions:
            raise ValueError(
                "sigma_traj must contain every state used for fixation prediction: "
                f"{sigma_traj.shape[0]} < {n_decisions}."
            )
        prediction_offset = int(belief_traj.get("prediction_state_offset", 0))
        if sigma_traj.shape[0] < prediction_offset + n_decisions:
            raise ValueError(
                "sigma_traj must contain every aligned prediction state: "
                f"{sigma_traj.shape[0]} < {prediction_offset + n_decisions}."
            )
        decision_sigma = sigma_traj[prediction_offset : prediction_offset + n_decisions]
        if not np.all(np.isfinite(decision_sigma)):
            raise ValueError("Decision-state sigma values must be finite.")
        centered = decision_sigma - np.mean(decision_sigma, axis=1, keepdims=True)
        all_sq = np.square(centered)
        sums_sq[0] += float(np.sum(all_sq))
        counts[0] += int(all_sq.size)
        sums_sq[1] += float(np.sum(all_sq[0]))
        counts[1] += NODE_COUNT
        if n_decisions > 1:
            sums_sq[2] += float(np.sum(all_sq[1:]))
            counts[2] += int(all_sq[1:].size)
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError("No prediction states were available for sigma contrast calculation.")
    overall = float(np.sqrt(sums_sq[0] / counts[0]))
    initial = float(np.sqrt(sums_sq[1] / counts[1]))
    later = float(np.sqrt(sums_sq[2] / counts[2])) if counts[2] > 0 else np.nan
    return overall, initial, later


def decision_uncertainty_shape(
    belief_trajs: object,
    sigma_prior: float,
    *,
    include_initialization_state: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predictive sigma contrasts and the prior-relative update trajectory."""
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_trajs must be a non-empty list.")
    decision_states: list[np.ndarray] = []
    update_states: list[np.ndarray] = []
    max_update_time = 0
    for belief_traj in belief_trajs:
        if not isinstance(belief_traj, dict):
            raise ValueError("Each belief trajectory must be a dict.")
        sigma_traj = np.asarray(belief_traj.get("sigma_traj"), dtype=np.float64)
        fix_prob_seq = belief_traj.get("fix_prob_seq")
        if sigma_traj.ndim != 2 or sigma_traj.shape[1] != NODE_COUNT:
            raise ValueError(
                f"sigma_traj must have shape (T, {NODE_COUNT}), got {sigma_traj.shape}."
            )
        if not isinstance(fix_prob_seq, list):
            raise ValueError("fix_prob_seq must be a list.")
        n_decisions = len(fix_prob_seq)
        prediction_offset = int(belief_traj.get("prediction_state_offset", 0))
        if prediction_offset not in (0, 1):
            raise ValueError(f"prediction_state_offset must be 0 or 1, got {prediction_offset}.")
        if sigma_traj.shape[0] < prediction_offset + n_decisions:
            raise ValueError(
                "sigma_traj must contain every aligned prediction state: "
                f"{sigma_traj.shape[0]} < {prediction_offset + n_decisions}."
            )
        if not np.all(np.isfinite(sigma_traj)):
            raise ValueError("Sigma trajectories must be finite.")
        if n_decisions > 0:
            decision_states.append(
                sigma_traj[prediction_offset : prediction_offset + n_decisions]
            )
        summarized_sigma = (
            sigma_traj if include_initialization_state else sigma_traj[1:]
        )
        if summarized_sigma.shape[0] > 0:
            update_states.append(summarized_sigma)
            max_update_time = max(max_update_time, int(summarized_sigma.shape[0]))
    if not decision_states:
        raise ValueError("No prediction states were available for uncertainty-shape analysis.")

    centered_vector = np.concatenate(
        [
            (sigma - np.mean(sigma, axis=1, keepdims=True)).reshape(-1)
            for sigma in decision_states
        ]
    )
    prior = float(sigma_prior)
    if not np.isfinite(prior) or prior <= 0.0:
        raise ValueError(f"sigma_prior must be finite and positive, got {sigma_prior}.")
    if not update_states:
        return centered_vector, np.array([1.0], dtype=np.float64)

    sums = np.zeros(max_update_time, dtype=np.float64)
    counts = np.zeros(max_update_time, dtype=np.int64)
    for sigma in update_states:
        length = sigma.shape[0]
        sums[:length] += np.sum(sigma, axis=1)
        counts[:length] += NODE_COUNT
    if np.any(counts == 0):
        raise ValueError("Every fixation-update time point must contain uncertainty observations.")
    mean_curve = sums / counts
    return centered_vector, np.concatenate(([1.0], mean_curve / prior))


def compare_uncertainty_shapes(
    vector: np.ndarray,
    normalized_curve: np.ndarray,
    beta_u: float,
    reference_vector: np.ndarray,
    reference_curve: np.ndarray,
    reference_beta_u: float,
) -> tuple[float, float, float, float]:
    x = np.asarray(vector, dtype=np.float64)
    ref = np.asarray(reference_vector, dtype=np.float64)
    curve = np.asarray(normalized_curve, dtype=np.float64)
    ref_curve = np.asarray(reference_curve, dtype=np.float64)
    if x.shape != ref.shape or x.ndim != 1 or x.size == 0:
        raise ValueError(f"Uncertainty vectors must have matching non-empty shapes: {x.shape}, {ref.shape}.")
    if curve.shape != ref_curve.shape or curve.ndim != 1 or curve.size == 0:
        raise ValueError(
            f"Normalized uncertainty curves must have matching shapes: {curve.shape}, {ref_curve.shape}."
        )
    x_norm = float(np.linalg.norm(x))
    ref_norm = float(np.linalg.norm(ref))
    if x_norm <= 0.0 or ref_norm <= 0.0:
        raise ValueError("Uncertainty vectors must have positive norms.")
    dot = float(np.dot(x, ref))
    cosine = float(np.clip(dot / (x_norm * ref_norm), -1.0, 1.0))
    optimal_scale = dot / (x_norm * x_norm)
    aligned_nrmse = float(np.linalg.norm(optimal_scale * x - ref) / ref_norm)
    temporal_nrmse = float(np.linalg.norm(curve - ref_curve) / np.linalg.norm(ref_curve))
    reference_effective = float(reference_beta_u) * ref
    reference_effective_norm = float(np.linalg.norm(reference_effective))
    if reference_effective_norm <= 0.0:
        raise ValueError("The reference effective uncertainty-logit vector must have positive norm.")
    effective_logit_error = float(
        np.linalg.norm(float(beta_u) * x - reference_effective) / reference_effective_norm
    )
    return cosine, aligned_nrmse, temporal_nrmse, effective_logit_error


def load_uncertainty_shape(path: str | Path) -> tuple[int, float, np.ndarray, np.ndarray]:
    result = load_fit_result(path, require_complete=False)
    fit_seed = int(result["run"]["seed"])
    params = {key: float(value) for key, value in result["exploration"]["params"].items()}
    model_spec = normalize_model_spec(result["run"].get("model_spec"))
    belief_trajs = result["exploration"]["belief"]["belief_trajs"]
    _, normalized_curve = decision_uncertainty_shape(
        belief_trajs,
        sigma_prior=float(params["sigma_prior"]),
        include_initialization_state=(
            model_spec["initialization_mode"] == "center_observation"
        ),
    )
    if model_spec.get("exploration_policy", "direct") == "lookahead_focal":
        geom = build_geometry(l=float(result["run"].get("l", 1.0)))
        vector = decision_lookahead_signal_shape(
            belief_trajs, params, model_spec, geom
        )
        policy_weight = float(params["beta_q"])
    else:
        vector, _ = decision_uncertainty_shape(
            belief_trajs,
            sigma_prior=float(params["sigma_prior"]),
            include_initialization_state=(
                model_spec["initialization_mode"] == "center_observation"
            ),
        )
        policy_weight = float(params["beta_u"])
    return fit_seed, policy_weight, vector, normalized_curve


def compare_shape_path(
    path: Path,
    reference_vector: np.ndarray,
    reference_curve: np.ndarray,
    reference_beta_u: float,
) -> ShapeSimilarity:
    fit_seed, beta_u, vector, normalized_curve = load_uncertainty_shape(path)
    cosine, aligned_nrmse, temporal_nrmse, effective_logit_error = compare_uncertainty_shapes(
        vector,
        normalized_curve,
        beta_u,
        reference_vector,
        reference_curve,
        reference_beta_u,
    )
    return ShapeSimilarity(
        fit_seed=fit_seed,
        cosine=cosine,
        aligned_nrmse=aligned_nrmse,
        temporal_nrmse=temporal_nrmse,
        effective_logit_error=effective_logit_error,
        normalized_curve=normalized_curve,
    )


def initialize_shape_worker(
    reference_vector: np.ndarray,
    reference_curve: np.ndarray,
    reference_beta_u: float,
) -> None:
    global _SHAPE_REFERENCE_VECTOR, _SHAPE_REFERENCE_CURVE, _SHAPE_REFERENCE_BETA_U
    _SHAPE_REFERENCE_VECTOR = np.asarray(reference_vector, dtype=np.float64)
    _SHAPE_REFERENCE_CURVE = np.asarray(reference_curve, dtype=np.float64)
    _SHAPE_REFERENCE_BETA_U = float(reference_beta_u)


def compare_shape_path_worker(path: Path) -> ShapeSimilarity:
    if (
        _SHAPE_REFERENCE_VECTOR is None
        or _SHAPE_REFERENCE_CURVE is None
        or _SHAPE_REFERENCE_BETA_U is None
    ):
        raise RuntimeError("Shape worker reference data were not initialized.")
    return compare_shape_path(
        path,
        _SHAPE_REFERENCE_VECTOR,
        _SHAPE_REFERENCE_CURVE,
        _SHAPE_REFERENCE_BETA_U,
    )


def analyze_uncertainty_shape_similarity(
    scores_by_dataset: dict[str, list[FitScore]],
    top_counts: dict[str, int],
    workers: int,
) -> dict[str, list[ShapeSimilarity]]:
    results: dict[str, list[ShapeSimilarity]] = {}
    for dataset, scores in scores_by_dataset.items():
        selected = select_top_scores(scores, top_counts[dataset])
        reference_score = selected[0]
        _, reference_beta_u, reference_vector, reference_curve = load_uncertainty_shape(
            reference_score.path
        )
        with ProcessPoolExecutor(
            max_workers=int(workers),
            initializer=initialize_shape_worker,
            initargs=(reference_vector, reference_curve, reference_beta_u),
        ) as executor:
            results[dataset] = list(
                executor.map(
                    compare_shape_path_worker,
                    [score.path for score in selected],
                    chunksize=1,
                )
            )
    return results


def uncertainty_mean_std(scores: list[FitScore]) -> tuple[np.ndarray, np.ndarray]:
    if not scores:
        raise ValueError("At least one selected fit is required.")
    curves: list[np.ndarray] = []
    for score in scores:
        if score.mean_uncertainty is None:
            raise ValueError(f"Fit score does not contain uncertainty: {score.path}")
        curve = np.asarray(score.mean_uncertainty, dtype=np.float64)
        if curve.ndim != 1 or not np.all(np.isfinite(curve)):
            raise ValueError(f"Invalid uncertainty curve in {score.path}.")
        curves.append(curve)
    lengths = {curve.size for curve in curves}
    if len(lengths) != 1:
        raise ValueError(f"Selected uncertainty curves have inconsistent lengths: {lengths}.")
    matrix = np.vstack(curves)
    return np.mean(matrix, axis=0), np.std(matrix, axis=0, ddof=0)


def prediction_accuracy_mean_std(
    scores: list[FitScore],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if not scores:
        raise ValueError("At least one selected fit is required.")
    step_accuracies: list[np.ndarray] = []
    overall_accuracies: list[float] = []
    for score in scores:
        if score.step_accuracy is None or score.overall_accuracy is None:
            raise ValueError(f"Fit score does not contain prediction accuracy: {score.path}")
        step_accuracy = np.asarray(score.step_accuracy, dtype=np.float64)
        overall_accuracy = float(score.overall_accuracy)
        if (
            step_accuracy.ndim != 1
            or step_accuracy.size == 0
            or not np.all(np.isfinite(step_accuracy))
            or np.any((step_accuracy < 0.0) | (step_accuracy > 1.0))
        ):
            raise ValueError(f"Invalid stepwise prediction accuracy in {score.path}.")
        if not np.isfinite(overall_accuracy) or not 0.0 <= overall_accuracy <= 1.0:
            raise ValueError(f"Invalid overall prediction accuracy in {score.path}.")
        step_accuracies.append(step_accuracy)
        overall_accuracies.append(overall_accuracy)
    lengths = {accuracy.size for accuracy in step_accuracies}
    if len(lengths) != 1:
        raise ValueError(f"Selected prediction accuracy curves have inconsistent lengths: {lengths}.")
    step_matrix = np.vstack(step_accuracies)
    overall_array = np.asarray(overall_accuracies, dtype=np.float64)
    return (
        np.mean(step_matrix, axis=0),
        np.std(step_matrix, axis=0, ddof=0),
        float(np.mean(overall_array)),
        float(np.std(overall_array, ddof=0)),
    )


def prediction_segment_metrics(
    score: FitScore,
    *,
    min_actual_fixation: int,
    max_actual_fixation: int | None = None,
) -> tuple[float, float, int]:
    """Return top-1 accuracy, mean NLL, and count for an actual-fixation range."""
    arrays = (score.step_correct_counts, score.step_total_counts, score.step_nll_sum)
    if any(value is None for value in arrays):
        raise ValueError(f"Fit score does not contain stepwise prediction metrics: {score.path}")
    correct = np.asarray(score.step_correct_counts, dtype=np.int64)
    total = np.asarray(score.step_total_counts, dtype=np.int64)
    nll = np.asarray(score.step_nll_sum, dtype=np.float64)
    if (
        correct.ndim != 1
        or total.shape != correct.shape
        or nll.shape != correct.shape
        or correct.size == 0
        or np.any(correct < 0)
        or np.any(total <= 0)
        or np.any(correct > total)
        or not np.all(np.isfinite(nll))
        or np.any(nll < 0.0)
    ):
        raise ValueError(f"Invalid stepwise prediction metrics in {score.path}.")
    start = int(score.first_predicted_fixation)
    actual_fixations = np.arange(start, start + correct.size, dtype=np.int64)
    mask = actual_fixations >= int(min_actual_fixation)
    if max_actual_fixation is not None:
        mask &= actual_fixations <= int(max_actual_fixation)
    if not np.any(mask):
        raise ValueError(
            f"No predictions in actual-fixation range [{min_actual_fixation}, "
            f"{max_actual_fixation}] for {score.path}."
        )
    segment_correct = int(np.sum(correct[mask]))
    segment_total = int(np.sum(total[mask]))
    segment_nll = float(np.sum(nll[mask]))
    return (
        float(segment_correct / segment_total),
        float(segment_nll / segment_total),
        segment_total,
    )


def prediction_segment_mean_std(
    scores: list[FitScore],
    *,
    min_actual_fixation: int,
    max_actual_fixation: int | None = None,
) -> tuple[float, float, float, float, int]:
    """Summarize one actual-fixation range across independently fitted seeds."""
    if not scores:
        raise ValueError("At least one selected fit is required.")
    rows = np.asarray(
        [
            prediction_segment_metrics(
                score,
                min_actual_fixation=min_actual_fixation,
                max_actual_fixation=max_actual_fixation,
            )
            for score in scores
        ],
        dtype=np.float64,
    )
    counts = {int(value) for value in rows[:, 2]}
    if len(counts) != 1:
        raise ValueError(f"Selected fits have inconsistent segment counts: {counts}.")
    return (
        float(np.mean(rows[:, 0])),
        float(np.std(rows[:, 0], ddof=0)),
        float(np.mean(rows[:, 1])),
        float(np.std(rows[:, 1], ddof=0)),
        next(iter(counts)),
    )


def first_predicted_fixation(scores: list[FitScore]) -> int:
    """Return the actual fixation number represented by curve index zero."""
    if not scores:
        raise ValueError("At least one selected fit is required.")
    starts = {int(score.first_predicted_fixation) for score in scores}
    if len(starts) != 1 or not starts.issubset({1, 2}):
        raise ValueError(
            f"Selected fits must share first_predicted_fixation 1 or 2, got {starts}."
        )
    return next(iter(starts))


def set_actual_fixation_ticks(
    ax: plt.Axes,
    positions: np.ndarray,
    *,
    required: tuple[int, ...],
) -> None:
    """Use sparse integer ticks while always showing alignment-critical positions."""
    values = np.asarray(positions, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Fixation positions must be a non-empty finite 1D array.")
    lower = float(np.min(values))
    upper = float(np.max(values))
    required_values = np.asarray(required, dtype=np.float64)
    if np.any((required_values < lower) | (required_values > upper)):
        raise ValueError("Required fixation ticks must fall within the plotted positions.")

    if lower == upper:
        ticks = np.array([lower], dtype=np.float64)
        margin = 0.5
    else:
        locator = MaxNLocator(nbins=10, integer=True)
        ticks = np.asarray(locator.tick_values(lower, upper), dtype=np.float64)
        ticks = ticks[(ticks >= lower) & (ticks <= upper)]
        margin = min(0.5, 0.02 * (upper - lower))
    ticks = np.unique(np.concatenate((ticks, required_values)))
    ax.set_xticks(ticks)
    ax.set_xlim(lower - margin, upper + margin)


def compensation_arrays(
    scores: list[FitScore],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not scores:
        raise ValueError("At least one selected fit is required.")
    contrasts: list[float] = []
    beta_magnitudes: list[float] = []
    log_likelihoods: list[float] = []
    for score in scores:
        if score.params is None:
            raise ValueError(f"Fit score does not contain compensation metrics: {score.path}")
        policy = str((score.model_spec or {}).get("exploration_policy", "direct"))
        weight_key = "beta_q" if policy == "lookahead_focal" else "beta_u"
        if weight_key not in score.params:
            raise ValueError(f"Fit score is missing {weight_key}: {score.path}")
        contrast_value = score.policy_signal_contrast
        if contrast_value is None and policy == "direct":
            contrast_value = score.sigma_contrast
        if contrast_value is None:
            raise ValueError(f"Fit score does not contain policy contrast: {score.path}")
        contrast = float(contrast_value)
        beta_magnitude = abs(float(score.params[weight_key]))
        if not np.isfinite(contrast) or contrast <= 0.0:
            raise ValueError(f"policy signal contrast must be finite and positive in {score.path}.")
        if not np.isfinite(beta_magnitude) or beta_magnitude < 0.0:
            raise ValueError(f"|{weight_key}| must be finite and non-negative in {score.path}.")
        contrasts.append(contrast)
        beta_magnitudes.append(beta_magnitude)
        log_likelihoods.append(float(score.log_likelihood))
    contrast_array = np.asarray(contrasts, dtype=np.float64)
    beta_array = np.asarray(beta_magnitudes, dtype=np.float64)
    ll_array = np.asarray(log_likelihoods, dtype=np.float64)
    delta_nll = np.max(ll_array) - ll_array
    effective_scale = contrast_array * beta_array
    return contrast_array, beta_array, delta_nll, effective_scale


def log_log_relationship(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    x_array = np.asarray(x, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64)
    if (
        x_array.shape != y_array.shape
        or x_array.ndim != 1
        or x_array.size < 2
        or np.any(x_array <= 0.0)
        or np.any(y_array <= 0.0)
    ):
        raise ValueError("x and y must be matching positive one-dimensional arrays.")
    slope, intercept = np.polyfit(np.log(x_array), np.log(y_array), deg=1)
    rho = float(spearmanr(x_array, y_array).statistic)
    return rho, float(slope), float(intercept)


def configure_narrow_log_ticks(ax: plt.Axes, values: np.ndarray, axis: str) -> None:
    """Keep log-axis labels readable when values occupy a very narrow range."""
    array = np.asarray(values, dtype=np.float64)
    lower = float(np.min(array))
    upper = float(np.max(array))
    if lower <= 0.0 or np.isclose(lower, upper) or upper / lower >= 1.25:
        return
    target_axis = ax.xaxis if axis == "x" else ax.yaxis
    target_axis.set_major_locator(FixedLocator(np.geomspace(lower, upper, 4)))
    target_axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.6g}"))
    target_axis.set_minor_locator(NullLocator())


def plot_ranked_log_likelihoods(
    scores_by_dataset: dict[str, list[FitScore]],
    output_path: str | Path,
    top_counts: dict[str, int] | None = None,
) -> Path:
    datasets = tuple(scores_by_dataset)
    if not datasets:
        raise ValueError("At least one dataset is required for plotting.")

    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(5.3 * len(datasets), 4.8),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    point_color = "#2F6B9A"
    line_color = "#1F3F58"

    for ax, dataset in zip(axes_flat, datasets, strict=True):
        ranked = ranked_log_likelihoods(scores_by_dataset[dataset])
        ranks = np.arange(1, ranked.size + 1, dtype=np.int64)
        ax.plot(ranks, ranked, color=line_color, linewidth=0.8, alpha=0.55, zorder=1)
        ax.scatter(
            ranks,
            ranked,
            s=14,
            color=point_color,
            edgecolors="white",
            linewidths=0.25,
            alpha=0.9,
            zorder=2,
        )
        if top_counts is not None:
            selected_count = int(top_counts[dataset])
            ax.axvline(
                selected_count + 0.5,
                color="#B14E3A",
                linestyle="--",
                linewidth=1.1,
            )
            ax.text(
                0.97,
                0.95,
                f"selected n={selected_count}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.86, "edgecolor": "none"},
            )
        ax.set_title(f"{dataset}\n(n={ranked.size})", fontsize=11)
        ax.set_xlabel("Fit rank (highest log likelihood first)")
        ax.set_ylabel("Exploration log likelihood")
        ax.set_xlim(0.5, ranked.size + 0.5)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#8A949E")
        ax.spines["bottom"].set_color("#8A949E")
        ax.tick_params(colors="#46515C", labelsize=9)

    fig.suptitle(
        "Exploration fit log likelihood across independent seeds",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_parameter_mean_std(
    scores_by_dataset: dict[str, list[FitScore]],
    top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(scores_by_dataset)
    if set(datasets) != set(top_counts):
        raise ValueError("top_counts must contain exactly the plotted datasets.")
    update_mode = validate_score_update_mode(scores_by_dataset)
    forgetting = validate_score_forgetting(scores_by_dataset)
    policy = validate_score_policy(scores_by_dataset)
    param_keys, param_labels = display_parameters_for_update_mode(
        update_mode, forgetting, policy
    )
    all_scores = [score for scores in scores_by_dataset.values() for score in scores]
    param_pairs = [
        (key, label)
        for key, label in zip(param_keys, param_labels, strict=True)
        if all(score.params is not None and key in score.params for score in all_scores)
    ]
    if not param_pairs:
        raise ValueError("No common display parameters were found in the selected fits.")
    param_keys, param_labels = tuple(zip(*param_pairs, strict=True))

    summaries: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for dataset in datasets:
        selected = select_top_scores(scores_by_dataset[dataset], top_counts[dataset])
        summaries[dataset] = parameter_mean_std(selected, param_keys)

    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(7.1 * len(datasets), 6.2),
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes.ravel()
    x = np.arange(len(param_keys), dtype=np.int64)
    bar_color = "#4E7FA3"
    error_color = "#263746"

    for ax, dataset in zip(axes_flat, datasets, strict=True):
        means, stds = summaries[dataset]
        ax.bar(
            x,
            means,
            yerr=stds,
            width=0.72,
            color=bar_color,
            edgecolor="#31546D",
            linewidth=0.7,
            error_kw={
                "ecolor": error_color,
                "elinewidth": 1.0,
                "capsize": 2.5,
                "capthick": 1.0,
            },
            zorder=2,
        )
        ax.axhline(0.0, color="#59636D", linewidth=0.8, zorder=1)
        ax.set_yscale("symlog", linthresh=0.1, linscale=1.0)
        ax.set_title(f"{dataset}\n(top {top_counts[dataset]} fits)", fontsize=11)
        ax.set_xlabel("Parameter")
        ax.set_ylabel("Mean parameter value +/- 1 std (symlog scale)")
        ax.set_xticks(x)
        ax.set_xticklabels(param_labels, rotation=55, ha="right", fontsize=8)
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#8A949E")
        ax.spines["bottom"].set_color("#8A949E")
        ax.tick_params(axis="y", colors="#46515C", labelsize=9)

    fig.suptitle(
        f"Exploration parameter means and variability among top {update_mode} fits",
        fontsize=14,
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_parameter_boundary_hit_rates(
    scores_by_dataset: dict[str, list[FitScore]],
    top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(scores_by_dataset)
    summaries: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for dataset in datasets:
        selected = select_top_scores(scores_by_dataset[dataset], top_counts[dataset])
        summaries[dataset] = parameter_boundary_hit_rates(selected)
    first_keys = summaries[datasets[0]][0]
    if any(keys != first_keys for keys, _ in summaries.values()):
        raise ValueError("All datasets must use identical optimizer parameter keys.")

    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6.3 * len(datasets), 5.2), sharey=True, squeeze=False
    )
    positions = np.arange(len(first_keys), dtype=np.int64)
    for ax, dataset in zip(axes.ravel(), datasets, strict=True):
        rates = summaries[dataset][1]
        ax.bar(positions, rates, color="#4E7FA3", width=0.72)
        ax.set_title(f"{dataset}\n(top {top_counts[dataset]} fits)", fontsize=11)
        ax.set_xticks(positions)
        ax.set_xticklabels(first_keys, rotation=60, ha="right", fontsize=7.5)
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.set_ylabel("Fits within 0.1% of either bound")
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Optimizer-boundary hit rates among selected fits", fontsize=14, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_uncertainty_over_time(
    scores_by_dataset: dict[str, list[FitScore]],
    top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(scores_by_dataset)
    if set(datasets) != set(top_counts):
        raise ValueError("top_counts must contain exactly the plotted datasets.")

    summaries: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for dataset in datasets:
        selected = select_top_scores(scores_by_dataset[dataset], top_counts[dataset])
        summaries[dataset] = uncertainty_mean_std(selected)

    initialization_modes = {
        str((score.model_spec or {}).get("initialization_mode", "center_observation"))
        for scores in scores_by_dataset.values()
        for score in scores
    }
    if len(initialization_modes) != 1:
        raise ValueError(
            "Uncertainty plots require one initialization_mode, got "
            f"{initialization_modes}."
        )
    initialization_mode = next(iter(initialization_modes))

    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(5.5 * len(datasets), 8.0),
        sharey="row",
        squeeze=False,
    )
    line_color = "#2F6B9A"
    band_color = "#8FB4CF"

    for col, dataset in enumerate(datasets):
        means, stds = summaries[dataset]
        time = np.arange(means.size, dtype=np.int64)
        for row, indices in (
            (0, np.arange(time.size, dtype=np.int64)),
            (1, np.arange(1, time.size, dtype=np.int64)),
        ):
            ax = axes[row, col]
            if indices.size == 0:
                ax.set_visible(False)
                continue
            ax.fill_between(
                time[indices],
                means[indices] - stds[indices],
                means[indices] + stds[indices],
                color=band_color,
                alpha=0.38,
                linewidth=0.0,
                label="Across-seed +/- 1 std",
                zorder=1,
            )
            ax.plot(
                time[indices],
                means[indices],
                color=line_color,
                linewidth=2.0,
                marker="o",
                markersize=3.5,
                label="Across-seed mean",
                zorder=2,
            )
            required_ticks = tuple(
                item for item in (0, 1, 2) if item in set(time[indices].tolist())
            )
            set_actual_fixation_ticks(ax, time[indices], required=required_ticks)
            ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#8A949E")
            ax.spines["bottom"].set_color("#8A949E")
            ax.tick_params(colors="#46515C", labelsize=9)
        axes[0, col].set_title(
            f"{dataset}\n(top {top_counts[dataset]} fits)", fontsize=11
        )
        axes[1, col].set_xlabel("Belief-state index")

    if initialization_mode == "center_observation":
        phase_text = "0 = prior, 1 = after center observation, 2 = after fixation 1"
    else:
        phase_text = "0 = prior, 1 = after fixation 1"
    axes[0, 0].set_ylabel("Mean uncertainty (full scale)")
    axes[1, 0].set_ylabel("Mean uncertainty (post-prior zoom)")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(
        "Mean uncertainty over time across top exploration fits\n" + phase_text,
        fontsize=14,
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_prediction_accuracy_over_time(
    scores_by_dataset: dict[str, list[FitScore]],
    top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(scores_by_dataset)
    if set(datasets) != set(top_counts):
        raise ValueError("top_counts must contain exactly the plotted datasets.")

    summaries: dict[str, tuple[np.ndarray, np.ndarray, float, float, int]] = {}
    for dataset in datasets:
        selected = select_top_scores(scores_by_dataset[dataset], top_counts[dataset])
        summaries[dataset] = (
            *prediction_accuracy_mean_std(selected),
            first_predicted_fixation(selected),
        )

    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(5.5 * len(datasets), 4.8),
        sharey=True,
        squeeze=False,
    )
    axes_flat = axes.ravel()
    line_color = "#2F6B9A"
    band_color = "#8FB4CF"
    overall_color = "#46515C"
    baseline_color = "#C17B32"

    for ax, dataset in zip(axes_flat, datasets, strict=True):
        step_means, step_stds, overall_mean, overall_std, prediction_start = summaries[dataset]
        steps = np.arange(
            prediction_start,
            prediction_start + step_means.size,
            dtype=np.int64,
        )
        ax.fill_between(
            steps,
            np.clip(step_means - step_stds, 0.0, 1.0),
            np.clip(step_means + step_stds, 0.0, 1.0),
            color=band_color,
            alpha=0.38,
            linewidth=0.0,
            label="Across-seed +/- 1 std",
            zorder=1,
        )
        ax.plot(
            steps,
            step_means,
            color=line_color,
            linewidth=2.0,
            marker="o",
            markersize=3.5,
            label="Stepwise mean",
            zorder=2,
        )
        ax.axhline(
            overall_mean,
            color=overall_color,
            linestyle=":",
            linewidth=1.4,
            label="Overall mean",
            zorder=1,
        )
        ax.axhline(
            1.0 / NODE_COUNT,
            color=baseline_color,
            linestyle="--",
            linewidth=1.2,
            label="Random (1/14)",
            zorder=1,
        )
        ax.text(
            0.97,
            0.95,
            f"Overall: {overall_mean:.1%} +/- {overall_std:.1%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax.set_title(f"{dataset}\n(top {top_counts[dataset]} fits)", fontsize=11)
        ax.set_xlabel("Actual fixation number")
        ax.set_ylabel("Top-1 prediction accuracy")
        ax.set_ylim(0.0, 1.0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        set_actual_fixation_ticks(ax, steps, required=(prediction_start,))
        ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#8A949E")
        ax.spines["bottom"].set_color("#8A949E")
        ax.tick_params(colors="#46515C", labelsize=9)

    axes_flat[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle(
        "Top-1 fixation prediction accuracy across top exploration fits",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_beta_u_sigma_contrast_compensation(
    scores_by_dataset: dict[str, list[FitScore]],
    top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(scores_by_dataset)
    if set(datasets) != set(top_counts):
        raise ValueError("top_counts must contain exactly the plotted datasets.")
    policy = validate_score_policy(scores_by_dataset)
    if policy == "lookahead_focal":
        objective = next(
            iter(scores_by_dataset.values())
        )[0].model_spec.get("lookahead_objective", "expected_reward")
        contrast_label = (
            "Decision confidence gain contrast (RMS)"
            if objective == "path_confidence"
            else "Decision lookahead A(f) contrast (RMS)"
        )
        weight_label = "beta_q"
        title = (
            "Compensation between confidence-gain scale and beta_q"
            if objective == "path_confidence"
            else "Compensation between lookahead signal scale and beta_q"
        )
    else:
        contrast_label = "Decision sigma contrast (RMS)"
        weight_label = "|beta_u|"
        title = "Compensation between uncertainty scale and beta_u"

    plot_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    max_delta_nll = 0.0
    for dataset in datasets:
        selected = select_top_scores(scores_by_dataset[dataset], top_counts[dataset])
        arrays = compensation_arrays(selected)
        plot_data[dataset] = arrays
        max_delta_nll = max(max_delta_nll, float(np.max(arrays[2])))
    color_norm = SymLogNorm(
        linthresh=0.05,
        linscale=1.0,
        vmin=0.0,
        vmax=max(0.05, max_delta_nll),
    )

    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(5.7 * len(datasets), 5.1),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    scatter = None
    for ax, dataset in zip(axes_flat, datasets, strict=True):
        contrasts, beta_magnitudes, delta_nll, effective_scale = plot_data[dataset]
        scatter = ax.scatter(
            contrasts,
            beta_magnitudes,
            c=delta_nll,
            cmap="viridis",
            norm=color_norm,
            s=30,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.35,
            zorder=2,
            label="Selected fits",
        )
        positive = beta_magnitudes > 0.0
        relationship_available = bool(
            np.sum(positive) >= 2
            and np.ptp(np.log(contrasts[positive])) > 1e-12
            and np.ptp(np.log(beta_magnitudes[positive])) > 1e-12
        )
        if relationship_available:
            rho, slope, intercept = log_log_relationship(
                contrasts[positive], beta_magnitudes[positive]
            )
            x_grid = np.geomspace(float(np.min(contrasts)), float(np.max(contrasts)), 160)
            ax.plot(
                x_grid,
                np.exp(intercept) * np.power(x_grid, slope),
                color="#B14E3A",
                linewidth=1.6,
                label=f"Log-log fit (slope={slope:.2f})",
                zorder=3,
            )
        else:
            rho = np.nan
            x_grid = None
        median_effective = float(np.median(effective_scale))
        if x_grid is not None:
            ax.plot(
                x_grid,
                median_effective / x_grid,
                color="#46515C",
                linewidth=1.2,
                linestyle="--",
                label="Constant median effective scale",
                zorder=1,
            )
        effective_mean = float(np.mean(effective_scale))
        effective_cv = (
            float(np.std(effective_scale) / effective_mean)
            if effective_mean > 0.0
            else 0.0
        )
        relationship_text = (
            f"Spearman r = {rho:.3f}"
            if relationship_available
            else "Spearman r = n/a (<2 varying fits)"
        )
        ax.text(
            0.04,
            0.96,
            f"{relationship_text}\nEffective-scale CV = {effective_cv:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax.set_xscale("log")
        positive_weights = beta_magnitudes[beta_magnitudes > 0.0]
        linthresh = (
            max(float(np.min(positive_weights)) * 0.1, 1e-6)
            if positive_weights.size
            else 1e-6
        )
        ax.set_yscale("symlog", linthresh=linthresh, linscale=1.0)
        configure_narrow_log_ticks(ax, contrasts, "x")
        ax.set_title(f"{dataset}\n(top {top_counts[dataset]} fits)", fontsize=11)
        ax.set_xlabel(contrast_label)
        ax.set_ylabel(weight_label)
        ax.grid(which="major", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#8A949E")
        ax.spines["bottom"].set_color("#8A949E")
        ax.tick_params(colors="#46515C", labelsize=9)
        ax.legend(frameon=False, fontsize=8, loc="lower left")

    if scatter is None:
        raise RuntimeError("No compensation points were plotted.")
    colorbar = fig.colorbar(scatter, ax=axes_flat.tolist(), fraction=0.025, pad=0.025)
    colorbar.set_label("Delta NLL from best fit (symlog color scale)")
    fig.suptitle(
        title,
        fontsize=14,
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.92, bottom=0.12, top=0.82, wspace=0.28)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def plot_uncertainty_shape_similarity_validation(
    similarities_by_dataset: dict[str, list[ShapeSimilarity]],
    top_counts: dict[str, int],
    output_path: str | Path,
) -> Path:
    datasets = tuple(similarities_by_dataset)
    if set(datasets) != set(top_counts):
        raise ValueError("top_counts must contain exactly the plotted datasets.")

    fig, axes = plt.subplots(
        2,
        len(datasets),
        figsize=(5.7 * len(datasets), 8.2),
        squeeze=False,
    )
    line_color = "#2F6B9A"
    band_color = "#8FB4CF"
    point_color = "#4E7FA3"
    threshold_color = "#B14E3A"

    for col, dataset in enumerate(datasets):
        similarities = similarities_by_dataset[dataset]
        curves = np.vstack([item.normalized_curve for item in similarities])
        curve_mean = np.mean(curves, axis=0)
        curve_std = np.std(curves, axis=0, ddof=0)
        time = np.arange(curves.shape[1], dtype=np.int64)
        ax_curve = axes[0, col]
        for curve in curves:
            ax_curve.plot(time, curve, color=band_color, linewidth=0.65, alpha=0.10)
        ax_curve.fill_between(
            time,
            curve_mean - curve_std,
            curve_mean + curve_std,
            color=band_color,
            alpha=0.35,
            linewidth=0.0,
            label="Across-seed +/- 1 std",
        )
        ax_curve.plot(
            time,
            curve_mean,
            color=line_color,
            linewidth=2.0,
            marker="o",
            markersize=3.2,
            label="Across-seed mean",
        )
        ax_curve.plot(
            time,
            curves[0],
            color="#343B42",
            linewidth=1.2,
            linestyle="--",
            label="Best-LL reference",
        )
        ax_curve.set_title(f"{dataset}\n(top {top_counts[dataset]} fits)", fontsize=11)
        ax_curve.set_xlabel("Completed fixation updates (0 = fixed prior)")
        ax_curve.set_ylabel("Mean sigma / sigma prior")
        required_ticks = (0, 1) if time.size > 1 else (0,)
        set_actual_fixation_ticks(
            ax_curve,
            time,
            required=required_ticks,
        )
        ax_curve.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_curve.spines["top"].set_visible(False)
        ax_curve.spines["right"].set_visible(False)
        if col == 0:
            ax_curve.legend(frameon=False, fontsize=8.2, loc="best")

        metric_values = np.column_stack(
            [
                1.0 - np.asarray([item.cosine for item in similarities]),
                np.asarray([item.aligned_nrmse for item in similarities]),
                np.asarray([item.temporal_nrmse for item in similarities]),
                np.asarray([item.effective_logit_error for item in similarities]),
            ]
        )
        threshold_ratios = metric_values / SHAPE_METRIC_THRESHOLDS[None, :]
        ax_metrics = axes[1, col]
        positions = np.arange(1, len(SHAPE_METRIC_NAMES) + 1, dtype=np.float64)
        ax_metrics.boxplot(
            [threshold_ratios[:, idx] for idx in range(threshold_ratios.shape[1])],
            positions=positions,
            widths=0.5,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": "#D6E5EF", "edgecolor": "#31546D"},
            medianprops={"color": "#1F3F58", "linewidth": 1.4},
            whiskerprops={"color": "#31546D"},
            capprops={"color": "#31546D"},
        )
        for idx, position in enumerate(positions):
            offsets = np.linspace(-0.16, 0.16, threshold_ratios.shape[0])
            ax_metrics.scatter(
                position + offsets,
                threshold_ratios[:, idx],
                s=10,
                color=point_color,
                alpha=0.35,
                linewidths=0.0,
                zorder=2,
            )
        passed = np.all(threshold_ratios <= 1.0, axis=1)
        ax_metrics.axhline(
            1.0,
            color=threshold_color,
            linestyle="--",
            linewidth=1.2,
            label="Validation threshold",
        )
        ax_metrics.text(
            0.97,
            0.95,
            f"All criteria passed: {np.mean(passed):.1%}",
            transform=ax_metrics.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "none"},
        )
        ax_metrics.set_xticks(positions)
        ax_metrics.set_xticklabels(SHAPE_METRIC_NAMES, rotation=30, ha="right", fontsize=8)
        ax_metrics.set_ylabel("Metric / validation threshold")
        ax_metrics.set_ylim(bottom=0.0)
        ax_metrics.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
        ax_metrics.spines["top"].set_visible(False)
        ax_metrics.spines["right"].set_visible(False)
        if col == 0:
            ax_metrics.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.suptitle(
        "Scale-free validation of uncertainty and policy dynamics across top fits",
        fontsize=14,
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96), h_pad=2.2, w_pad=1.4)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def print_uncertainty_shape_similarity_summary(
    similarities_by_dataset: dict[str, list[ShapeSimilarity]],
) -> None:
    for dataset, similarities in similarities_by_dataset.items():
        values = np.column_stack(
            [
                1.0 - np.asarray([item.cosine for item in similarities]),
                np.asarray([item.aligned_nrmse for item in similarities]),
                np.asarray([item.temporal_nrmse for item in similarities]),
                np.asarray([item.effective_logit_error for item in similarities]),
            ]
        )
        passed = np.all(values <= SHAPE_METRIC_THRESHOLDS[None, :], axis=1)
        print(
            f"Shape similarity {dataset}: passed={np.mean(passed):.1%} "
            f"n={len(similarities)}",
            flush=True,
        )
        for metric_idx, metric_name in enumerate(SHAPE_METRIC_NAMES):
            metric = values[:, metric_idx]
            print(
                f"  {metric_name}: median={np.median(metric):.8g} "
                f"p95={np.quantile(metric, 0.95):.8g} max={np.max(metric):.8g}",
                flush=True,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot ranked log likelihoods for multi-seed exploration fits."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=exploration_data_dir("01_predict_sep", "free"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=exploration_staging_figures_dir("01_predict_sep", "free"),
    )
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument(
        "--update-mode",
        choices=("single", "separate"),
        default=None,
        help="Require all loaded fits to use this update mode.",
    )
    parser.add_argument(
        "--top-counts",
        default="auto",
        help="Comma-separated top-fit counts in dataset order, or 'auto' for robust gap detection.",
    )
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument(
        "--expected-counts",
        default=None,
        help="Optional comma-separated dataset=count mapping.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(64, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--rank-only",
        action="store_true",
        help="Only load likelihoods and generate the ranked-likelihood figure.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    datasets = parse_datasets(args.datasets)
    expected_counts = parse_expected_counts(
        args.expected_counts,
        datasets,
        args.expected_count,
    )
    paths_by_dataset = discover_result_paths(
        args.input_dir,
        datasets,
        expected_counts,
    )
    total_results = sum(len(paths) for paths in paths_by_dataset.values())
    print(f"Loading {total_results} fit results with {args.workers} workers...", flush=True)
    scores_by_dataset = (
        load_all_rank_scores(paths_by_dataset, args.workers)
        if args.rank_only
        else load_all_scores(paths_by_dataset, args.workers)
    )
    update_mode = validate_score_update_mode(scores_by_dataset, args.update_mode)
    forgetting, fixed_beta_u = validate_score_optional_config(scores_by_dataset)
    exploration_policy = validate_score_policy(scores_by_dataset)
    print(
        f"Validated update_mode={update_mode} forgetting={forgetting} "
        f"fixed_beta_u={fixed_beta_u} policy={exploration_policy}.",
        flush=True,
    )
    top_counts = resolve_top_count_mapping(args.top_counts, scores_by_dataset, datasets)
    if str(args.top_counts).strip().lower() == "auto":
        for dataset in datasets:
            count, max_gap, threshold, significant = detect_high_quality_count(
                scores_by_dataset[dataset]
            )
            print(
                f"Auto basin {dataset}: selected={count}/{len(scores_by_dataset[dataset])} "
                f"first_gap={max_gap:.9g} threshold={threshold:.9g} "
                f"significant={significant}",
                flush=True,
            )
    likelihood_output = plot_ranked_log_likelihoods(
        scores_by_dataset,
        args.output_dir / LOG_LIKELIHOOD_OUTPUT_FILENAME,
        top_counts,
    )
    if args.rank_only:
        print(f"Wrote {likelihood_output}", flush=True)
        return 0
    parameter_output = plot_parameter_mean_std(
        scores_by_dataset,
        top_counts,
        args.output_dir / PARAMETER_OUTPUT_FILENAME,
    )
    boundary_output = plot_parameter_boundary_hit_rates(
        scores_by_dataset,
        top_counts,
        args.output_dir / BOUNDARY_OUTPUT_FILENAME,
    )
    uncertainty_output = plot_uncertainty_over_time(
        scores_by_dataset,
        top_counts,
        args.output_dir / UNCERTAINTY_OUTPUT_FILENAME,
    )
    accuracy_output = plot_prediction_accuracy_over_time(
        scores_by_dataset,
        top_counts,
        args.output_dir / ACCURACY_OUTPUT_FILENAME,
    )
    compensation_output = plot_beta_u_sigma_contrast_compensation(
        scores_by_dataset,
        top_counts,
        args.output_dir / COMPENSATION_OUTPUT_FILENAME,
    )
    print("Validating full uncertainty-shape similarity...", flush=True)
    similarities_by_dataset = analyze_uncertainty_shape_similarity(
        scores_by_dataset,
        top_counts,
        args.workers,
    )
    print_uncertainty_shape_similarity_summary(similarities_by_dataset)
    shape_validation_output = plot_uncertainty_shape_similarity_validation(
        similarities_by_dataset,
        top_counts,
        args.output_dir / SHAPE_VALIDATION_OUTPUT_FILENAME,
    )
    print(f"Wrote {likelihood_output}", flush=True)
    print(f"Wrote {parameter_output}", flush=True)
    print(f"Wrote {boundary_output}", flush=True)
    print(f"Wrote {uncertainty_output}", flush=True)
    print(f"Wrote {accuracy_output}", flush=True)
    print(f"Wrote {compensation_output}", flush=True)
    print(f"Wrote {shape_validation_output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
