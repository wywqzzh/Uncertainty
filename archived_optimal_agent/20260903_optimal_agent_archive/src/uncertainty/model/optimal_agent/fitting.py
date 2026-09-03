# -*- coding: utf-8 -*-
"""Fit optimal-agent policy parameters to monkey fixation sequences.

This module fits the *policy* induced by the optimal-agent action values.  It
does not roll out the agent's own choices during fitting.  Instead, it
teacher-forces the monkey fixation history, evaluates the optimal-agent values
for ``stop + 14 fixation actions`` at every state, and assigns likelihood with
a softmax policy.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from joblib import Parallel, delayed

from uncertainty.model.optimization import DEFAULT_PARALLEL_BACKEND, _optimize_with_strategy
from uncertainty.task import NODE_COUNT, PATH_COUNT, as_fixation_list
from uncertainty.model.primitives import (
    SIGMA_MAX_CAP,
    as_float64_vector,
    endpoint_lambda,
    endpoint_sigma0_sigma_max,
    sigma0_sigma_max_to_eta_lambda_frac,
)

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - this fitting path requires numba.
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


UTILITY_MODE_CODES = {
    "expected_value": 0,
    "prob_best": 1,
    "risk_adjusted": 2,
    "soft_risk_adjusted": 3,
}

CODE_TO_UTILITY_MODE = {value: key for key, value in UTILITY_MODE_CODES.items()}
OPTIMAL_FIT_LOSS_MODES = {
    "action_nll": 0,
    "fixation_conditional": 1,
}

COMMON_OPTIMAL_FIT_KEYS = (
    "eta_obs_init",
    "lambda_frac_obs_init",
    "eta_obs_explore",
    "lambda_frac_obs_explore",
    "fixation_cost",
    "saccade_cost",
    "action_beta",
    "stop_bias",
)

OPTIMAL_FIT_BOUNDS = {
    "eta_obs_init": (float(np.log(0.005)), float(np.log(10.0))),
    "lambda_frac_obs_init": (0.0, 1.0),
    "eta_obs_explore": (float(np.log(0.005)), float(np.log(10.0))),
    "lambda_frac_obs_explore": (0.0, 1.0),
    "fixation_cost": (0.0, 30.0),
    "saccade_cost": (0.0, 10.0),
    "action_beta": (0.0, 20.0),
    "stop_bias": (-20.0, 20.0),
    "risk_lambda": (0.0, 20.0),
    "soft_utility_tau": (0.05, 30.0),
}

_DEFAULT_ETA_INIT, _DEFAULT_LAMBDA_FRAC_INIT = sigma0_sigma_max_to_eta_lambda_frac(
    0.2,
    2.5,
    SIGMA_MAX_CAP,
)
_DEFAULT_ETA_EXPLORE, _DEFAULT_LAMBDA_FRAC_EXPLORE = sigma0_sigma_max_to_eta_lambda_frac(
    0.2,
    2.5,
    SIGMA_MAX_CAP,
)

DEFAULT_OPTIMAL_FIT_PARAMS = {
    "eta_obs_init": _DEFAULT_ETA_INIT,
    "lambda_frac_obs_init": _DEFAULT_LAMBDA_FRAC_INIT,
    "eta_obs_explore": _DEFAULT_ETA_EXPLORE,
    "lambda_frac_obs_explore": _DEFAULT_LAMBDA_FRAC_EXPLORE,
    "fixation_cost": 1.0,
    "saccade_cost": 0.1,
    "action_beta": 1.0,
    "stop_bias": 0.0,
    "risk_lambda": 0.5,
    "soft_utility_tau": 0.5,
}

DEFAULT_FIXED_PRIOR = {"mu_prior": 3.5, "sigma_prior": 10.0}
FIXED_PROB_BEST_TERMINAL_SCALE = 30.0


def _require_numba() -> None:
    if not NUMBA_AVAILABLE:
        raise ImportError("optimal-agent policy fitting requires numba to be installed.")


def _validate_utility_mode(utility_mode: str) -> str:
    mode = str(utility_mode)
    if mode not in UTILITY_MODE_CODES:
        raise ValueError(f"utility_mode must be one of {tuple(UTILITY_MODE_CODES)}, got {utility_mode!r}.")
    return mode


def _validate_loss_mode(loss_mode: str) -> str:
    mode = str(loss_mode)
    if mode not in OPTIMAL_FIT_LOSS_MODES:
        raise ValueError(f"loss_mode must be one of {tuple(OPTIMAL_FIT_LOSS_MODES)}, got {loss_mode!r}.")
    return mode


def optimal_fit_param_keys(utility_mode: str) -> list[str]:
    """Return fitted parameter keys for one utility mode."""
    mode = _validate_utility_mode(utility_mode)
    keys = list(COMMON_OPTIMAL_FIT_KEYS)
    if mode == "risk_adjusted":
        keys.append("risk_lambda")
    elif mode == "soft_risk_adjusted":
        keys.extend(["risk_lambda", "soft_utility_tau"])
    return keys


def default_optimal_fit_params(utility_mode: str) -> dict[str, float]:
    """Return default starting parameters for one utility mode."""
    return {key: float(DEFAULT_OPTIMAL_FIT_PARAMS[key]) for key in optimal_fit_param_keys(utility_mode)}


def optimal_fit_bounds(utility_mode: str) -> list[tuple[float, float]]:
    """Return scipy-style bounds in parameter-key order."""
    return [tuple(OPTIMAL_FIT_BOUNDS[key]) for key in optimal_fit_param_keys(utility_mode)]


def _pack_params(params: dict[str, float], keys: list[str]) -> np.ndarray:
    return np.asarray([float(params[key]) for key in keys], dtype=np.float64)


def _unpack_params(values: np.ndarray, keys: list[str]) -> dict[str, float]:
    return dict(zip(keys, np.asarray(values, dtype=np.float64).tolist(), strict=True))


def _add_endpoint_derived_params(params: dict[str, float]) -> dict[str, float]:
    out = dict(params)
    for stage in ("init", "explore"):
        eta_key = f"eta_obs_{stage}"
        frac_key = f"lambda_frac_obs_{stage}"
        if eta_key not in out or frac_key not in out:
            continue
        eta_obs = float(out[eta_key])
        lambda_frac_obs = float(out[frac_key])
        sigma0_obs, sigma_max_obs = endpoint_sigma0_sigma_max(
            eta_obs,
            lambda_frac_obs,
            SIGMA_MAX_CAP,
        )
        out[f"lambda_obs_{stage}"] = endpoint_lambda(eta_obs, lambda_frac_obs, SIGMA_MAX_CAP)
        out[f"sigma0_obs_{stage}"] = sigma0_obs
        out[f"sigma_max_obs_{stage}"] = sigma_max_obs
    return out


def _as_param_array(params: np.ndarray | dict[str, float], keys: list[str]) -> np.ndarray:
    if isinstance(params, dict):
        return _pack_params(params, keys)
    array = np.asarray(params, dtype=np.float64)
    if array.shape != (len(keys),):
        raise ValueError(f"param_array must have shape ({len(keys)},), got {array.shape}.")
    return array


def _default_parallel_jobs() -> int:
    return max(1, os.cpu_count() or 1)


def _precompute_observation_eps(
    trial_ids: np.ndarray,
    active_mask: np.ndarray,
    observation_seed: int,
    observation_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_trials, t_max = active_mask.shape
    scale = 1.0 / np.sqrt(float(observation_samples))
    obs_eps_init = np.empty((n_trials, NODE_COUNT), dtype=np.float64)
    obs_eps_explore = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)
    for trial_idx in range(n_trials):
        rng = np.random.default_rng(
            np.random.SeedSequence([int(observation_seed), int(trial_ids[trial_idx])])
        )
        obs_eps_init[trial_idx] = rng.normal(0.0, scale, size=NODE_COUNT)
        for step_idx in range(t_max):
            if active_mask[trial_idx, step_idx]:
                obs_eps_explore[trial_idx, step_idx] = rng.normal(0.0, scale, size=NODE_COUNT)
    return obs_eps_init, obs_eps_explore


def prepare_optimal_fit_data(
    trials: list[dict[str, Any]],
    geom: dict[str, Any],
    *,
    utility_mode: str,
    mu_prior: float = DEFAULT_FIXED_PRIOR["mu_prior"],
    sigma_prior: float = DEFAULT_FIXED_PRIOR["sigma_prior"],
    observation_samples: int = 50,
    observation_seed: int = 1234,
    planning_seed: int = 0,
    mc_samples: int = 16,
    pcs_samples: int = 256,
) -> dict[str, Any]:
    """Prepare padded arrays and fixed CRN for optimal-agent action NLL."""
    _require_numba()
    mode = _validate_utility_mode(utility_mode)
    if not trials:
        raise ValueError("trials must not be empty.")
    if int(observation_samples) < 1:
        raise ValueError("observation_samples must be >= 1.")
    if int(mc_samples) < 1:
        raise ValueError("mc_samples must be >= 1.")
    if int(pcs_samples) < 1:
        raise ValueError("pcs_samples must be >= 1.")
    if float(sigma_prior) <= 0.0:
        raise ValueError("sigma_prior must be positive.")

    fixation_lengths = [len(as_fixation_list(trial["fixation_seq"])) for trial in trials]
    n_trials = len(trials)
    t_max = max(fixation_lengths, default=0)
    node_rewards = np.empty((n_trials, NODE_COUNT), dtype=np.float64)
    fix_padded = np.zeros((n_trials, t_max), dtype=np.int64)
    active_mask = np.zeros((n_trials, t_max), dtype=bool)
    lengths = np.asarray(fixation_lengths, dtype=np.int64)
    trial_ids = np.empty(n_trials, dtype=np.int64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    if path_indices.shape != (PATH_COUNT, 3):
        raise ValueError(f"path_indices must have shape ({PATH_COUNT}, 3), got {path_indices.shape}.")
    path_to_index = {
        tuple(int(node_idx) + 1 for node_idx in path): path_idx
        for path_idx, path in enumerate(path_indices)
    }
    chosen_path_indices = np.full(n_trials, -1, dtype=np.int64)

    for trial_idx, trial in enumerate(trials):
        rewards = as_float64_vector(trial["node_rewards"], NODE_COUNT, "node_rewards")
        fixation_seq = as_fixation_list(trial["fixation_seq"])
        node_rewards[trial_idx] = rewards
        trial_ids[trial_idx] = int(trial.get("trial_id", trial_idx + 1))
        if "chosen_path" in trial:
            chosen_path = tuple(int(node) for node in trial["chosen_path"])
            if chosen_path in path_to_index:
                chosen_path_indices[trial_idx] = int(path_to_index[chosen_path])
        for step_idx, fixation_node in enumerate(fixation_seq):
            fix_padded[trial_idx, step_idx] = int(fixation_node)
            active_mask[trial_idx, step_idx] = True

    obs_eps_init, obs_eps_explore = _precompute_observation_eps(
        trial_ids,
        active_mask,
        int(observation_seed),
        int(observation_samples),
    )

    rng = np.random.default_rng(np.random.SeedSequence([int(planning_seed), int(UTILITY_MODE_CODES[mode])]))
    step_count = int(t_max) + 1
    planning_eps = rng.normal(0.0, 1.0, size=(step_count, int(mc_samples), NODE_COUNT)).astype(np.float64)
    pcs_eps = rng.normal(0.0, 1.0, size=(step_count, int(pcs_samples), NODE_COUNT)).astype(np.float64)

    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    if dist_matrix.shape != (NODE_COUNT + 1, NODE_COUNT + 1):
        raise ValueError(f"dist_matrix must have shape (15, 15), got {dist_matrix.shape}.")

    return {
        "utility_mode": mode,
        "utility_mode_code": int(UTILITY_MODE_CODES[mode]),
        "param_keys": tuple(optimal_fit_param_keys(mode)),
        "node_rewards": node_rewards,
        "fix_padded": fix_padded,
        "active_mask": active_mask,
        "lengths": lengths,
        "trial_ids": trial_ids,
        "chosen_path_indices": chosen_path_indices,
        "obs_eps_init": obs_eps_init,
        "obs_eps_explore": obs_eps_explore,
        "planning_eps": planning_eps,
        "pcs_eps": pcs_eps,
        "dist_matrix": dist_matrix,
        "dist_to_nodes": np.asarray(dist_matrix[:, 1:15], dtype=np.float64),
        "dmax": float(np.max(dist_matrix)),
        "path_indices": path_indices,
        "mu_prior": float(mu_prior),
        "sigma_prior": float(sigma_prior),
        "observation_samples": int(observation_samples),
        "observation_seed": int(observation_seed),
        "planning_seed": int(planning_seed),
        "mc_samples": int(mc_samples),
        "pcs_samples": int(pcs_samples),
        "prob_best_terminal_scale": float(FIXED_PROB_BEST_TERMINAL_SCALE),
        "n_actions": int(np.sum(lengths + 1)),
    }


@njit(cache=True)
def _safe_exp_numba(value: float) -> float:
    if value > 700.0:
        value = 700.0
    return np.exp(value)


@njit(cache=True)
def _obs_noise_sq_numba(
    dist_to_nodes: np.ndarray,
    fixation_node: int,
    node_idx: int,
    eta_obs: float,
    lambda_frac_obs: float,
    dmax: float,
) -> float:
    lambda_obs = lambda_frac_obs * (np.log(SIGMA_MAX_CAP) - eta_obs)
    log_sigma = eta_obs + lambda_obs * (dist_to_nodes[fixation_node, node_idx] / dmax)
    out = _safe_exp_numba(2.0 * log_sigma)
    if out < 1e-16:
        out = 1e-16
    return out


@njit(cache=True)
def _path_stats_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
) -> None:
    for path_idx in range(PATH_COUNT):
        mu_sum = 0.0
        var_sum = 0.0
        for depth_idx in range(3):
            node_idx = path_indices[path_idx, depth_idx]
            mu_sum += mu[node_idx]
            var_sum += sigma[node_idx] * sigma[node_idx]
        mu_path[path_idx] = mu_sum
        sigma_path[path_idx] = np.sqrt(max(var_sum, 1e-16))


@njit(cache=True)
def _terminal_utility_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    utility_mode_code: int,
    risk_lambda: float,
    soft_utility_tau: float,
    prob_best_terminal_scale: float,
    pcs_eps_step: np.ndarray,
) -> float:
    mu_path = np.empty(PATH_COUNT, dtype=np.float64)
    sigma_path = np.empty(PATH_COUNT, dtype=np.float64)
    _path_stats_numba(mu, sigma, path_indices, mu_path, sigma_path)

    if utility_mode_code == 0:
        best = mu_path[0]
        for path_idx in range(1, PATH_COUNT):
            if mu_path[path_idx] > best:
                best = mu_path[path_idx]
        return best

    if utility_mode_code == 2:
        best = mu_path[0] - risk_lambda * sigma_path[0]
        for path_idx in range(1, PATH_COUNT):
            score = mu_path[path_idx] - risk_lambda * sigma_path[path_idx]
            if score > best:
                best = score
        return best

    if utility_mode_code == 3:
        tau = max(soft_utility_tau, 1e-12)
        max_scaled = (mu_path[0] - risk_lambda * sigma_path[0]) / tau
        for path_idx in range(1, PATH_COUNT):
            scaled = (mu_path[path_idx] - risk_lambda * sigma_path[path_idx]) / tau
            if scaled > max_scaled:
                max_scaled = scaled
        total = 0.0
        for path_idx in range(PATH_COUNT):
            scaled = (mu_path[path_idx] - risk_lambda * sigma_path[path_idx]) / tau
            total += np.exp(scaled - max_scaled)
        return tau * (max_scaled + np.log(total))

    counts = np.zeros(PATH_COUNT, dtype=np.float64)
    n_samples = pcs_eps_step.shape[0]
    for sample_idx in range(n_samples):
        best_path_idx = 0
        best_path_value = -1e300
        for path_idx in range(PATH_COUNT):
            path_value = 0.0
            for depth_idx in range(3):
                node_idx = path_indices[path_idx, depth_idx]
                path_value += mu[node_idx] + pcs_eps_step[sample_idx, node_idx] * sigma[node_idx]
            if path_value > best_path_value:
                best_path_value = path_value
                best_path_idx = path_idx
        counts[best_path_idx] += 1.0
    best_count = counts[0]
    for path_idx in range(1, PATH_COUNT):
        if counts[path_idx] > best_count:
            best_count = counts[path_idx]
    return prob_best_terminal_scale * best_count / float(n_samples)


@njit(cache=True)
def _fill_terminal_path_logits_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    path_indices: np.ndarray,
    utility_mode_code: int,
    risk_lambda: float,
    prob_best_terminal_scale: float,
    pcs_eps_step: np.ndarray,
    action_beta: float,
    logits: np.ndarray,
) -> None:
    mu_path = np.empty(PATH_COUNT, dtype=np.float64)
    sigma_path = np.empty(PATH_COUNT, dtype=np.float64)
    _path_stats_numba(mu, sigma, path_indices, mu_path, sigma_path)

    if utility_mode_code == 0:
        for path_idx in range(PATH_COUNT):
            logits[path_idx] = action_beta * mu_path[path_idx]
        return

    if utility_mode_code == 2 or utility_mode_code == 3:
        for path_idx in range(PATH_COUNT):
            logits[path_idx] = action_beta * (mu_path[path_idx] - risk_lambda * sigma_path[path_idx])
        return

    counts = np.zeros(PATH_COUNT, dtype=np.float64)
    n_samples = pcs_eps_step.shape[0]
    for sample_idx in range(n_samples):
        best_path_idx = 0
        best_path_value = -1e300
        for path_idx in range(PATH_COUNT):
            path_value = 0.0
            for depth_idx in range(3):
                node_idx = path_indices[path_idx, depth_idx]
                path_value += mu[node_idx] + pcs_eps_step[sample_idx, node_idx] * sigma[node_idx]
            if path_value > best_path_value:
                best_path_value = path_value
                best_path_idx = path_idx
        counts[best_path_idx] += 1.0
    for path_idx in range(PATH_COUNT):
        logits[path_idx] = action_beta * prob_best_terminal_scale * counts[path_idx] / float(n_samples)


@njit(cache=True)
def _log_denom_numba(logits: np.ndarray, start_idx: int, stop_idx: int) -> float:
    max_logit = logits[start_idx]
    for action_idx in range(start_idx + 1, stop_idx):
        if logits[action_idx] > max_logit:
            max_logit = logits[action_idx]
    exp_sum = 0.0
    for action_idx in range(start_idx, stop_idx):
        exp_sum += np.exp(logits[action_idx] - max_logit)
    return max_logit + np.log(exp_sum)


@njit(cache=True)
def _bayes_update_from_observation_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    observation: np.ndarray,
    fixation_node: int,
    dist_to_nodes: np.ndarray,
    eta_obs: float,
    lambda_frac_obs: float,
    dmax: float,
    out_mu: np.ndarray,
    out_sigma: np.ndarray,
) -> None:
    for node_idx in range(NODE_COUNT):
        prior_sq = sigma[node_idx] * sigma[node_idx]
        if prior_sq < 1e-16:
            prior_sq = 1e-16
        obs_sq = _obs_noise_sq_numba(
            dist_to_nodes,
            fixation_node,
            node_idx,
            eta_obs,
            lambda_frac_obs,
            dmax,
        )
        sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / obs_sq)
        out_mu[node_idx] = sigma_sq_new * (mu[node_idx] / prior_sq + observation[node_idx] / obs_sq)
        out_sigma[node_idx] = np.sqrt(max(sigma_sq_new, 1e-16))


@njit(cache=True)
def _fill_action_logits_numba(
    mu: np.ndarray,
    sigma: np.ndarray,
    current_fixation: int,
    step_idx: int,
    dist_matrix: np.ndarray,
    dist_to_nodes: np.ndarray,
    dmax: float,
    path_indices: np.ndarray,
    planning_eps: np.ndarray,
    pcs_eps: np.ndarray,
    utility_mode_code: int,
    eta_obs_explore: float,
    lambda_frac_obs_explore: float,
    fixation_cost: float,
    saccade_cost: float,
    action_beta: float,
    stop_bias: float,
    risk_lambda: float,
    soft_utility_tau: float,
    prob_best_terminal_scale: float,
    observation_samples: int,
    logits: np.ndarray,
) -> None:
    pcs_eps_step = pcs_eps[step_idx]
    stop = _terminal_utility_numba(
        mu,
        sigma,
        path_indices,
        utility_mode_code,
        risk_lambda,
        soft_utility_tau,
        prob_best_terminal_scale,
        pcs_eps_step,
    )
    logits[0] = action_beta * (stop + stop_bias)

    mu_next = np.empty(NODE_COUNT, dtype=np.float64)
    sigma_next = np.empty(NODE_COUNT, dtype=np.float64)
    observation = np.empty(NODE_COUNT, dtype=np.float64)
    mc_count = planning_eps.shape[1]
    obs_samples = float(observation_samples)

    for fixation_idx in range(NODE_COUNT):
        fixation_node = fixation_idx + 1
        child_total = 0.0
        for sample_idx in range(mc_count):
            for node_idx in range(NODE_COUNT):
                obs_sq = _obs_noise_sq_numba(
                    dist_to_nodes,
                    fixation_node,
                    node_idx,
                    eta_obs_explore,
                    lambda_frac_obs_explore,
                    dmax,
                )
                pred_var = sigma[node_idx] * sigma[node_idx] + obs_sq / obs_samples
                observation[node_idx] = (
                    mu[node_idx]
                    + planning_eps[step_idx, sample_idx, node_idx] * np.sqrt(max(pred_var, 1e-16))
                )
            _bayes_update_from_observation_numba(
                mu,
                sigma,
                observation,
                fixation_node,
                dist_to_nodes,
                eta_obs_explore,
                lambda_frac_obs_explore,
                dmax,
                mu_next,
                sigma_next,
            )
            child_total += _terminal_utility_numba(
                mu_next,
                sigma_next,
                path_indices,
                utility_mode_code,
                risk_lambda,
                soft_utility_tau,
                prob_best_terminal_scale,
                pcs_eps_step,
            )
        q_value = (
            -fixation_cost
            - saccade_cost * dist_matrix[current_fixation, fixation_node]
            + child_total / float(mc_count)
        )
        logits[fixation_node] = action_beta * q_value


@njit(cache=True)
def _negll_optimal_actions_numba_kernel(
    params: np.ndarray,
    utility_mode_code: int,
    loss_mode_code: int,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    lengths: np.ndarray,
    chosen_path_indices: np.ndarray,
    obs_eps_init: np.ndarray,
    obs_eps_explore: np.ndarray,
    planning_eps: np.ndarray,
    pcs_eps: np.ndarray,
    dist_matrix: np.ndarray,
    dist_to_nodes: np.ndarray,
    dmax: float,
    path_indices: np.ndarray,
    mu_prior: float,
    sigma_prior: float,
    observation_samples: int,
    prob_best_terminal_scale: float,
    fixation_loss_weight: float,
    stop_loss_weight: float,
    choice_loss_weight: float,
) -> float:
    eta_obs_init = params[0]
    lambda_frac_obs_init = params[1]
    eta_obs_explore = params[2]
    lambda_frac_obs_explore = params[3]
    fixation_cost = params[4]
    saccade_cost = params[5]
    action_beta = params[6]
    stop_bias = params[7]
    risk_lambda = 0.0
    soft_utility_tau = 1.0
    if utility_mode_code == 2:
        risk_lambda = params[8]
    elif utility_mode_code == 3:
        risk_lambda = params[8]
        soft_utility_tau = params[9]

    nll = 0.0
    n_trials = node_rewards.shape[0]
    mu = np.empty(NODE_COUNT, dtype=np.float64)
    sigma = np.empty(NODE_COUNT, dtype=np.float64)
    mu_next = np.empty(NODE_COUNT, dtype=np.float64)
    sigma_next = np.empty(NODE_COUNT, dtype=np.float64)
    observation = np.empty(NODE_COUNT, dtype=np.float64)
    logits = np.empty(NODE_COUNT + 1, dtype=np.float64)
    path_logits = np.empty(PATH_COUNT, dtype=np.float64)

    for trial_idx in range(n_trials):
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = mu_prior
            sigma[node_idx] = sigma_prior
            obs_sq = _obs_noise_sq_numba(
                dist_to_nodes,
                0,
                node_idx,
                eta_obs_init,
                lambda_frac_obs_init,
                dmax,
            )
            observation[node_idx] = node_rewards[trial_idx, node_idx] + np.sqrt(obs_sq) * obs_eps_init[trial_idx, node_idx]

        _bayes_update_from_observation_numba(
            mu,
            sigma,
            observation,
            0,
            dist_to_nodes,
            eta_obs_init,
            lambda_frac_obs_init,
            dmax,
            mu_next,
            sigma_next,
        )
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = mu_next[node_idx]
            sigma[node_idx] = sigma_next[node_idx]

        current_fixation = 0
        length = lengths[trial_idx]
        for step_idx in range(length + 1):
            _fill_action_logits_numba(
                mu,
                sigma,
                current_fixation,
                step_idx,
                dist_matrix,
                dist_to_nodes,
                dmax,
                path_indices,
                planning_eps,
                pcs_eps,
                utility_mode_code,
                eta_obs_explore,
                lambda_frac_obs_explore,
                fixation_cost,
                saccade_cost,
                action_beta,
                stop_bias,
                risk_lambda,
                soft_utility_tau,
                prob_best_terminal_scale,
                observation_samples,
                logits,
            )

            if step_idx == length:
                if stop_loss_weight > 0.0:
                    log_denom = _log_denom_numba(logits, 0, NODE_COUNT + 1)
                    nll += stop_loss_weight * (log_denom - logits[0])
                if choice_loss_weight > 0.0 and chosen_path_indices[trial_idx] >= 0:
                    _fill_terminal_path_logits_numba(
                        mu,
                        sigma,
                        path_indices,
                        utility_mode_code,
                        risk_lambda,
                        prob_best_terminal_scale,
                        pcs_eps[step_idx],
                        action_beta,
                        path_logits,
                    )
                    log_denom = _log_denom_numba(path_logits, 0, PATH_COUNT)
                    nll += choice_loss_weight * (log_denom - path_logits[chosen_path_indices[trial_idx]])
            else:
                target_action = fix_padded[trial_idx, step_idx]
                if fixation_loss_weight > 0.0:
                    if loss_mode_code == 1:
                        log_denom = _log_denom_numba(logits, 1, NODE_COUNT + 1)
                    else:
                        log_denom = _log_denom_numba(logits, 0, NODE_COUNT + 1)
                    nll += fixation_loss_weight * (log_denom - logits[target_action])

            if step_idx < length:
                fixation_node = fix_padded[trial_idx, step_idx]
                for node_idx in range(NODE_COUNT):
                    obs_sq = _obs_noise_sq_numba(
                        dist_to_nodes,
                        fixation_node,
                        node_idx,
                        eta_obs_explore,
                        lambda_frac_obs_explore,
                        dmax,
                    )
                    observation[node_idx] = (
                        node_rewards[trial_idx, node_idx]
                        + np.sqrt(obs_sq) * obs_eps_explore[trial_idx, step_idx, node_idx]
                    )
                _bayes_update_from_observation_numba(
                    mu,
                    sigma,
                    observation,
                    fixation_node,
                    dist_to_nodes,
                    eta_obs_explore,
                    lambda_frac_obs_explore,
                    dmax,
                    mu_next,
                    sigma_next,
                )
                for node_idx in range(NODE_COUNT):
                    mu[node_idx] = mu_next[node_idx]
                    sigma[node_idx] = sigma_next[node_idx]
                current_fixation = fixation_node

    if nll < 0.0 and nll > -1e-9:
        nll = 0.0
    return nll


def _slice_prepared(prepared: dict[str, Any], start: int, stop: int) -> dict[str, Any]:
    row_keys = {
        "node_rewards",
        "fix_padded",
        "active_mask",
        "lengths",
        "trial_ids",
        "chosen_path_indices",
        "obs_eps_init",
        "obs_eps_explore",
    }
    out = dict(prepared)
    for key in row_keys:
        out[key] = prepared[key][start:stop]
    out["n_actions"] = int(np.sum(out["lengths"] + 1))
    return out


def _chunk_bounds(n_trials: int, n_jobs: int) -> list[tuple[int, int]]:
    chunks = max(1, min(int(n_jobs), int(n_trials)))
    bounds: list[tuple[int, int]] = []
    for chunk_idx in range(chunks):
        start = (chunk_idx * n_trials) // chunks
        stop = ((chunk_idx + 1) * n_trials) // chunks
        if start < stop:
            bounds.append((start, stop))
    return bounds


def negll_optimal_actions_numba(
    param_array: np.ndarray,
    prepared: dict[str, Any],
    *,
    loss_mode: str = "action_nll",
    fixation_loss_weight: float = 1.0,
    stop_loss_weight: float = 1.0,
    choice_loss_weight: float = 0.0,
) -> float:
    """Compute optimal-agent action NLL for a prepared batch using Numba."""
    _require_numba()
    mode = _validate_loss_mode(loss_mode)
    params = _as_param_array(param_array, list(prepared["param_keys"]))
    return float(
        _negll_optimal_actions_numba_kernel(
            params,
            int(prepared["utility_mode_code"]),
            int(OPTIMAL_FIT_LOSS_MODES[mode]),
            np.asarray(prepared["node_rewards"], dtype=np.float64),
            np.asarray(prepared["fix_padded"], dtype=np.int64),
            np.asarray(prepared["lengths"], dtype=np.int64),
            np.asarray(prepared["chosen_path_indices"], dtype=np.int64),
            np.asarray(prepared["obs_eps_init"], dtype=np.float64),
            np.asarray(prepared["obs_eps_explore"], dtype=np.float64),
            np.asarray(prepared["planning_eps"], dtype=np.float64),
            np.asarray(prepared["pcs_eps"], dtype=np.float64),
            np.asarray(prepared["dist_matrix"], dtype=np.float64),
            np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
            float(prepared["dmax"]),
            np.asarray(prepared["path_indices"], dtype=np.int64),
            float(prepared["mu_prior"]),
            float(prepared["sigma_prior"]),
            int(prepared["observation_samples"]),
            float(prepared["prob_best_terminal_scale"]),
            float(fixation_loss_weight),
            float(stop_loss_weight),
            float(choice_loss_weight),
        )
    )


def negll_optimal_actions_batch(
    params: np.ndarray | dict[str, float],
    prepared: dict[str, Any],
    *,
    n_jobs: int = 1,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    loss_mode: str = "action_nll",
    fixation_loss_weight: float = 1.0,
    stop_loss_weight: float = 1.0,
    choice_loss_weight: float = 0.0,
) -> float:
    """Compute optimal-agent action NLL, optionally in parallel over trials."""
    _require_numba()
    mode = _validate_loss_mode(loss_mode)
    keys = list(prepared["param_keys"])
    param_array = _as_param_array(params, keys)
    n_trials = int(prepared["node_rewards"].shape[0])
    if int(n_jobs) <= 1 or n_trials <= 1:
        return negll_optimal_actions_numba(
            param_array,
            prepared,
            loss_mode=mode,
            fixation_loss_weight=fixation_loss_weight,
            stop_loss_weight=stop_loss_weight,
            choice_loss_weight=choice_loss_weight,
        )
    bounds = _chunk_bounds(n_trials, int(n_jobs))
    losses = Parallel(n_jobs=int(n_jobs), backend=parallel_backend)(
        delayed(negll_optimal_actions_numba)(
            param_array,
            _slice_prepared(prepared, start, stop),
            loss_mode=mode,
            fixation_loss_weight=fixation_loss_weight,
            stop_loss_weight=stop_loss_weight,
            choice_loss_weight=choice_loss_weight,
        )
        for start, stop in bounds
    )
    return float(np.sum(np.asarray(losses, dtype=np.float64)))


@njit(cache=True)
def _replay_optimal_beliefs_numba_kernel(
    params: np.ndarray,
    utility_mode_code: int,
    node_rewards: np.ndarray,
    fix_padded: np.ndarray,
    lengths: np.ndarray,
    obs_eps_init: np.ndarray,
    obs_eps_explore: np.ndarray,
    planning_eps: np.ndarray,
    pcs_eps: np.ndarray,
    dist_matrix: np.ndarray,
    dist_to_nodes: np.ndarray,
    dmax: float,
    path_indices: np.ndarray,
    mu_prior: float,
    sigma_prior: float,
    observation_samples: int,
    prob_best_terminal_scale: float,
    mu_out: np.ndarray,
    sigma_out: np.ndarray,
    mu_path_out: np.ndarray,
    sigma_path_out: np.ndarray,
    fix_prob_out: np.ndarray,
) -> None:
    eta_obs_init = params[0]
    lambda_frac_obs_init = params[1]
    eta_obs_explore = params[2]
    lambda_frac_obs_explore = params[3]
    fixation_cost = params[4]
    saccade_cost = params[5]
    action_beta = params[6]
    stop_bias = params[7]
    risk_lambda = 0.0
    soft_utility_tau = 1.0
    if utility_mode_code == 2:
        risk_lambda = params[8]
    elif utility_mode_code == 3:
        risk_lambda = params[8]
        soft_utility_tau = params[9]

    n_trials = node_rewards.shape[0]
    mu = np.empty(NODE_COUNT, dtype=np.float64)
    sigma = np.empty(NODE_COUNT, dtype=np.float64)
    mu_next = np.empty(NODE_COUNT, dtype=np.float64)
    sigma_next = np.empty(NODE_COUNT, dtype=np.float64)
    observation = np.empty(NODE_COUNT, dtype=np.float64)
    logits = np.empty(NODE_COUNT + 1, dtype=np.float64)
    mu_path = np.empty(PATH_COUNT, dtype=np.float64)
    sigma_path = np.empty(PATH_COUNT, dtype=np.float64)

    for trial_idx in range(n_trials):
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = mu_prior
            sigma[node_idx] = sigma_prior
            obs_sq = _obs_noise_sq_numba(
                dist_to_nodes,
                0,
                node_idx,
                eta_obs_init,
                lambda_frac_obs_init,
                dmax,
            )
            observation[node_idx] = (
                node_rewards[trial_idx, node_idx]
                + np.sqrt(obs_sq) * obs_eps_init[trial_idx, node_idx]
            )

        _bayes_update_from_observation_numba(
            mu,
            sigma,
            observation,
            0,
            dist_to_nodes,
            eta_obs_init,
            lambda_frac_obs_init,
            dmax,
            mu_next,
            sigma_next,
        )
        for node_idx in range(NODE_COUNT):
            mu[node_idx] = mu_next[node_idx]
            sigma[node_idx] = sigma_next[node_idx]
            mu_out[trial_idx, 0, node_idx] = mu[node_idx]
            sigma_out[trial_idx, 0, node_idx] = sigma[node_idx]
        _path_stats_numba(mu, sigma, path_indices, mu_path, sigma_path)
        for path_idx in range(PATH_COUNT):
            mu_path_out[trial_idx, 0, path_idx] = mu_path[path_idx]
            sigma_path_out[trial_idx, 0, path_idx] = sigma_path[path_idx]

        current_fixation = 0
        length = lengths[trial_idx]
        for step_idx in range(length):
            _fill_action_logits_numba(
                mu,
                sigma,
                current_fixation,
                step_idx,
                dist_matrix,
                dist_to_nodes,
                dmax,
                path_indices,
                planning_eps,
                pcs_eps,
                utility_mode_code,
                eta_obs_explore,
                lambda_frac_obs_explore,
                fixation_cost,
                saccade_cost,
                action_beta,
                stop_bias,
                risk_lambda,
                soft_utility_tau,
                prob_best_terminal_scale,
                observation_samples,
                logits,
            )

            max_fix_logit = logits[1]
            for node_action in range(2, NODE_COUNT + 1):
                if logits[node_action] > max_fix_logit:
                    max_fix_logit = logits[node_action]
            exp_sum = 0.0
            for node_action in range(1, NODE_COUNT + 1):
                exp_sum += np.exp(logits[node_action] - max_fix_logit)
            for node_action in range(1, NODE_COUNT + 1):
                fix_prob_out[trial_idx, step_idx, node_action - 1] = (
                    np.exp(logits[node_action] - max_fix_logit) / exp_sum
                )

            fixation_node = fix_padded[trial_idx, step_idx]
            for node_idx in range(NODE_COUNT):
                obs_sq = _obs_noise_sq_numba(
                    dist_to_nodes,
                    fixation_node,
                    node_idx,
                    eta_obs_explore,
                    lambda_frac_obs_explore,
                    dmax,
                )
                observation[node_idx] = (
                    node_rewards[trial_idx, node_idx]
                    + np.sqrt(obs_sq) * obs_eps_explore[trial_idx, step_idx, node_idx]
                )
            _bayes_update_from_observation_numba(
                mu,
                sigma,
                observation,
                fixation_node,
                dist_to_nodes,
                eta_obs_explore,
                lambda_frac_obs_explore,
                dmax,
                mu_next,
                sigma_next,
            )
            for node_idx in range(NODE_COUNT):
                mu[node_idx] = mu_next[node_idx]
                sigma[node_idx] = sigma_next[node_idx]
                mu_out[trial_idx, step_idx + 1, node_idx] = mu[node_idx]
                sigma_out[trial_idx, step_idx + 1, node_idx] = sigma[node_idx]
            _path_stats_numba(mu, sigma, path_indices, mu_path, sigma_path)
            for path_idx in range(PATH_COUNT):
                mu_path_out[trial_idx, step_idx + 1, path_idx] = mu_path[path_idx]
                sigma_path_out[trial_idx, step_idx + 1, path_idx] = sigma_path[path_idx]
            current_fixation = fixation_node


def replay_optimal_fit_beliefs(
    params: np.ndarray | dict[str, float],
    prepared: dict[str, Any],
) -> dict[str, Any]:
    """Replay monkey fixations under fitted optimal-agent parameters.

    The returned payload mirrors the saved exploration-belief payload used by
    descriptive diagnostics, but it is kept in memory by callers unless they
    explicitly save it.
    """
    _require_numba()
    keys = list(prepared["param_keys"])
    param_array = _as_param_array(params, keys)
    n_trials = int(prepared["node_rewards"].shape[0])
    t_max = int(prepared["fix_padded"].shape[1])
    mu_out = np.full((n_trials, t_max + 1, NODE_COUNT), np.nan, dtype=np.float64)
    sigma_out = np.full((n_trials, t_max + 1, NODE_COUNT), np.nan, dtype=np.float64)
    mu_path_out = np.full((n_trials, t_max + 1, PATH_COUNT), np.nan, dtype=np.float64)
    sigma_path_out = np.full((n_trials, t_max + 1, PATH_COUNT), np.nan, dtype=np.float64)
    fix_prob_out = np.full((n_trials, t_max, NODE_COUNT), np.nan, dtype=np.float64)
    _replay_optimal_beliefs_numba_kernel(
        param_array,
        int(prepared["utility_mode_code"]),
        np.asarray(prepared["node_rewards"], dtype=np.float64),
        np.asarray(prepared["fix_padded"], dtype=np.int64),
        np.asarray(prepared["lengths"], dtype=np.int64),
        np.asarray(prepared["obs_eps_init"], dtype=np.float64),
        np.asarray(prepared["obs_eps_explore"], dtype=np.float64),
        np.asarray(prepared["planning_eps"], dtype=np.float64),
        np.asarray(prepared["pcs_eps"], dtype=np.float64),
        np.asarray(prepared["dist_matrix"], dtype=np.float64),
        np.asarray(prepared["dist_to_nodes"], dtype=np.float64),
        float(prepared["dmax"]),
        np.asarray(prepared["path_indices"], dtype=np.int64),
        float(prepared["mu_prior"]),
        float(prepared["sigma_prior"]),
        int(prepared["observation_samples"]),
        float(prepared["prob_best_terminal_scale"]),
        mu_out,
        sigma_out,
        mu_path_out,
        sigma_path_out,
        fix_prob_out,
    )

    belief_trajs: list[dict[str, Any]] = []
    final_beliefs: list[dict[str, Any]] = []
    trial_ids = [int(value) for value in np.asarray(prepared["trial_ids"], dtype=np.int64)]
    lengths = np.asarray(prepared["lengths"], dtype=np.int64)
    fix_padded = np.asarray(prepared["fix_padded"], dtype=np.int64)
    for trial_idx, trial_id in enumerate(trial_ids):
        length = int(lengths[trial_idx])
        traj = {
            "mu_traj": mu_out[trial_idx, : length + 1].copy(),
            "sigma_traj": sigma_out[trial_idx, : length + 1].copy(),
            "mu_path_traj": mu_path_out[trial_idx, : length + 1].copy(),
            "sigma_path_traj": sigma_path_out[trial_idx, : length + 1].copy(),
            "fix_prob_seq": [fix_prob_out[trial_idx, step_idx].copy() for step_idx in range(length)],
            "fixation_seq": [int(node) for node in fix_padded[trial_idx, :length]],
        }
        belief_trajs.append(traj)
        final_beliefs.append(
            {
                "trial_id": trial_id,
                "mu": traj["mu_traj"][-1].copy(),
                "sigma": traj["sigma_traj"][-1].copy(),
                "mu_path": traj["mu_path_traj"][-1].copy(),
                "sigma_path": traj["sigma_path_traj"][-1].copy(),
            }
        )

    return {
        "belief_trajs": belief_trajs,
        "final_beliefs": final_beliefs,
        "trial_ids": trial_ids,
        "n_trials": n_trials,
        "metadata": {
            "utility_mode": prepared["utility_mode"],
            "observation_mode": "sampled_mean",
            "observation_samples": int(prepared["observation_samples"]),
            "observation_seed": int(prepared["observation_seed"]),
            "planning_seed": int(prepared["planning_seed"]),
        },
    }


def fit_optimal_policy(
    trials: list[dict[str, Any]],
    geom: dict[str, Any],
    *,
    utility_mode: str,
    init_params: dict[str, float] | None = None,
    mu_prior: float = DEFAULT_FIXED_PRIOR["mu_prior"],
    sigma_prior: float = DEFAULT_FIXED_PRIOR["sigma_prior"],
    observation_samples: int = 50,
    observation_seed: int = 1234,
    planning_seed: int = 0,
    mc_samples: int = 16,
    pcs_samples: int = 256,
    optimizer: str = "lbfgsb",
    n_restarts: int = 3,
    seed: int = 0,
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    loss_mode: str = "action_nll",
    fixation_loss_weight: float = 1.0,
    stop_loss_weight: float = 1.0,
    choice_loss_weight: float = 0.0,
    verbose: bool = False,
    prepared_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit one utility mode by minimizing monkey action NLL."""
    _require_numba()
    mode = _validate_utility_mode(utility_mode)
    fit_loss_mode = _validate_loss_mode(loss_mode)
    keys = optimal_fit_param_keys(mode)
    x0_dict = default_optimal_fit_params(mode)
    if init_params is not None:
        unknown = sorted(set(init_params) - set(keys))
        if unknown:
            raise ValueError(f"Unknown init params for {mode}: {unknown}")
        x0_dict.update({key: float(value) for key, value in init_params.items()})
    x0 = _pack_params(x0_dict, keys)
    bounds = optimal_fit_bounds(mode)
    jobs = _default_parallel_jobs() if n_jobs is None else int(n_jobs)
    prepared = prepared_data or prepare_optimal_fit_data(
        trials,
        geom,
        utility_mode=mode,
        mu_prior=mu_prior,
        sigma_prior=sigma_prior,
        observation_samples=observation_samples,
        observation_seed=observation_seed,
        planning_seed=planning_seed,
        mc_samples=mc_samples,
        pcs_samples=pcs_samples,
    )

    def objective(x: np.ndarray) -> float:
        value = negll_optimal_actions_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            n_jobs=jobs,
            parallel_backend=parallel_backend,
            loss_mode=fit_loss_mode,
            fixation_loss_weight=float(fixation_loss_weight),
            stop_loss_weight=float(stop_loss_weight),
            choice_loss_weight=float(choice_loss_weight),
        )
        if not np.isfinite(value):
            return float("inf")
        return float(value)

    best_x, best_nll = _optimize_with_strategy(
        objective=objective,
        x0_base=x0,
        bounds=bounds,
        seed=int(seed),
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name=f"optimal_{mode}",
        lbfgsb_options={"maxiter": 300, "ftol": 1e-8, "gtol": 1e-5},
    )
    params = _add_endpoint_derived_params(_unpack_params(best_x, keys))
    n_actions = int(prepared["n_actions"])
    return {
        "utility_mode": mode,
        "params": params,
        "param_keys": keys,
        "bounds": dict(zip(keys, bounds, strict=True)),
        "nll": float(best_nll),
        "mean_nll": float(best_nll / max(n_actions, 1)),
        "n_actions": n_actions,
        "n_trials": int(prepared["node_rewards"].shape[0]),
        "fixed": {
            "mu_prior": float(mu_prior),
            "sigma_prior": float(sigma_prior),
            "prob_best_terminal_scale": float(FIXED_PROB_BEST_TERMINAL_SCALE),
            "observation_samples": int(observation_samples),
            "observation_seed": int(observation_seed),
            "planning_seed": int(planning_seed),
            "mc_samples": int(mc_samples),
            "pcs_samples": int(pcs_samples),
            "planning_depth": 1,
            "execution_observation_mode": "sampled_mean",
            "loss_mode": fit_loss_mode,
            "fixation_loss_weight": float(fixation_loss_weight),
            "stop_loss_weight": float(stop_loss_weight),
            "choice_loss_weight": float(choice_loss_weight),
        },
        "optimizer": str(optimizer),
        "n_restarts": int(n_restarts),
        "seed": int(seed),
        "n_jobs": int(jobs),
    }


def save_optimal_fit_payload(result: dict[str, Any], path: str | Path) -> Path:
    """Save one fitted utility-mode result as a compressed joblib payload."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, output_path, compress=3)
    return output_path


__all__ = [
    "CODE_TO_UTILITY_MODE",
    "COMMON_OPTIMAL_FIT_KEYS",
    "DEFAULT_FIXED_PRIOR",
    "DEFAULT_OPTIMAL_FIT_PARAMS",
    "FIXED_PROB_BEST_TERMINAL_SCALE",
    "OPTIMAL_FIT_BOUNDS",
    "OPTIMAL_FIT_LOSS_MODES",
    "UTILITY_MODE_CODES",
    "default_optimal_fit_params",
    "fit_optimal_policy",
    "negll_optimal_actions_batch",
    "negll_optimal_actions_numba",
    "optimal_fit_bounds",
    "optimal_fit_param_keys",
    "prepare_optimal_fit_data",
    "replay_optimal_fit_beliefs",
    "save_optimal_fit_payload",
]
