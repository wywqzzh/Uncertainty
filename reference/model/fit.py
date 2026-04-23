from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .batch import (
    EXPLORE_FIXED_PARAMS,
    negll_choice_batch,
    negll_exploration_batch,
    negll_stopping_batch,
    prepare_choice_data,
    prepare_exploration_data,
    prepare_stopping_data,
)
from .forward import load_belief_trajs, run_trials_forward, save_belief_trajs
from .utils import normalize_model_spec

EXPLORE_BOUNDS_BASE = {
    "sigma_prior": (0.2, 60.0),
    "sigma_obs": (0.005, 2.0),
    "alpha_obs": (0.005, 2.0),
    "sigma_obs_init": (0.005, 2.0),
    "sigma_obs_explore": (0.005, 2.0),
    "alpha_obs_init": (0.005, 2.0),
    "alpha_obs_explore": (0.00001, 10.0),
    "beta_v": (0.0, 20.0),
    "beta_u": (-100.0, 100.0),
    "beta_d": (0.0, 3.0),
    "beta_side": (-3.0, 3.0),
    "beta_switch": (-3.0, 3.0),
    "beta_class1": (-6.0, 6.0),
    "beta_class2": (-6.0, 6.0),
    "beta_class3": (-6.0, 6.0),
}
STOP_BOUNDS = {"theta_stop": (-8.0, 15.0), "beta_s": (0.01, 30.0)}
CHOICE_BOUNDS = {"beta_choice_v": (0.0, 20.0), "beta_choice_u": (-100.0, 100.0)}
STOP_KEYS = list(STOP_BOUNDS.keys())
CHOICE_KEYS = list(CHOICE_BOUNDS.keys())
OPTIMIZER_CHOICES = ("lbfgsb", "de", "de_lbfgsb", "cmaes")


def get_explore_keys(model_spec: dict | None = None) -> list[str]:
    spec = normalize_model_spec(model_spec)
    keys = ["sigma_prior"]
    if spec["update_mode"] == "single":
        keys.extend(["sigma_obs", "alpha_obs"])
    elif spec["update_mode"] == "init_sigma":
        keys.extend(["sigma_obs_init", "sigma_obs_explore", "alpha_obs"])
    else:
        keys.extend(["sigma_obs_init", "alpha_obs_init", "sigma_obs_explore", "alpha_obs_explore"])
    keys.extend(["beta_v", "beta_u", "beta_d"])
    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        keys.append("beta_side")
    if "switch" in enabled:
        keys.append("beta_switch")
    if "class" in enabled:
        keys.extend(["beta_class1", "beta_class2", "beta_class3"])
    return keys


def get_default_explore_params(model_spec: dict | None = None) -> dict[str, float]:
    spec = normalize_model_spec(model_spec)
    params: dict[str, float] = {"sigma_prior": 10.0, "beta_v": 0.33, "beta_u": 3.0, "beta_d": 0.0}
    if spec["update_mode"] == "single":
        params.update({"sigma_obs": 0.2, "alpha_obs": 0.15})
    elif spec["update_mode"] == "init_sigma":
        params.update({"sigma_obs_init": 0.2, "sigma_obs_explore": 0.2, "alpha_obs": 0.15})
    else:
        params.update({
            "sigma_obs_init": 0.2,
            "alpha_obs_init": 0.15,
            "sigma_obs_explore": 0.2,
            "alpha_obs_explore": 0.15,
        })
    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        params["beta_side"] = 0.0
    if "switch" in enabled:
        params["beta_switch"] = 0.0
    if "class" in enabled:
        params["beta_class1"] = 0.0
        params["beta_class2"] = 0.0
        params["beta_class3"] = 0.0
    return params


def _pack(params: dict, keys: list[str]) -> np.ndarray:
    return np.array([float(params[key]) for key in keys], dtype=np.float64)


def _unpack(x: np.ndarray, keys: list[str]) -> dict:
    return dict(zip(keys, np.asarray(x, dtype=np.float64).tolist(), strict=True))


def _bounds_list(bounds_dict: dict, keys: list[str]) -> list[tuple[float, float]]:
    return [tuple(bounds_dict[key]) for key in keys]


def _jittered_start(x0_base: np.ndarray, bounds: list[tuple[float, float]], rng: np.random.Generator, restart_idx: int) -> np.ndarray:
    if restart_idx == 0:
        return x0_base.copy()
    lower = np.array([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.array([bound[1] for bound in bounds], dtype=np.float64)
    scale = np.maximum(upper - lower, 1e-6)
    x0 = x0_base + rng.normal(loc=0.0, scale=0.05 * scale, size=x0_base.shape[0])
    return np.clip(x0, lower, upper)


def _print_verbose(verbose: bool, message: str) -> None:
    if verbose:
        print(message)


def _make_callback(objective, stage_name: str, restart_idx: int, verbose: bool):
    if not verbose:
        return None
    state = {"iter_idx": 0}
    def callback(xk: np.ndarray) -> None:
        state["iter_idx"] += 1
        loss = float(objective(np.asarray(xk, dtype=np.float64)))
        print(f"[{stage_name}] restart={restart_idx + 1} iter={state['iter_idx']} negll={loss:.6f}")
    return callback


def _validate_optimizer(optimizer: str) -> str:
    optimizer_name = str(optimizer).lower()
    if optimizer_name not in OPTIMIZER_CHOICES:
        raise ValueError(f"optimizer must be one of {OPTIMIZER_CHOICES}, got {optimizer!r}.")
    return optimizer_name


def _warn_if_restarts_ignored(n_restarts: int, optimizer: str, stage_name: str) -> None:
    if optimizer != "lbfgsb" and int(n_restarts) != 1:
        print(f"[{stage_name}] optimizer={optimizer} ignores n_restarts={n_restarts}; using a single global run.")


def _run_lbfgsb(objective, x0_base: np.ndarray, bounds: list[tuple[float, float]], seed: int, verbose: bool, n_restarts: int, stage_name: str, options: dict[str, float | int]) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_val = np.inf
    best_x = x0_base.copy()
    for restart_idx in range(max(1, int(n_restarts))):
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        _print_verbose(verbose, f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} start_negll={objective(x0):.6f}")
        result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options=options, callback=_make_callback(objective, stage_name, restart_idx, verbose))
        _print_verbose(verbose, f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} done_negll={float(result.fun):.6f} success={bool(result.success)}")
        if result.fun < best_val:
            best_val = float(result.fun)
            best_x = np.asarray(result.x, dtype=np.float64)
    return best_x, float(best_val)


def _run_de(objective, bounds: list[tuple[float, float]], seed: int, verbose: bool, stage_name: str) -> tuple[np.ndarray, float]:
    _print_verbose(verbose, f"[{stage_name}] optimizer=de start_global_search")
    result = differential_evolution(objective, bounds=bounds, seed=int(seed), polish=False, workers=1)
    return np.asarray(result.x, dtype=np.float64), float(result.fun)


def _run_cmaes(objective, x0_base: np.ndarray, bounds: list[tuple[float, float]], seed: int, verbose: bool, stage_name: str) -> tuple[np.ndarray, float]:
    try:
        import cma
    except ImportError as exc:
        raise ImportError("optimizer='cmaes' requires package 'cma'.") from exc
    lower = np.array([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.array([bound[1] for bound in bounds], dtype=np.float64)
    x0 = np.clip(np.asarray(x0_base, dtype=np.float64), lower, upper)
    sigma0 = max(1e-6, 0.2 * float(np.mean(np.maximum(upper - lower, 1e-6))))
    es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, {"bounds": [lower.tolist(), upper.tolist()], "seed": int(seed), "verb_log": 0, "verb_disp": 0})
    while not es.stop():
        solutions = es.ask()
        values = [float(objective(np.asarray(solution, dtype=np.float64))) for solution in solutions]
        es.tell(solutions, values)
    return np.asarray(es.result.xbest, dtype=np.float64), float(es.result.fbest)


def _optimize_with_strategy(objective, x0_base: np.ndarray, bounds: list[tuple[float, float]], seed: int, verbose: bool, optimizer: str, n_restarts: int, stage_name: str, lbfgsb_options: dict[str, float | int]) -> tuple[np.ndarray, float]:
    optimizer_name = _validate_optimizer(optimizer)
    _warn_if_restarts_ignored(n_restarts, optimizer_name, stage_name)
    if optimizer_name == "lbfgsb":
        return _run_lbfgsb(objective, x0_base, bounds, seed, verbose, n_restarts, stage_name, lbfgsb_options)
    if optimizer_name == "de":
        return _run_de(objective, bounds, seed, verbose, stage_name)
    if optimizer_name == "de_lbfgsb":
        de_x, _ = _run_de(objective, bounds, seed, verbose, stage_name)
        polish_result = minimize(objective, de_x, method="L-BFGS-B", bounds=bounds, options=lbfgsb_options)
        return np.asarray(polish_result.x, dtype=np.float64), float(polish_result.fun)
    return _run_cmaes(objective, x0_base, bounds, seed, verbose, stage_name)


def fit_exploration(trials: list[dict], geom: dict, init_explore_params: dict, model_spec: dict | None = None, n_restarts: int = 10, seed: int = 0, verbose: bool = False, optimizer: str = "lbfgsb", backend: str = "numba", n_jobs: int = 1, prepared_data: dict | None = None) -> tuple[dict, float]:
    spec = normalize_model_spec(model_spec)
    keys = get_explore_keys(spec)
    bounds = _bounds_list(EXPLORE_BOUNDS_BASE, keys)
    x0_base = _pack(init_explore_params, keys)
    prepared = prepared_data if prepared_data is not None else prepare_exploration_data(trials, geom, spec, keys)
    def objective(x: np.ndarray) -> float:
        return negll_exploration_batch(np.asarray(x, dtype=np.float64), prepared, backend=backend, n_jobs=n_jobs)
    best_x, best_val = _optimize_with_strategy(objective, x0_base, bounds, seed, verbose, optimizer, n_restarts, "exploration", {"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7})
    best_params = {**EXPLORE_FIXED_PARAMS, **_unpack(best_x, keys)}
    return best_params, -best_val


def compute_belief_trajectories(explore_params: dict, trials: list[dict], geom: dict, model_spec: dict | None = None) -> tuple[list[dict], dict | None]:
    return run_trials_forward(explore_params, trials, geom, model_spec=model_spec)


def fit_stopping(belief_trajs: list[dict], init_stop_params: dict, n_restarts: int = 10, seed: int = 0, verbose: bool = False, optimizer: str = "lbfgsb", backend: str = "numba", n_jobs: int = 1, prepared_data: dict | None = None) -> tuple[dict, float]:
    prepared = prepared_data if prepared_data is not None else prepare_stopping_data(belief_trajs)
    bounds = _bounds_list(STOP_BOUNDS, STOP_KEYS)
    x0_base = _pack(init_stop_params, STOP_KEYS)
    def objective(x: np.ndarray) -> float:
        return negll_stopping_batch(np.asarray(x, dtype=np.float64), prepared, backend=backend, n_jobs=n_jobs)
    best_x, best_val = _optimize_with_strategy(objective, x0_base, bounds, seed, verbose, optimizer, n_restarts, "stopping", {"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7})
    return _unpack(best_x, STOP_KEYS), -best_val


def fit_choice(trials: list[dict], belief_trajs: list[dict], geom: dict, init_choice_params: dict, model_spec: dict | None = None, n_restarts: int = 10, seed: int = 0, verbose: bool = False, optimizer: str = "lbfgsb", backend: str = "numba", n_jobs: int = 1, prepared_data: dict | None = None) -> tuple[dict, float]:
    spec = normalize_model_spec(model_spec)
    prepared = prepared_data if prepared_data is not None else prepare_choice_data(trials, belief_trajs, geom, spec)
    bounds = _bounds_list(CHOICE_BOUNDS, CHOICE_KEYS)
    x0_base = _pack(init_choice_params, CHOICE_KEYS)
    def objective(x: np.ndarray) -> float:
        return negll_choice_batch(np.asarray(x, dtype=np.float64), prepared, backend=backend, n_jobs=n_jobs)
    best_x, best_val = _optimize_with_strategy(objective, x0_base, bounds, seed, verbose, optimizer, n_restarts, "choice", {"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7})
    return _unpack(best_x, CHOICE_KEYS), -best_val


def fit_subject(trials: list[dict], geom: dict, init_params: dict, model_spec: dict | None = None, n_restarts: int = 10, belief_save_path: str | None = None, verbose: bool = False, optimizer: str = "lbfgsb", backend: str = "numba", n_jobs: int = 1) -> dict:
    spec = normalize_model_spec(model_spec)
    explore_keys = get_explore_keys(spec)
    init_explore = {key: init_params[key] for key in explore_keys}
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}
    explore_params, ll_explore = fit_exploration(trials, geom, init_explore, model_spec=spec, n_restarts=n_restarts, verbose=verbose, optimizer=optimizer, backend=backend, n_jobs=n_jobs)
    belief_trajs, _ = compute_belief_trajectories(explore_params, trials, geom, model_spec=spec)
    if belief_save_path:
        save_belief_trajs(belief_trajs, belief_save_path)
    stop_params, ll_stop = fit_stopping(belief_trajs, init_stop, n_restarts=n_restarts, verbose=verbose, optimizer=optimizer, backend=backend, n_jobs=n_jobs)
    choice_params, ll_choice = fit_choice(trials, belief_trajs, geom, init_choice, model_spec=spec, n_restarts=n_restarts, verbose=verbose, optimizer=optimizer, backend=backend, n_jobs=n_jobs)
    return {"explore": {"params": explore_params, "ll": ll_explore}, "stop": {"params": stop_params, "ll": ll_stop}, "choice": {"params": choice_params, "ll": ll_choice}}


def fit_subject_from_saved(trials: list[dict], geom: dict, belief_load_path: str, init_params: dict, model_spec: dict | None = None, n_restarts: int = 10, verbose: bool = False, optimizer: str = "lbfgsb", backend: str = "numba", n_jobs: int = 1) -> dict:
    spec = normalize_model_spec(model_spec)
    belief_trajs = load_belief_trajs(belief_load_path)
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}
    stop_params, ll_stop = fit_stopping(belief_trajs, init_stop, n_restarts=n_restarts, verbose=verbose, optimizer=optimizer, backend=backend, n_jobs=n_jobs)
    choice_params, ll_choice = fit_choice(trials, belief_trajs, geom, init_choice, model_spec=spec, n_restarts=n_restarts, verbose=verbose, optimizer=optimizer, backend=backend, n_jobs=n_jobs)
    return {"stop": {"params": stop_params, "ll": ll_stop}, "choice": {"params": choice_params, "ll": ll_choice}}
