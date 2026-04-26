from __future__ import annotations

import os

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
from .constants import (
    CHOICE_BOUNDS,
    DEFAULT_MODEL_SPEC,
    DEFAULT_PARALLEL_BACKEND,
    EXPLORE_BOUNDS_BASE,
    OPTIMIZER_CHOICES,
    STOP_BOUNDS,
)
from .forward import load_belief_trajs, run_trials_forward, save_belief_trajs
from .utils import normalize_model_spec

STOP_KEYS = list(STOP_BOUNDS.keys())
CHOICE_KEYS = list(CHOICE_BOUNDS.keys())


def _default_parallel_jobs() -> int:
    """Return the number of available CPU cores, minimum 1."""
    return max(1, os.cpu_count() or 1)


def get_explore_keys(model_spec: dict | None = None) -> list[str]:
    """根据 model_spec 动态生成 exploration 参数键。"""
    spec = normalize_model_spec(model_spec)
    keys = ["sigma_prior"]
    if spec["update_mode"] == "single":
        keys.extend(["sigma_min", "alpha_obs"])
    elif spec["update_mode"] == "init_sigma":
        keys.extend(["sigma_min_init", "sigma_min_explore", "alpha_obs"])
    else:
        keys.extend(
            [
                "sigma_min_init",
                "alpha_obs_init",
                "sigma_min_explore",
                "alpha_obs_explore",
            ]
        )
    keys.extend(["beta_v", "beta_u", "beta_d"])

    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        keys.append("beta_side")
    if "switch" in enabled:
        keys.append("beta_switch")
    if "class" in enabled:
        keys.extend(["beta_class1", "beta_class2", "beta_class3"])
    return keys


EXPLORE_KEYS = get_explore_keys(DEFAULT_MODEL_SPEC)
EXPLORE_BOUNDS = {key: EXPLORE_BOUNDS_BASE[key] for key in EXPLORE_KEYS}


def get_default_explore_params(model_spec: dict | None = None) -> dict[str, float]:
    """根据 model_spec 生成 exploration 默认参数。"""
    spec = normalize_model_spec(model_spec)
    params: dict[str, float] = {
        "sigma_prior": 10.0,
        "beta_v": 1,
        "beta_u": 0.5,
        "beta_d": 0.5,
    }
    if spec["update_mode"] == "single":
        params.update({"sigma_min": 0.2, "alpha_obs": 0.15})
    elif spec["update_mode"] == "init_sigma":
        params.update(
            {
                "sigma_min_init": 1.365,
                "sigma_min_explore": 1.382,
                "alpha_obs": 2,
            }
        )
    else:
        params.update(
            {
                "sigma_min_init": 0.2,
                "alpha_obs_init": 0.15,
                "sigma_min_explore": 0.2,
                "alpha_obs_explore": 0.15,
            }
        )

    enabled = set(spec["enabled_biases"])
    if "side" in enabled:
        params["beta_side"] = 0.3
    if "switch" in enabled:
        params["beta_switch"] = -0.8
    if "class" in enabled:
        params["beta_class1"] = 2.1
        params["beta_class2"] = 1.4
        params["beta_class3"] = 1
    return params


def _pack(params: dict, keys: list[str]) -> np.ndarray:
    """按给定顺序把参数 dict 打包成优化器使用的向量。"""
    return np.array([float(params[key]) for key in keys], dtype=np.float64)


def _unpack(x: np.ndarray, keys: list[str]) -> dict:
    """把优化器向量还原成文档接口使用的参数 dict。"""
    return dict(zip(keys, np.asarray(x, dtype=np.float64).tolist(), strict=True))


def _bounds_list(bounds_dict: dict, keys: list[str]) -> list[tuple[float, float]]:
    """按键顺序返回 `scipy.optimize` 所需的 bounds 列表。"""
    return [tuple(bounds_dict[key]) for key in keys]


def _jittered_start(
    x0_base: np.ndarray,
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    restart_idx: int,
) -> np.ndarray:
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
        print(
            f"[{stage_name}] restart={restart_idx + 1} "
            f"iter={state['iter_idx']} negll={loss:.6f}"
        )

    return callback


def _validate_optimizer(optimizer: str) -> str:
    optimizer_name = str(optimizer).lower()
    if optimizer_name not in OPTIMIZER_CHOICES:
        raise ValueError(
            f"optimizer must be one of {OPTIMIZER_CHOICES}, got {optimizer!r}."
        )
    return optimizer_name


def _warn_if_restarts_ignored(
    n_restarts: int,
    optimizer: str,
    stage_name: str,
) -> None:
    if optimizer != "lbfgsb" and int(n_restarts) != 1:
        print(
            f"[{stage_name}] optimizer={optimizer} ignores n_restarts={n_restarts}; "
            "using a single global run."
        )


def _run_lbfgsb(
    objective,
    x0_base: np.ndarray,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    n_restarts: int,
    stage_name: str,
    options: dict[str, float | int],
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_val = np.inf
    best_x = x0_base.copy()

    for restart_idx in range(max(1, int(n_restarts))):
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        _print_verbose(
            verbose,
            f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} "
            f"start_negll={objective(x0):.6f}",
        )
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options=options,
            callback=_make_callback(objective, stage_name, restart_idx, verbose),
        )
        _print_verbose(
            verbose,
            f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} "
            f"done_negll={float(result.fun):.6f} success={bool(result.success)}",
        )
        if result.fun < best_val:
            best_val = float(result.fun)
            best_x = np.asarray(result.x, dtype=np.float64)
            _print_verbose(
                verbose,
                f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} "
                f"new_best_negll={best_val:.6f}",
            )

    return best_x, float(best_val)


def _run_de(
    objective,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    stage_name: str,
) -> tuple[np.ndarray, float]:
    _print_verbose(verbose, f"[{stage_name}] optimizer=de start_global_search")
    result = differential_evolution(
        objective,
        bounds=bounds,
        seed=int(seed),
        polish=False,
        workers=1,
    )
    _print_verbose(
        verbose,
        f"[{stage_name}] optimizer=de done_negll={float(result.fun):.6f} "
        f"success={bool(result.success)} polish=False",
    )
    return np.asarray(result.x, dtype=np.float64), float(result.fun)


def _run_cmaes(
    objective,
    x0_base: np.ndarray,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    stage_name: str,
) -> tuple[np.ndarray, float]:
    try:
        import cma
    except ImportError as exc:
        raise ImportError(
            "optimizer='cmaes' requires the optional package 'cma'. "
            "Install it with: python -m pip install cma"
        ) from exc

    lower = np.array([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.array([bound[1] for bound in bounds], dtype=np.float64)
    x0 = np.clip(np.asarray(x0_base, dtype=np.float64), lower, upper)
    sigma0 = max(1e-6, 0.2 * float(np.mean(np.maximum(upper - lower, 1e-6))))
    options = {
        "bounds": [lower.tolist(), upper.tolist()],
        "seed": int(seed),
        "verb_log": 0,
        "verb_disp": 0,
    }

    _print_verbose(
        verbose,
        f"[{stage_name}] optimizer=cmaes start_global_search sigma0={sigma0:.6f}",
    )
    es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, options)
    while not es.stop():
        solutions = es.ask()
        values = [float(objective(np.asarray(solution, dtype=np.float64))) for solution in solutions]
        es.tell(solutions, values)
    best_x = np.asarray(es.result.xbest, dtype=np.float64)
    best_val = float(es.result.fbest)
    _print_verbose(
        verbose,
        f"[{stage_name}] optimizer=cmaes done_negll={best_val:.6f} "
        f"success={best_x.size == x0.size} polish=False",
    )
    return best_x, best_val


def _optimize_with_strategy(
    objective,
    x0_base: np.ndarray,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    optimizer: str,
    n_restarts: int,
    stage_name: str,
    lbfgsb_options: dict[str, float | int],
) -> tuple[np.ndarray, float]:
    optimizer_name = _validate_optimizer(optimizer)
    _warn_if_restarts_ignored(n_restarts, optimizer_name, stage_name)

    if optimizer_name == "lbfgsb":
        return _run_lbfgsb(
            objective,
            x0_base,
            bounds,
            seed,
            verbose,
            n_restarts,
            stage_name,
            lbfgsb_options,
        )
    if optimizer_name == "de":
        return _run_de(objective, bounds, seed, verbose, stage_name)
    if optimizer_name == "de_lbfgsb":
        de_x, de_val = _run_de(objective, bounds, seed, verbose, stage_name)
        _print_verbose(
            verbose,
            f"[{stage_name}] optimizer=de_lbfgsb start_local_polish from_negll={de_val:.6f}",
        )
        polish_result = minimize(
            objective,
            de_x,
            method="L-BFGS-B",
            bounds=bounds,
            options=lbfgsb_options,
        )
        best_x = np.asarray(polish_result.x, dtype=np.float64)
        best_val = float(polish_result.fun)
        _print_verbose(
            verbose,
            f"[{stage_name}] optimizer=de_lbfgsb done_negll={best_val:.6f} "
            f"success={bool(polish_result.success)} polish=True",
        )
        return best_x, best_val
    return _run_cmaes(objective, x0_base, bounds, seed, verbose, stage_name)


def fit_exploration(
    trials: list[dict],
    geom: dict,
    init_explore_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """使用带显式边界的优化器拟合 exploration 参数。"""
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # Early validation: global_scaling requires trials to compute scaler.
    if spec["normalization"] == "global_scaling" and not trials:
        raise ValueError(
            "normalization='global_scaling' requires at least one trial "
            "to compute the global scaler."
        )
    keys = get_explore_keys(spec)
    bounds = _bounds_list(EXPLORE_BOUNDS_BASE, keys)
    x0_base = _pack(init_explore_params, keys)
    prepared = (
        prepared_data
        if prepared_data is not None
        else prepare_exploration_data(trials, geom, model_spec=spec, param_keys=keys)
    )

    def objective(x: np.ndarray) -> float:
        return negll_exploration_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    best_x, best_val = _optimize_with_strategy(
        objective=objective,
        x0_base=x0_base,
        bounds=bounds,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name="exploration",
        lbfgsb_options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7},
    )
    best_params = {**EXPLORE_FIXED_PARAMS, **_unpack(best_x, keys)}
    return best_params, -best_val


def compute_belief_trajectories(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> tuple[list[dict], dict[str, np.ndarray] | None]:
    """在给定 exploration 参数下重放全部 trial，得到 belief 轨迹。"""
    return run_trials_forward(explore_params, trials, geom, model_spec=model_spec)


def fit_stopping(
    belief_trajs: list[dict],
    init_stop_params: dict,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """在预先计算好的 belief 轨迹上拟合 stopping 规则。"""
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()
    prepared = prepared_data if prepared_data is not None else prepare_stopping_data(belief_trajs)
    bounds = _bounds_list(STOP_BOUNDS, STOP_KEYS)
    x0_base = _pack(init_stop_params, STOP_KEYS)

    def objective(x: np.ndarray) -> float:
        return negll_stopping_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    best_x, best_val = _optimize_with_strategy(
        objective=objective,
        x0_base=x0_base,
        bounds=bounds,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name="stopping",
        lbfgsb_options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
    )
    return _unpack(best_x, STOP_KEYS), -best_val


def fit_choice(
    trials: list[dict],
    belief_trajs: list[dict],
    geom: dict,
    init_choice_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """在每个 trial 的最终 belief state 上拟合 2 个 choice 参数。"""
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()
    prepared = (
        prepared_data
        if prepared_data is not None
        else prepare_choice_data(trials, belief_trajs, geom, model_spec=spec)
    )
    bounds = _bounds_list(CHOICE_BOUNDS, CHOICE_KEYS)
    x0_base = _pack(init_choice_params, CHOICE_KEYS)

    def objective(x: np.ndarray) -> float:
        return negll_choice_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    best_x, best_val = _optimize_with_strategy(
        objective=objective,
        x0_base=x0_base,
        bounds=bounds,
        seed=seed,
        verbose=verbose,
        optimizer=optimizer,
        n_restarts=n_restarts,
        stage_name="choice",
        lbfgsb_options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
    )
    return _unpack(best_x, CHOICE_KEYS), -best_val


def fit_subject(
    trials: list[dict],
    geom: dict,
    init_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    belief_save_path: str | None = None,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> dict:
    """执行完整的三阶段 subject-level 拟合流程。"""
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()
    explore_keys = get_explore_keys(spec)
    init_explore = {key: init_params[key] for key in explore_keys}
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    explore_params, ll_explore = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=init_explore,
        model_spec=spec,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
    )
    belief_trajs, global_scaler = compute_belief_trajectories(
        explore_params,
        trials,
        geom,
        model_spec=spec,
    )
    if belief_save_path:
        save_belief_trajs(belief_trajs, belief_save_path)

    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )
    choice_params, ll_choice = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice,
        model_spec=spec,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )

    return {
        "explore": {
            "params": explore_params,
            "ll": ll_explore,
            "global_scaler": global_scaler,
        },
        "stop": {"params": stop_params, "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }


def fit_subject_from_saved(
    trials: list[dict],
    geom: dict,
    belief_load_path: str,
    init_params: dict,
    model_spec: dict | None = None,
    n_restarts: int = 10,
    verbose: bool = False,
    optimizer: str = "lbfgsb",
    backend: str = "numba",
    n_jobs: int | None = None,
    parallel_backend: str = DEFAULT_PARALLEL_BACKEND,
) -> dict:
    """从已保存的 exploration 轨迹出发，重新拟合 stopping 和 choice。"""
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()
    belief_trajs = load_belief_trajs(belief_load_path)
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
    )
    choice_params, ll_choice = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice,
        model_spec=spec,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
        parallel_backend=parallel_backend,
    )

    return {
        "stop": {"params": stop_params, "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }
