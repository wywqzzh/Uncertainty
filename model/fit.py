from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .batch import (
    EXPLORE_FIXED_PARAMS,
    negll_choice_batch,
    negll_exploration_batch,
    negll_stopping_batch,
    prepare_choice_data,
    prepare_exploration_data,
    prepare_stopping_data,
)
from .forward import load_belief_trajs, run_trial_forward, save_belief_trajs

EXPLORE_BOUNDS = {
    "sigma_prior": (0.2, 60.0),
    "sigma_min_init": (0.005, 2.0),
    "alpha_obs_init": (0.005, 2.0),
    "sigma_min_explore": (0.005, 2.0),
    "alpha_obs_explore": (0.00001, 10),
    "beta_v": (0.0, 20.0),
    "beta_u": (-100.0, 100.0),
    "beta_d": (0.0, 3.0),
    "beta_side": (-3.0, 3.0),
    "beta_switch": (-3.0, 3.0),
    "beta_class1": (-6.0, 6.0),
    "beta_class2": (-6.0, 6.0),
    "beta_class3": (-6.0, 6.0),
}

STOP_BOUNDS = {
    "theta_stop": (-8.0, 15.0),
    "beta_s": (0.01, 30.0),
}

CHOICE_BOUNDS = {
    "beta_choice_v": (0.0, 20.0),
    "beta_choice_u": (-100.0, 100.0),
}

EXPLORE_KEYS = list(EXPLORE_BOUNDS.keys())
STOP_KEYS = list(STOP_BOUNDS.keys())
CHOICE_KEYS = list(CHOICE_BOUNDS.keys())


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
    """为当前重启生成一个落在硬边界内的初始点。

    - restart 0 直接使用用户提供的初值；
    - 后续 restart 在每个参数允许范围的 5% 尺度上加入高斯扰动。
    """
    if restart_idx == 0:
        return x0_base.copy()

    lower = np.array([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.array([bound[1] for bound in bounds], dtype=np.float64)
    scale = np.maximum(upper - lower, 1e-6)
    x0 = x0_base + rng.normal(loc=0.0, scale=0.05 * scale, size=x0_base.shape[0])
    return np.clip(x0, lower, upper)


def _print_verbose(verbose: bool, message: str) -> None:
    """在 verbose=True 时输出优化过程信息。"""
    if verbose:
        print(message)


def _make_callback(
    objective,
    stage_name: str,
    restart_idx: int,
    verbose: bool,
):
    """构造带 loss 打印的 scipy.optimize callback。"""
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


def fit_exploration(
    trials: list[dict],
    geom: dict,
    init_explore_params: dict,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    backend: str = "numba",
    n_jobs: int = 1,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """使用带显式边界的 L-BFGS-B 拟合 12 个 exploration 参数。

    这一阶段按文档要求与 stopping/choice 解耦。
    优化目标是 teacher forcing 下真实 fixation 序列的条件负对数似然总和。
    """
    rng = np.random.default_rng(seed)
    bounds = _bounds_list(EXPLORE_BOUNDS, EXPLORE_KEYS)
    x0_base = _pack(init_explore_params, EXPLORE_KEYS)
    prepared = prepared_data if prepared_data is not None else prepare_exploration_data(trials, geom)
    best_val = np.inf
    best_x = x0_base.copy()

    def objective(x: np.ndarray) -> float:
        return negll_exploration_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
        )

    for restart_idx in range(max(1, int(n_restarts))):
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        _print_verbose(
            verbose,
            f"[exploration] restart={restart_idx + 1} start_negll={objective(x0):.6f}",
        )
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7},
            callback=_make_callback(objective, "exploration", restart_idx, verbose),
        )
        _print_verbose(
            verbose,
            f"[exploration] restart={restart_idx + 1} "
            f"done_negll={float(result.fun):.6f} success={bool(result.success)}",
        )
        if result.fun < best_val:
            best_val = float(result.fun)
            best_x = np.asarray(result.x, dtype=np.float64)
            _print_verbose(
                verbose,
                f"[exploration] restart={restart_idx + 1} new_best_negll={best_val:.6f}",
            )

    best_params = {**EXPLORE_FIXED_PARAMS, **_unpack(best_x, EXPLORE_KEYS)}
    return best_params, -best_val


def compute_belief_trajectories(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
) -> list[dict]:
    """在给定 exploration 参数下重放全部 trial，得到 belief 轨迹。

    这些轨迹是后续 stopping 和 choice 阶段的唯一输入来源，这与分阶段拟合设计一致。
    """
    return [
        run_trial_forward(
            explore_params=explore_params,
            node_rewards=trial["node_rewards"],
            fixation_seq=trial["fixation_seq"],
            geom=geom,
        )
        for trial in trials
    ]


def fit_stopping(
    belief_trajs: list[dict],
    init_stop_params: dict,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    backend: str = "numba",
    n_jobs: int = 1,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """在预先计算好的 belief 轨迹上拟合 stopping 规则。

    按设计文档，这一阶段不会重新生成 belief，而是直接消费 exploration 输出推导出的
    D_t 序列。
    """
    prepared = prepared_data if prepared_data is not None else prepare_stopping_data(belief_trajs)
    rng = np.random.default_rng(seed)
    bounds = _bounds_list(STOP_BOUNDS, STOP_KEYS)
    x0_base = _pack(init_stop_params, STOP_KEYS)
    best_val = np.inf
    best_x = x0_base.copy()

    def objective(x: np.ndarray) -> float:
        return negll_stopping_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
        )

    for restart_idx in range(max(1, int(n_restarts))):
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        _print_verbose(
            verbose,
            f"[stopping] restart={restart_idx + 1} start_negll={objective(x0):.6f}",
        )
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
            callback=_make_callback(objective, "stopping", restart_idx, verbose),
        )
        _print_verbose(
            verbose,
            f"[stopping] restart={restart_idx + 1} "
            f"done_negll={float(result.fun):.6f} success={bool(result.success)}",
        )
        if result.fun < best_val:
            best_val = float(result.fun)
            best_x = np.asarray(result.x, dtype=np.float64)
            _print_verbose(
                verbose,
                f"[stopping] restart={restart_idx + 1} new_best_negll={best_val:.6f}",
            )

    return _unpack(best_x, STOP_KEYS), -best_val


def fit_choice(
    trials: list[dict],
    belief_trajs: list[dict],
    geom: dict,
    init_choice_params: dict,
    n_restarts: int = 10,
    seed: int = 0,
    verbose: bool = False,
    backend: str = "numba",
    n_jobs: int = 1,
    prepared_data: dict | None = None,
) -> tuple[dict, float]:
    """在每个 trial 的最终 belief state 上拟合 2 个 choice 参数。"""
    prepared = prepared_data if prepared_data is not None else prepare_choice_data(trials, belief_trajs, geom)
    rng = np.random.default_rng(seed)
    bounds = _bounds_list(CHOICE_BOUNDS, CHOICE_KEYS)
    x0_base = _pack(init_choice_params, CHOICE_KEYS)
    best_val = np.inf
    best_x = x0_base.copy()

    def objective(x: np.ndarray) -> float:
        return negll_choice_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
        )

    for restart_idx in range(max(1, int(n_restarts))):
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        _print_verbose(
            verbose,
            f"[choice] restart={restart_idx + 1} start_negll={objective(x0):.6f}",
        )
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7},
            callback=_make_callback(objective, "choice", restart_idx, verbose),
        )
        _print_verbose(
            verbose,
            f"[choice] restart={restart_idx + 1} "
            f"done_negll={float(result.fun):.6f} success={bool(result.success)}",
        )
        if result.fun < best_val:
            best_val = float(result.fun)
            best_x = np.asarray(result.x, dtype=np.float64)
            _print_verbose(
                verbose,
                f"[choice] restart={restart_idx + 1} new_best_negll={best_val:.6f}",
            )

    return _unpack(best_x, CHOICE_KEYS), -best_val


def fit_subject(
    trials: list[dict],
    geom: dict,
    init_params: dict,
    n_restarts: int = 10,
    belief_save_path: str | None = None,
    verbose: bool = False,
    backend: str = "numba",
    n_jobs: int = 1,
) -> dict:
    """执行完整的三阶段 subject-level 拟合流程。

    阶段顺序由模型规范固定为：
    1. 拟合 exploration
    2. 计算并可选保存 belief trajectories
    3. 在这些轨迹上拟合 stopping
    4. 在最终 belief state 上拟合 choice
    """
    init_explore = {key: init_params[key] for key in EXPLORE_KEYS}
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    explore_params, ll_explore = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=init_explore,
        n_restarts=n_restarts,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )
    belief_trajs = compute_belief_trajectories(explore_params, trials, geom)
    if belief_save_path:
        save_belief_trajs(belief_trajs, belief_save_path)

    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )
    choice_params, ll_choice = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice,
        n_restarts=n_restarts,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )

    return {
        "explore": {"params": explore_params, "ll": ll_explore},
        "stop": {"params": stop_params, "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }


def fit_subject_from_saved(
    trials: list[dict],
    geom: dict,
    belief_load_path: str,
    init_params: dict,
    n_restarts: int = 10,
    verbose: bool = False,
    backend: str = "numba",
    n_jobs: int = 1,
) -> dict:
    """从已保存的 exploration 轨迹出发，重新拟合 stopping 和 choice。"""
    belief_trajs = load_belief_trajs(belief_load_path)
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )
    choice_params, ll_choice = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice,
        n_restarts=n_restarts,
        verbose=verbose,
        backend=backend,
        n_jobs=n_jobs,
    )

    return {
        "stop": {"params": stop_params, "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }
