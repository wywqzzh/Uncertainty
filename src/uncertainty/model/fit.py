# ===========================================================================
# fit.py — 三阶段拟合管线
# ===========================================================================
# 本模块实现了探索-停止-选择三阶段 hierarchical 拟合流程。
# 第一阶段：用 exploration 数据拟合 exploration 参数（贝叶斯更新率、软最大温度等）
# 第二阶段：给定 exploration 参数重放所有 trial 得到信念轨迹，再拟合 stopping 规则
# 第三阶段：在每个 trial 的最终信念状态上拟合 choice 参数
#
# 支持的优化器策略：
#   - lbfgsb: L-BFGS-B 局部梯度优化，配合多起点 restarts + 抖动初始化
#   - de: 差分演化全局搜索 (scipy.optimize.differential_evolution)
#   - de_lbfgsb: DE 全局搜索 + L-BFGS-B 局部精修 (polish)
#   - cmaes: CMA-ES 协方差矩阵自适应进化策略 (需要可选包 cma)
#
# 核心管线函数：
#   fit_subject(): 完整的探索→停止→选择三阶段拟合
#   fit_subject_from_saved(): 从已保存的 belief 轨迹出发仅拟合停止+选择
# ===========================================================================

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
from .utils import exploration_param_keys, normalize_model_spec

# 停止/选择参数的键列表，直接从边界字典生成，保证与 constants 中的定义同步
STOP_KEYS = list(STOP_BOUNDS.keys())
CHOICE_KEYS = list(CHOICE_BOUNDS.keys())


def _default_parallel_jobs() -> int:
    """Return the number of available CPU cores, minimum 1."""
    # 获取CPU核心数用于并行计算，至少为1
    return max(1, os.cpu_count() or 1)


# --- exploration 参数键的动态生成 ---
# exploration 参数键不是固定的，而是根据 model_spec 中的 update_mode 和 enabled_biases
# 动态决定。例如 separate 模式会比 single 模式多出 sigma_min_explore 和 alpha_obs_explore。
# 这里同时生成默认参数和边界，供后续拟合函数使用。

def get_explore_keys(model_spec: dict | None = None) -> list[str]:
    """根据 model_spec 动态生成 exploration 参数键。"""
    return exploration_param_keys(model_spec)


# 用默认 model_spec 预生成键列表和边界，保证模块级常量一致
EXPLORE_KEYS = get_explore_keys(DEFAULT_MODEL_SPEC)
EXPLORE_BOUNDS = {key: EXPLORE_BOUNDS_BASE[key] for key in EXPLORE_KEYS}


def get_default_explore_params(model_spec: dict | None = None) -> dict[str, float]:
    """根据 model_spec 生成 exploration 默认参数。"""
    spec = normalize_model_spec(model_spec)
    # 基础参数：先验标准差和三个软最大温度的初始猜测
    params: dict[str, float] = {
        "sigma_prior": float(spec["sigma_prior_value"]),
        "beta_v": 1,
        "beta_u": 0.5,
        "beta_d": 0.5,
    }
    # 根据更新模式补充不同的噪声/学习率参数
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
        # separate 模式：初始化和探索阶段各自有独立的 sigma_min 和 alpha_obs
        params.update(
            {
                "sigma_min_init": 0.2,
                "alpha_obs_init": 0.15,
                "sigma_min_explore": 0.2,
                "alpha_obs_explore": 0.15,
            }
        )

    # 根据启用的偏置项补充相应的参数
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


# ===========================================================================
# 参数打包/解包工具函数
# 优化器处理的是 numpy 向量，但上层接口使用 dict。
# _pack / _unpack 负责两者之间的转换，保证键顺序一致。
# ===========================================================================

def _pack(params: dict, keys: list[str]) -> np.ndarray:
    """按给定顺序把参数 dict 打包成优化器使用的向量。"""
    return np.array([float(params[key]) for key in keys], dtype=np.float64)


def _unpack(x: np.ndarray, keys: list[str]) -> dict:
    """把优化器向量还原成文档接口使用的参数 dict。"""
    return dict(zip(keys, np.asarray(x, dtype=np.float64).tolist(), strict=True))


def _bounds_list(bounds_dict: dict, keys: list[str]) -> list[tuple[float, float]]:
    """按键顺序返回 `scipy.optimize` 所需的 bounds 列表。"""
    return [tuple(bounds_dict[key]) for key in keys]


# ===========================================================================
# L-BFGS-B 多起点 restart 策略
# 第一次用基准初值，后续 restart 在基准初值上叠加小量高斯噪声（抖动），
# 然后 clip 到有效边界内。这增加了逃离局部极小的概率。
# ===========================================================================

def _jittered_start(
    x0_base: np.ndarray,
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    restart_idx: int,
) -> np.ndarray:
    # 第0次 restart 直接用基准初值，不抖动
    if restart_idx == 0:
        return x0_base.copy()

    # 后续 restart：在基准初值上加入边界范围 5% 尺度的高斯噪声
    lower = np.array([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.array([bound[1] for bound in bounds], dtype=np.float64)
    scale = np.maximum(upper - lower, 1e-6)
    x0 = x0_base + rng.normal(loc=0.0, scale=0.05 * scale, size=x0_base.shape[0])
    return np.clip(x0, lower, upper)


def _print_verbose(verbose: bool, message: str) -> None:
    """仅在 verbose 模式下打印日志信息。"""
    if verbose:
        print(message)


def _make_callback(objective, stage_name: str, restart_idx: int, verbose: bool):
    """创建 L-BFGS-B 迭代回调函数，用于打印每次迭代的负对数似然。

    仅在 verbose 模式下生效。用闭包维护迭代计数器 state。
    """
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
    """校验优化器名称是否在允许列表中。"""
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
    """当使用非 L-BFGS-B 优化器时，n_restarts 参数无效，给出警告。"""
    if optimizer != "lbfgsb" and int(n_restarts) != 1:
        print(
            f"[{stage_name}] optimizer={optimizer} ignores n_restarts={n_restarts}; "
            "using a single global run."
        )


# ===========================================================================
# 优化器策略实现
# 每个 _run_* 函数返回 (最优参数向量, 最终负对数似然值)
# 输入的目标函数 objective(x) 返回 float 类型的负对数似然
# ===========================================================================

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
    """L-BFGS-B 局部优化 + 多起点 restart。

    对每次 restart，在基准初值 x0_base 上叠加小量高斯抖动作为新起点，
    独立运行 L-BFGS-B。最终返回所有 restart 中的最优结果。
    采用严格的收敛容忍度 (ftol=1e-10, gtol=1e-7) 和较大的 maxiter。
    """
    # 使用 seed 创建独立的随机数生成器，保证结果可复现
    rng = np.random.default_rng(seed)
    best_val = np.inf
    best_x = x0_base.copy()

    for restart_idx in range(max(1, int(n_restarts))):
        # 生成带抖动的初始点（第0次不抖动）
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        start_val = float(objective(x0))
        if start_val < best_val:
            best_val = start_val
            best_x = np.asarray(x0, dtype=np.float64)
        _print_verbose(
            verbose,
            f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} "
            f"start_negll={start_val:.6f}",
        )
        # 调用 scipy L-BFGS-B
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
        # 保留所有 restart 中的最优值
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
    """差分演化 (Differential Evolution) 全局搜索。

    使用 scipy.optimize.differential_evolution 进行全局优化。
    polish=False 表示不做局部精修（若需精修，使用 de_lbfgsb 策略）。
    workers=1 在目标函数内部已有并行。
    """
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
    """CMA-ES 协方差矩阵自适应进化策略。

    需要安装可选包 `cma`。使用边界约束下的进化策略进行全局搜索。
    初始步长 sigma0 设为边界范围的 20%，在探索与收敛速度间取平衡。
    """
    # 惰性导入，避免对 cma 包的硬依赖
    try:
        import cma
    except ImportError as exc:
        raise ImportError(
            "optimizer='cmaes' requires the optional package 'cma'. "
            "Install it with: python -m pip install cma"
        ) from exc

    lower = np.array([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.array([bound[1] for bound in bounds], dtype=np.float64)
    # 将初值 clip 到边界内
    x0 = np.clip(np.asarray(x0_base, dtype=np.float64), lower, upper)
    # 初始步长：边界平均宽度的 20%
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
    # CMA-ES 主循环：ask → evaluate → tell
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
    """统一优化入口：根据 optimizer 名称分发到对应的优化策略。

    四种策略：
    - lbfgsb: L-BFGS-B 局部优化 + 多起点 restart
    - de: 差分演化全局搜索
    - de_lbfgsb: DE 全局搜索后接 L-BFGS-B 局部精修（两步法）
    - cmaes: CMA-ES 协方差矩阵自适应进化策略
    """
    optimizer_name = _validate_optimizer(optimizer)
    _warn_if_restarts_ignored(n_restarts, optimizer_name, stage_name)

    if optimizer_name == "lbfgsb":
        return _run_lbfgsb(
            objective, x0_base, bounds, seed, verbose,
            n_restarts, stage_name, lbfgsb_options,
        )
    if optimizer_name == "de":
        return _run_de(objective, bounds, seed, verbose, stage_name)
    if optimizer_name == "de_lbfgsb":
        # 两步法：先用 DE 做全局搜索找到盆地，再用 L-BFGS-B 做局部精修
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


# ===========================================================================
# 第一阶段：Exploration 拟合
# 目标：找到最优的贝叶斯更新参数（观测噪声、学习率等）和
#       探索策略参数（value/uncertainty/distance 的软最大温度），
#       使得模型预测的注视序列与真实注视序列的负对数似然最小。
# 只使用注视到第一次选择（choice-1）之间的数据。
# ===========================================================================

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
    """使用带显式边界的优化器拟合 exploration 参数。

    返回 (完整参数字典, 对数似然值)。
    对数似然由负对数似然取反得到（因此越大越好）。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # global_scaling 需要至少一个 trial 来计算全局 scaler，提前校验
    if spec["normalization"] == "global_scaling" and not trials:
        raise ValueError(
            "normalization='global_scaling' requires at least one trial "
            "to compute the global scaler."
        )
    keys = get_explore_keys(spec)
    bounds = _bounds_list(EXPLORE_BOUNDS_BASE, keys)
    x0_base = _pack(init_explore_params, keys)

    # 预处理数据：将 trial 原始数据转为批量计算所需格式，可复用
    prepared = (
        prepared_data
        if prepared_data is not None
        else prepare_exploration_data(trials, geom, model_spec=spec, param_keys=keys)
    )

    # 闭包目标函数：接收参数向量，返回负对数似然
    def objective(x: np.ndarray) -> float:
        return negll_exploration_batch(
            np.asarray(x, dtype=np.float64),
            prepared,
            backend=backend,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

    # 调用统一优化入口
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
    # 返回完整参数字典（包含固定参数 + 默认值 + 优化结果）
    best_params = {
        **EXPLORE_FIXED_PARAMS,
        **get_default_explore_params(spec),
        **_unpack(best_x, keys),
    }
    return best_params, -best_val


# ===========================================================================
# 第二阶段准备：计算 belief 轨迹
# 给定拟合好的 exploration 参数，重放全部 trial 的前向过程，
# 得到每个时间步的信念状态 (value mean, value variance 等)。
# ===========================================================================

def compute_belief_trajectories(
    explore_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict | None = None,
) -> tuple[list[dict], dict[str, np.ndarray] | None]:
    """在给定 exploration 参数下重放全部 trial，得到 belief 轨迹。"""
    return run_trials_forward(explore_params, trials, geom, model_spec=model_spec)


# ===========================================================================
# 第二阶段：Stopping 拟合
# 目标：在已计算好的信念轨迹上，拟合 stopping 规则的参数。
# 确定参与者何时停止探索并做出选择的条件概率。
# ===========================================================================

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
    """在预先计算好的 belief 轨迹上拟合 stopping 规则。

    返回 (参数字典, 对数似然值)。
    """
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


# ===========================================================================
# 第三阶段：Choice 拟合
# 目标：在每个 trial 的最终信念状态上，拟合选择参数。
# 确定参与者如何根据最终信念从三条路径中选择一条。
# ===========================================================================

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
    """在每个 trial 的最终 belief state 上拟合 2 个 choice 参数。

    返回 (参数字典, 对数似然值)。
    """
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


# ===========================================================================
# 完整三阶段管线
# fit_subject(): 对一个 subject 的所有 trial 执行完整的探索→停止→选择拟合
# 步骤：
#   1. 用原始注视数据拟合 exploration 参数
#   2. 用拟合好的 exploration 参数重放所有 trial，生成信念轨迹
#   3. 在信念轨迹上拟合 stopping 参数
#   4. 在最终信念状态上拟合 choice 参数
# 最终返回包含三阶段参数和对数似然的嵌套字典。
# ===========================================================================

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
    """执行完整的三阶段 subject-level 拟合流程。

    返回结构：
    {
      "explore": {"params": ..., "ll": ..., "global_scaler": ...},
      "stop":    {"params": ..., "ll": ...},
      "choice":  {"params": ..., "ll": ...},
    }
    其中 ll 为对数似然（越大越好）。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # 从完整的 init_params 中提取各阶段的初始参数
    explore_keys = get_explore_keys(spec)
    init_explore = {key: init_params[key] for key in explore_keys}
    init_stop = {key: init_params[key] for key in STOP_KEYS}
    init_choice = {key: init_params[key] for key in CHOICE_KEYS}

    # ---- 第一阶段：Exploration ----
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

    # ---- 第二阶段准备：计算信念轨迹 ----
    belief_trajs, global_scaler = compute_belief_trajectories(
        explore_params, trials, geom, model_spec=spec,
    )
    # 可选的轨迹持久化
    if belief_save_path:
        save_belief_trajs(belief_trajs, belief_save_path)

    # ---- 第二阶段：Stopping ----
    stop_params, ll_stop = fit_stopping(
        belief_trajs=belief_trajs,
        init_stop_params=init_stop,
        n_restarts=n_restarts,
        verbose=verbose,
        optimizer=optimizer,
        backend=backend,
        n_jobs=n_jobs,
    )

    # ---- 第三阶段：Choice ----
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
    """从已保存的 exploration 轨迹出发，重新拟合 stopping 和 choice。

    适用于 exploration 参数已固定、只需重新拟合后续阶段的场景。
    belief_trajs 从文件加载，不再重新运行前向计算。
    返回结构不含 "explore" 键。
    """
    spec = normalize_model_spec(model_spec)
    if n_jobs is None:
        n_jobs = _default_parallel_jobs()

    # 从文件中加载预先计算好的信念轨迹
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
