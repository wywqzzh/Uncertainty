# -*- coding: utf-8 -*-
"""Shared optimizer dispatch used by model-fitting code."""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution, minimize

DEFAULT_PARALLEL_BACKEND = "loky"
OPTIMIZER_CHOICES = (
    "lbfgsb",
    "de",
    "de_lbfgsb",
    "profile_de_lbfgsb",
    "cmaes",
)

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
    """当使用非 L-BFGS-B 优化器时，说明局部 restart 参数不生效。"""
    if optimizer != "lbfgsb" and int(n_restarts) != 1:
        print(
            f"[{stage_name}] optimizer={optimizer} ignores local n_restarts={n_restarts}; "
            "use n_global_restarts for independent global runs."
        )


def _is_valid_candidate(
    x: np.ndarray,
    value: float,
    expected_shape: tuple[int, ...],
    bounds: list[tuple[float, float]],
    success: bool,
) -> bool:
    """Return whether an optimizer candidate is safe to compare and return."""
    candidate = np.asarray(x, dtype=np.float64)
    if not success or candidate.shape != expected_shape:
        return False
    if not np.isfinite(value) or not np.all(np.isfinite(candidate)):
        return False
    if len(bounds) != candidate.size:
        return False
    lower = np.asarray([bound[0] for bound in bounds], dtype=np.float64)
    upper = np.asarray([bound[1] for bound in bounds], dtype=np.float64)
    return bool(np.all(candidate >= lower) and np.all(candidate <= upper))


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
    best_x: np.ndarray | None = None

    for restart_idx in range(max(1, int(n_restarts))):
        # 生成带抖动的初始点（第0次不抖动）
        x0 = _jittered_start(x0_base, bounds, rng, restart_idx)
        start_val = float(objective(x0))
        if _is_valid_candidate(x0, start_val, x0_base.shape, bounds, success=True) and start_val < best_val:
            best_val = start_val
            best_x = np.asarray(x0, dtype=np.float64).copy()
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
        result_x = np.asarray(result.x, dtype=np.float64)
        reported_val = float(result.fun)
        result_valid = _is_valid_candidate(
            result_x,
            reported_val,
            x0_base.shape,
            bounds,
            success=bool(result.success),
        )
        checked_val = float(objective(result_x)) if result_valid else np.inf
        result_valid = result_valid and np.isfinite(checked_val)
        # 只在优化成功且候选参数完整、有限、边界合法时参与最优比较。
        # 使用重新计算的目标值，避免错误的 result.fun 覆盖可靠候选。
        if result_valid and checked_val < best_val:
            best_val = checked_val
            best_x = result_x.copy()
            _print_verbose(
                verbose,
                f"[{stage_name}] optimizer=lbfgsb restart={restart_idx + 1} "
                f"new_best_negll={best_val:.6f}",
            )

    if best_x is None or not np.isfinite(best_val):
        raise RuntimeError(
            f"[{stage_name}] L-BFGS-B produced no valid starting point or successful result."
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


def _run_de_lbfgsb_once(
    objective,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    stage_name: str,
    lbfgsb_options: dict[str, float | int],
) -> tuple[np.ndarray, float, str]:
    """Run one DE search followed by an optional improving L-BFGS-B polish."""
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
    polish_x = np.asarray(polish_result.x, dtype=np.float64)
    polish_val = float(polish_result.fun)
    polish_valid = (
        bool(polish_result.success)
        and polish_x.shape == de_x.shape
        and np.all(np.isfinite(polish_x))
        and np.isfinite(polish_val)
    )
    use_polish = polish_valid and polish_val < de_val
    if use_polish:
        best_x = polish_x
        best_val = polish_val
        selected = "polish"
    else:
        best_x = de_x
        best_val = de_val
        selected = "de"
    _print_verbose(
        verbose,
        f"[{stage_name}] optimizer=de_lbfgsb de_negll={de_val:.6f} "
        f"polish_negll={polish_val:.6f} "
        f"polish_success={bool(polish_result.success)} "
        f"selected={selected} done_negll={best_val:.6f}",
    )
    return best_x, float(best_val), selected


def _run_global_candidate(
    objective,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    optimizer: str,
    stage_name: str,
    lbfgsb_options: dict[str, float | int],
) -> tuple[np.ndarray, float, str]:
    """Run one independent candidate for a stochastic global optimizer."""
    if optimizer == "de":
        best_x, best_val = _run_de(objective, bounds, seed, verbose, stage_name)
        return best_x, best_val, "de"
    if optimizer == "de_lbfgsb":
        return _run_de_lbfgsb_once(
            objective,
            bounds,
            seed,
            verbose,
            stage_name,
            lbfgsb_options,
        )
    raise ValueError(f"Global restart is not supported for optimizer={optimizer!r}.")


def _run_global_restarts(
    objective,
    bounds: list[tuple[float, float]],
    seed: int,
    verbose: bool,
    optimizer: str,
    stage_name: str,
    lbfgsb_options: dict[str, float | int],
    n_global_restarts: int,
    global_restart_workers: int,
) -> tuple[np.ndarray, float, list[dict[str, object]]]:
    """Run independent global searches and return the best valid candidate."""
    restart_count = int(n_global_restarts)
    worker_count = int(global_restart_workers)
    if restart_count < 1:
        raise ValueError(f"n_global_restarts must be >= 1, got {n_global_restarts}.")
    if worker_count < 1:
        raise ValueError(f"global_restart_workers must be >= 1, got {global_restart_workers}.")

    seeds = [int(seed) + restart_idx for restart_idx in range(restart_count)]
    workers = min(worker_count, restart_count)
    if workers == 1:
        candidates = [
            _run_global_candidate(
                objective,
                bounds,
                restart_seed,
                verbose,
                optimizer,
                stage_name,
                lbfgsb_options,
            )
            for restart_seed in seeds
        ]
    else:
        candidates = Parallel(n_jobs=workers, backend=DEFAULT_PARALLEL_BACKEND)(
            delayed(_run_global_candidate)(
                objective,
                bounds,
                restart_seed,
                verbose,
                optimizer,
                stage_name,
                lbfgsb_options,
            )
            for restart_seed in seeds
        )

    records: list[dict[str, object]] = []
    best_index: int | None = None
    best_val = np.inf
    best_x: np.ndarray | None = None
    expected_shape = (len(bounds),)
    for restart_idx, (restart_seed, candidate) in enumerate(zip(seeds, candidates, strict=True)):
        candidate_x, candidate_val, selected = candidate
        valid = _is_valid_candidate(
            candidate_x,
            float(candidate_val),
            expected_shape,
            bounds,
            success=True,
        )
        records.append(
            {
                "restart": restart_idx + 1,
                "seed": restart_seed,
                "negll": float(candidate_val),
                "x": np.asarray(candidate_x, dtype=np.float64).tolist(),
                "selected_local": selected,
                "valid": bool(valid),
                "selected": False,
            }
        )
        if valid and float(candidate_val) < best_val:
            best_index = restart_idx
            best_val = float(candidate_val)
            best_x = np.asarray(candidate_x, dtype=np.float64).copy()

    if best_index is None or best_x is None or not np.isfinite(best_val):
        raise RuntimeError(f"[{stage_name}] all global optimizer restarts were invalid.")
    records[best_index]["selected"] = True
    _print_verbose(
        verbose,
        f"[{stage_name}] optimizer={optimizer} global_restarts={restart_count} "
        f"selected_seed={records[best_index]['seed']} done_negll={best_val:.6f}",
    )
    return best_x, best_val, records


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
    n_global_restarts: int = 1,
    global_restart_workers: int = 1,
    diagnostics_out: list[dict[str, object]] | None = None,
) -> tuple[np.ndarray, float]:
    """统一优化入口：根据 optimizer 名称分发到对应的优化策略。

    四种策略：
    - lbfgsb: L-BFGS-B 局部优化 + 多起点 restart
    - de: 差分演化全局搜索
    - de_lbfgsb: DE 全局搜索后接 L-BFGS-B 局部精修（两步法）
    - cmaes: CMA-ES 协方差矩阵自适应进化策略
    """
    optimizer_name = _validate_optimizer(optimizer)
    if optimizer_name == "profile_de_lbfgsb":
        raise ValueError(
            "profile_de_lbfgsb is specialized for descriptive exploration fitting."
        )
    _warn_if_restarts_ignored(n_restarts, optimizer_name, stage_name)

    if optimizer_name == "lbfgsb":
        return _run_lbfgsb(
            objective, x0_base, bounds, seed, verbose,
            n_restarts, stage_name, lbfgsb_options,
        )
    if optimizer_name in {"de", "de_lbfgsb"}:
        best_x, best_val, records = _run_global_restarts(
            objective=objective,
            bounds=bounds,
            seed=seed,
            verbose=verbose,
            optimizer=optimizer_name,
            stage_name=stage_name,
            lbfgsb_options=lbfgsb_options,
            n_global_restarts=n_global_restarts,
            global_restart_workers=global_restart_workers,
        )
        if diagnostics_out is not None:
            diagnostics_out.extend(records)
        return best_x, best_val
    return _run_cmaes(objective, x0_base, bounds, seed, verbose, stage_name)


__all__ = [
    "DEFAULT_PARALLEL_BACKEND",
    "OPTIMIZER_CHOICES",
    "_optimize_with_strategy",
]
