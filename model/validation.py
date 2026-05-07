# -*- coding: utf-8 -*-
# validation.py — 猴子模型仿真验证核心函数
#
# 本模块实现三类验证功能：
#   1. model_spec 笛卡尔积生成器 — 自动生成多模型规格组合
#   2. 破坏性对照参数生成器 — 三组系统打乱参数
#   3. 批量仿真与指标计算 — 多 seed 仿真 + KS/χ² 统计检验
#
# 所有函数为纯函数，无隐式状态，无副作用。

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from .constants import CHOICE_BOUNDS, EXPLORE_BOUNDS_BASE, STOP_BOUNDS
from .geometry import LEGAL_PATHS
from .simulate import simulate_batch
from .utils import normalize_model_spec


# ═══════════════════════════════════════════════════════════════════════
# 1. model_spec 笛卡尔积生成器
# ═══════════════════════════════════════════════════════════════════════

# 偏置组合的快捷名称映射（D-08）
_BIAS_COMBO_MAP: dict[str, tuple[str, ...]] = {
    "all": ("side", "switch", "class"),
    "none": (),
    "side": ("side",),
    "side_switch": ("side", "switch"),
}


def _resolve_bias_combo(bias_combo: str | tuple[str, ...]) -> tuple[str, ...]:
    """将偏置组合名称或元组解析为实际的 enabled_biases 元组。

    参数:
        bias_combo: str 或 tuple — 如 "all", "none", "side_switch" 或 ("side",)

    返回:
        tuple[str, ...] — 解析后的偏置元组
    """
    if isinstance(bias_combo, tuple):
        return bias_combo
    key = str(bias_combo).strip().lower()
    if key in _BIAS_COMBO_MAP:
        return _BIAS_COMBO_MAP[key]
    # 不在预定义映射中，尝试按逗号分隔解析
    tokens = tuple(token.strip() for token in key.split(",") if token.strip())
    return tokens


def generate_model_spec_cartesian(
    update_modes: tuple[str, ...] = ("separate",),
    normalizations: tuple[str, ...] = ("stepwise_zscore", "raw"),
    bias_combos: tuple[str | tuple[str, ...], ...] = ("all", "none"),
) -> list[dict]:
    """生成 model_spec 的笛卡尔积组合（D-05）。

    对 update_mode × normalization × bias_combo 的所有组合，
    每个都经过 normalize_model_spec() 规范化。默认生成 1×2×2=4 组合
    （可用 customize 参数扩展到 2×2×2=8 等）。

    参数:
        update_modes: tuple[str, ...] — 更新模式列表，默认 ("separate",)
        normalizations: tuple[str, ...] — 归一化模式列表，默认 ("stepwise_zscore", "raw")
        bias_combos: tuple[str | tuple, ...] — 偏置组合列表，
            可用快捷名 "all"/"none"/"side"/"side_switch" 或直接传 tuple

    返回:
        list[dict] — 规范化后的 model_spec 字典列表
    """
    specs: list[dict] = []
    for um in update_modes:
        for norm in normalizations:
            for bc in bias_combos:
                enabled_biases = _resolve_bias_combo(bc)
                raw_spec = {
                    "update_mode": str(um),
                    "normalization": str(norm),
                    "enabled_biases": enabled_biases,
                }
                specs.append(normalize_model_spec(raw_spec))
    return specs


# ═══════════════════════════════════════════════════════════════════════
# 2. 破坏性对照参数生成器
# ═══════════════════════════════════════════════════════════════════════

def generate_destructive_controls(
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    model_spec: dict | None = None,
    seed: int = 42,
) -> dict[str, tuple[dict, dict, dict]]:
    """生成三组破坏性对照参数（D-09）。

    三组对照组:
        1. sigma_min_10x: 将 explore_params 中所有含 "sigma_min" 的键值乘以 10
        2. beta_v_flip: 将 explore_params["beta_v"] 乘以 -1
        3. full_random: 在参数边界范围内用 rng.uniform 重新采样全部参数

    参数:
        explore_params: dict — 探索参数
        stop_params: dict — 停止参数
        choice_params: dict — 选择参数
        model_spec: dict | None — 模型规格（用于确定参数边界子集）
        seed: int — full_random 的随机种子（可重复性，D-10）

    返回:
        dict — 键为 "sigma_min_10x"/"beta_v_flip"/"full_random"，
               值为 (explore, stop, choice) 三元组
    """
    # ── sigma_min_10x ──
    explore_10x = dict(explore_params)
    for key in list(explore_10x.keys()):
        if "sigma_min" in key:
            explore_10x[key] = float(explore_10x[key]) * 10.0

    # ── beta_v_flip ──
    explore_flip = dict(explore_params)
    if "beta_v" in explore_flip:
        explore_flip["beta_v"] = -float(explore_flip["beta_v"])

    # ── full_random ──
    rng = np.random.default_rng(seed)
    # 从 model_spec 获取参数边界子集
    from .utils import exploration_param_keys
    spec = normalize_model_spec(model_spec)
    explore_keys = exploration_param_keys(spec)

    explore_random: dict[str, float] = {}
    for key in explore_keys:
        if key in EXPLORE_BOUNDS_BASE:
            lo, hi = EXPLORE_BOUNDS_BASE[key]
        else:
            # 参数不在边界字典中，使用原值
            explore_random[key] = float(explore_params[key])
            continue
        explore_random[key] = float(rng.uniform(lo, hi))

    stop_random: dict[str, float] = {}
    for key in STOP_BOUNDS:
        lo, hi = STOP_BOUNDS[key]
        stop_random[key] = float(rng.uniform(lo, hi))

    choice_random: dict[str, float] = {}
    for key in CHOICE_BOUNDS:
        lo, hi = CHOICE_BOUNDS[key]
        choice_random[key] = float(rng.uniform(lo, hi))

    return {
        "sigma_min_10x": (explore_10x, dict(stop_params), dict(choice_params)),
        "beta_v_flip": (explore_flip, dict(stop_params), dict(choice_params)),
        "full_random": (explore_random, stop_random, choice_random),
    }


# ═══════════════════════════════════════════════════════════════════════
# 3. 批量仿真与指标计算
# ═══════════════════════════════════════════════════════════════════════

def compute_validation_metrics(
    simulated_trials: list[dict],
    real_trials: list[dict] | None = None,
) -> dict:
    """计算仿真试次的验证指标。

    指标:
        avg_steps: float — 平均探索步数
        step_distribution: list[int] — 每个试次的步数列表
        path_distribution: dict — 路径选择频率（键为路径 tuple，值为频率）
        forced_stop_rate: float — 强制停止率 [0, 1]
        当提供 real_trials 时额外计算:
        ks_stat, ks_pvalue — 步数分布的 KS 检验
        chi2_stat, chi2_pvalue — 路径分布的 χ² 检验

    参数:
        simulated_trials: list[dict] — 仿真试次列表
        real_trials: list[dict] | None — 真实试次列表（可选，用于统计检验）

    返回:
        dict — 验证指标字典
    """
    if not simulated_trials:
        return {
            "avg_steps": 0.0,
            "step_distribution": [],
            "path_distribution": {},
            "forced_stop_rate": 0.0,
        }

    # 步数分布
    steps = [len(t["fixation_seq"]) for t in simulated_trials]
    avg_steps = float(np.mean(steps))

    # 路径分布频率
    path_counts: dict[tuple, int] = {}
    for t in simulated_trials:
        path = tuple(t["chosen_path"])
        path_counts[path] = path_counts.get(path, 0) + 1
    n_total = len(simulated_trials)
    path_distribution = {k: v / n_total for k, v in path_counts.items()}

    # 强制停止率
    forced_stops = sum(1 for t in simulated_trials if t.get("forced_stop", False))
    forced_stop_rate = float(forced_stops / n_total) if n_total > 0 else 0.0

    metrics: dict = {
        "avg_steps": avg_steps,
        "step_distribution": steps,
        "path_distribution": path_distribution,
        "forced_stop_rate": forced_stop_rate,
    }

    # 当提供真实数据时，计算统计检验
    if real_trials is not None and len(real_trials) > 0:
        real_steps = [len(rt["fixation_seq"]) for rt in real_trials if "fixation_seq" in rt]

        # KS 检验：步数分布对比
        if real_steps and steps:
            ks_stat, ks_pvalue = sp_stats.ks_2samp(steps, real_steps)
            metrics["ks_stat"] = float(ks_stat)
            metrics["ks_pvalue"] = float(ks_pvalue)

        # χ² 检验：路径分布对比
        real_path_counts: dict[tuple, int] = {}
        for rt in real_trials:
            if "chosen_path" in rt:
                path = tuple(rt["chosen_path"])
                real_path_counts[path] = real_path_counts.get(path, 0) + 1

        # 合并全路径集合
        all_paths = set(path_counts.keys()) | set(real_path_counts.keys())
        if all_paths and len(real_path_counts) > 0:
            # 构建 observed 和 expected 频率
            n_sim = len(simulated_trials)
            n_real = len(real_trials)
            observed = np.array([path_counts.get(p, 0) for p in all_paths], dtype=np.float64)
            expected_rate = np.array(
                [real_path_counts.get(p, 0) / n_real for p in all_paths], dtype=np.float64
            )
            expected = expected_rate * n_sim

            # 过滤掉 expected 为 0 的类别（χ² 检验不能有 0 期望）
            mask = expected > 0
            if mask.sum() > 1:
                chi2_stat, chi2_pvalue = sp_stats.chisquare(
                    observed[mask], f_exp=expected[mask]
                )
                metrics["chi2_stat"] = float(chi2_stat)
                metrics["chi2_pvalue"] = float(chi2_pvalue)

    return metrics


def simulate_monkey_multi_seed(
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    trials: list[dict],
    geom: dict,
    model_spec: dict,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    n_repeats: int = 500,
    max_steps: int = 20,
    normalization_stats: dict | None = None,
) -> dict[int, dict]:
    """多 seed 猴子模型仿真，计算每组 seed 的仿真结果和指标。

    对每个 seed，在所有 trial 的 node_rewards 上调用 simulate_batch 生成仿真数据，
    然后计算验证指标（avg_steps, path_frequency, forced_stop_rate）。

    参数:
        explore_params: dict — 探索参数
        stop_params: dict — 停止参数
        choice_params: dict — 选择参数
        trials: list[dict] — 真实试次列表（需含 node_rewards）
        geom: dict — 几何信息
        model_spec: dict — 模型规格
        seeds: tuple[int, ...] — 种子列表，默认 0-9
        n_repeats: int — 每个试次的重复次数，默认 500
        max_steps: int — 最大探索步数，默认 20
        normalization_stats: dict | None — global_scaling 归一化统计量

    返回:
        dict[int, dict] — 键为 seed，值为 {"simulated_trials": list, "metrics": dict}
    """
    spec = normalize_model_spec(model_spec)
    results: dict[int, dict] = {}

    for seed in seeds:
        # 对每条 trial 的 node_rewards 做批量仿真
        all_simulated: list[dict] = []
        for trial in trials:
            node_rewards = np.asarray(trial["node_rewards"], dtype=np.float64)
            batch = simulate_batch(
                explore_params=explore_params,
                stop_params=stop_params,
                choice_params=choice_params,
                node_rewards=node_rewards,
                geom=geom,
                model_spec=spec,
                n_repeats=n_repeats,
                max_steps=max_steps,
                seed=seed,
                normalization_stats=normalization_stats,
            )
            all_simulated.extend(batch)

        # 计算该 seed 的指标
        seed_metrics = compute_validation_metrics(all_simulated, real_trials=trials)

        results[seed] = {
            "simulated_trials": all_simulated,
            "metrics": seed_metrics,
        }

    return results
