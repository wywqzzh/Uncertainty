# -*- coding: utf-8 -*-
# distribution.py — 行为分布统计检验与效果量核心函数
#
# 本模块实现三类行为分布对比（DIST-01/02/03）的核心统计函数：
#   1. 探索长度分布对比 — KS 检验 + Wasserstein 距离 + Cohen's d + ECDF
#   2. 注视概率分布对比 — χ² 检验 + Cramér's V + 14 节点频率热图
#   3. 路径选择分布对比 — χ² 检验 + Cramér's V + 8 路径频率
#   4. BH-FDR 多重检验校正
#   5. 多 seed 稳健性汇总
#
# 所有函数为纯函数，无隐式状态，无副作用。

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from .constants import NODE_COUNT, PATH_COUNT
from .geometry import LEGAL_PATHS


# ═══════════════════════════════════════════════════════════════════════
# 1. 探索长度分布对比（DIST-01）
# ═══════════════════════════════════════════════════════════════════════

def compare_exploration_length(
    sim_steps: list[int] | np.ndarray,
    data_steps: list[int] | np.ndarray,
) -> dict:
    """对比仿真与真实数据的探索步数分布（DIST-01）。

    计算:
        1. KS 检验 (scipy.stats.ks_2samp) → ks_stat, ks_pvalue（D-08）
        2. Wasserstein 距离 (scipy.stats.wasserstein_distance)（D-08）
        3. Cohen's d = (mean_sim - mean_data) / pooled_std（D-05）
           pooled_std = sqrt(((n1-1)*s1² + (n2-1)*s2²) / (n1+n2-2))
        4. ECDF 数据: 两样本在共享 x_grid 上的经验累积分布函数

    参数:
        sim_steps: list[int] | ndarray — 仿真试次的探索步数列表
        data_steps: list[int] | ndarray — 真实数据的探索步数列表

    返回:
        dict 包含:
            ks_stat: float — KS 统计量
            ks_pvalue: float — KS p 值
            wasserstein: float — Wasserstein 距离
            cohens_d: float — Cohen's d 效果量
            ecdf_x: ndarray — 共享 x 网格
            sim_ecdf: ndarray — 仿真 ECDF 在 x 上的值
            data_ecdf: ndarray — 真实数据 ECDF 在 x 上的值
    """
    # 边界处理: 空或单元素输入
    sim = np.asarray(sim_steps, dtype=np.float64).ravel()
    data = np.asarray(data_steps, dtype=np.float64).ravel()

    if sim.size == 0 or data.size == 0:
        return {
            "ks_stat": 0.0,
            "ks_pvalue": 1.0,
            "wasserstein": 0.0,
            "cohens_d": 0.0,
            "ecdf_x": np.array([], dtype=np.float64),
            "sim_ecdf": np.array([], dtype=np.float64),
            "data_ecdf": np.array([], dtype=np.float64),
        }

    # KS 检验
    ks_result = sp_stats.ks_2samp(sim, data)
    ks_stat = float(ks_result.statistic)
    ks_pvalue = float(ks_result.pvalue)

    # Wasserstein 距离
    wasserstein = float(sp_stats.wasserstein_distance(sim, data))

    # Cohen's d = (mean1 - mean2) / pooled_std
    n1, n2 = len(sim), len(data)
    mean1, mean2 = float(np.mean(sim)), float(np.mean(data))
    var1, var2 = float(np.var(sim, ddof=1)), float(np.var(data, ddof=1))
    # pooled_std: 单元素时 var(ddof=1) 返回 NaN，需做保护
    if n1 + n2 - 2 > 0:
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
        pooled_std = float(np.sqrt(max(pooled_var, 0.0)))
    else:
        pooled_std = 0.0
    cohens_d = (mean1 - mean2) / pooled_std if pooled_std > 0.0 else 0.0

    # ECDF 数据：在两样本的并集唯一值上计算
    x_grid = np.sort(np.unique(np.concatenate([sim, data])))
    sim_ecdf = _ecdf_at_grid(sim, x_grid)
    data_ecdf = _ecdf_at_grid(data, x_grid)

    return {
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pvalue,
        "wasserstein": wasserstein,
        "cohens_d": cohens_d,
        "ecdf_x": x_grid,
        "sim_ecdf": sim_ecdf,
        "data_ecdf": data_ecdf,
    }


def _ecdf_at_grid(sample: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    """计算样本在 x_grid 上的经验累积分布函数值。

    参数:
        sample: ndarray — 数据样本
        x_grid: ndarray — 评估 ECDF 的网格点（已排序）

    返回:
        ndarray — ECDF 值，与 x_grid 等长
    """
    n = len(sample)
    if n == 0:
        return np.zeros_like(x_grid)
    # 利用 np.searchsorted 计算 <= x 的样本比例
    sorted_sample = np.sort(sample)
    # side='right': 对于 x，找第一个 > x 的位置，即 <= x 的个数
    counts = np.searchsorted(sorted_sample, x_grid, side="right")
    return counts.astype(np.float64) / n


# ═══════════════════════════════════════════════════════════════════════
# 2. 注视概率分布对比（DIST-02）
# ═══════════════════════════════════════════════════════════════════════

def compare_fixation_probability(
    sim_trials: list[dict],
    data_trials: list[dict],
    max_steps: int = 20,
) -> dict:
    """对比仿真与真实数据的注视概率分布（DIST-02）。

    计算:
        1. 14×max_steps 注视频率矩阵（每步每节点的注视比例）
        2. χ² 检验（2×(14×max_steps) 列联表，过滤零列）（D-09）
        3. Cramér's V 效果量（D-06）

    参数:
        sim_trials: list[dict] — 仿真试次列表，每个含 fixation_seq (1-based 节点 1-14)
        data_trials: list[dict] — 真实试次列表，每个含 fixation_seq
        max_steps: int — 截断步数上限，默认 20

    返回:
        dict 包含:
            chi2_stat: float — χ² 统计量
            chi2_pvalue: float — χ² p 值
            cramers_v: float — Cramér's V 效果量
            sim_freq_matrix: ndarray(14, max_steps) — 仿真注视频率矩阵
            data_freq_matrix: ndarray(14, max_steps) — 真实数据注视频率矩阵
    """
    # 边界处理: 空输入
    if not sim_trials or not data_trials:
        zero_matrix = np.zeros((NODE_COUNT, max_steps), dtype=np.float64)
        return {
            "chi2_stat": 0.0,
            "chi2_pvalue": 1.0,
            "cramers_v": 0.0,
            "sim_freq_matrix": zero_matrix.copy(),
            "data_freq_matrix": zero_matrix.copy(),
        }

    # 构建频率矩阵
    sim_freq = _build_fixation_freq_matrix(sim_trials, max_steps)
    data_freq = _build_fixation_freq_matrix(data_trials, max_steps)

    # χ² 检验: 构建 2×K 列联表（K = 14 * max_steps）
    # 将频率矩阵转为计数矩阵
    n_sim = len(sim_trials)
    n_data = len(data_trials)
    sim_counts = sim_freq.ravel() * n_sim   # (14*max_steps,)
    data_counts = data_freq.ravel() * n_data

    # 过滤掉两行合计为 0 的列（D-09）
    mask = (sim_counts + data_counts) > 0
    if mask.sum() < 2:
        # 有效列不足，无法做 χ² 检验
        return {
            "chi2_stat": 0.0,
            "chi2_pvalue": 1.0,
            "cramers_v": 0.0,
            "sim_freq_matrix": sim_freq,
            "data_freq_matrix": data_freq,
        }

    contingency = np.vstack([
        sim_counts[mask],
        data_counts[mask],
    ])
    chi2_result = sp_stats.chi2_contingency(contingency, correction=False)
    chi2_stat = float(chi2_result[0])
    chi2_pvalue = float(chi2_result[1])

    # Cramér's V = sqrt(χ² / (n * min(r-1, c-1)))（D-06）
    n_total = n_sim + n_data
    r = 2  # sim vs data
    c = int(mask.sum())  # 有效列数
    min_dim = min(r - 1, c - 1)
    if min_dim > 0 and n_total > 0:
        cramers_v = float(np.sqrt(chi2_stat / (n_total * min_dim)))
    else:
        cramers_v = 0.0
    # Cramér's V 理论上 ∈ [0, 1]，但数值误差可能导致略超 1
    cramers_v = min(cramers_v, 1.0)

    return {
        "chi2_stat": chi2_stat,
        "chi2_pvalue": chi2_pvalue,
        "cramers_v": cramers_v,
        "sim_freq_matrix": sim_freq,
        "data_freq_matrix": data_freq,
    }


def _build_fixation_freq_matrix(
    trials: list[dict],
    max_steps: int,
) -> np.ndarray:
    """构建 14×max_steps 注视频率矩阵。

    每列（步数 t）表示在第 t 步各节点被注视的试次比例。
    短于 max_steps 的试次仅贡献到其 len(fixation_seq) 步。

    参数:
        trials: list[dict] — 试次列表，每个含 fixation_seq (1-based)
        max_steps: int — 截断步数上限

    返回:
        ndarray(14, max_steps) float64 — 频率矩阵
    """
    n_trials = len(trials)
    if n_trials == 0:
        return np.zeros((NODE_COUNT, max_steps), dtype=np.float64)

    # 计数矩阵：count_matrix[node_index, step] = 在该步注视该节点的试次数
    count_matrix = np.zeros((NODE_COUNT, max_steps), dtype=np.float64)
    # 每步的有效试次数（步骤超出 fixation_seq 长度时不计入）
    valid_per_step = np.zeros(max_steps, dtype=np.float64)

    for trial in trials:
        fix_seq = trial.get("fixation_seq", [])
        # fixation_seq 为 1-based 节点列表
        for t in range(min(len(fix_seq), max_steps)):
            node_1based = fix_seq[t]
            # 1-based 节点 (1-14) 映射到矩阵行索引 (0-13)
            node_idx = node_1based - 1
            if 0 <= node_idx < NODE_COUNT:
                count_matrix[node_idx, t] += 1.0
            valid_per_step[t] += 1.0

    # 转频率: 每列除以该步的有效试次数
    freq_matrix = np.zeros((NODE_COUNT, max_steps), dtype=np.float64)
    for t in range(max_steps):
        if valid_per_step[t] > 0:
            freq_matrix[:, t] = count_matrix[:, t] / valid_per_step[t]

    return freq_matrix


# ═══════════════════════════════════════════════════════════════════════
# 3. 路径选择分布对比（DIST-03）
# ═══════════════════════════════════════════════════════════════════════

def compare_path_choice(
    sim_trials: list[dict],
    data_trials: list[dict],
) -> dict:
    """对比仿真与真实数据的路径选择分布（DIST-03）。

    计算:
        1. 8 条 LEGAL_PATHS 的路径频率
        2. χ² 检验（2×8 列联表，不使用 Yates 校正）（D-10）
        3. Cramér's V 效果量（D-06）

    参数:
        sim_trials: list[dict] — 仿真试次列表，每个含 chosen_path (1-based tuple)
        data_trials: list[dict] — 真实试次列表，每个含 chosen_path

    返回:
        dict 包含:
            chi2_stat: float — χ² 统计量
            chi2_pvalue: float — χ² p 值
            cramers_v: float — Cramér's V 效果量
            sim_path_freq: dict[tuple, float] — 仿真路径频率
            data_path_freq: dict[tuple, float] — 真实数据路径频率
    """
    # 边界处理
    zero_freq = {path: 0.0 for path in LEGAL_PATHS}
    if not sim_trials or not data_trials:
        return {
            "chi2_stat": 0.0,
            "chi2_pvalue": 1.0,
            "cramers_v": 0.0,
            "sim_path_freq": dict(zero_freq),
            "data_path_freq": dict(zero_freq),
        }

    # 统计路径频率
    sim_path_freq = _compute_path_frequencies(sim_trials)
    data_path_freq = _compute_path_frequencies(data_trials)

    # 构建 2×8 列联表
    # 按固定 LEGAL_PATHS 顺序排列
    sim_counts = np.array(
        [sim_path_freq.get(path, 0.0) * len(sim_trials) for path in LEGAL_PATHS],
        dtype=np.float64,
    )
    data_counts = np.array(
        [data_path_freq.get(path, 0.0) * len(data_trials) for path in LEGAL_PATHS],
        dtype=np.float64,
    )

    # 过滤掉两行都为 0 的列（D-10）
    mask = (sim_counts + data_counts) > 0
    if mask.sum() < 2:
        return {
            "chi2_stat": 0.0,
            "chi2_pvalue": 1.0,
            "cramers_v": 0.0,
            "sim_path_freq": sim_path_freq,
            "data_path_freq": data_path_freq,
        }

    contingency = np.vstack([
        sim_counts[mask],
        data_counts[mask],
    ])
    chi2_result = sp_stats.chi2_contingency(contingency, correction=False)
    chi2_stat = float(chi2_result[0])
    chi2_pvalue = float(chi2_result[1])

    # Cramér's V（D-06）
    n_total = len(sim_trials) + len(data_trials)
    r = 2
    c = int(mask.sum())
    min_dim = min(r - 1, c - 1)
    if min_dim > 0 and n_total > 0:
        cramers_v = float(np.sqrt(chi2_stat / (n_total * min_dim)))
    else:
        cramers_v = 0.0
    cramers_v = min(cramers_v, 1.0)

    return {
        "chi2_stat": chi2_stat,
        "chi2_pvalue": chi2_pvalue,
        "cramers_v": cramers_v,
        "sim_path_freq": sim_path_freq,
        "data_path_freq": data_path_freq,
    }


def _compute_path_frequencies(trials: list[dict]) -> dict[tuple, float]:
    """计算试次列表中 8 条 LEGAL_PATHS 的路径频率。

    参数:
        trials: list[dict] — 试次列表，每个含 chosen_path

    返回:
        dict[tuple, float] — 键为 LEGAL_PATHS 路径，值为频率 ∈ [0, 1]
    """
    n = len(trials)
    if n == 0:
        return {path: 0.0 for path in LEGAL_PATHS}

    counts: dict[tuple, int] = {path: 0 for path in LEGAL_PATHS}
    for trial in trials:
        chosen = tuple(trial.get("chosen_path", ()))
        if chosen in counts:
            counts[chosen] += 1
        else:
            # chosen_path 不在 LEGAL_PATHS 中（不应发生，但做保护）
            pass

    return {path: counts[path] / n for path in LEGAL_PATHS}


# ═══════════════════════════════════════════════════════════════════════
# 4. BH-FDR 多重检验校正（D-07）
# ═══════════════════════════════════════════════════════════════════════

def bh_fdr_correct(
    pvalues: list[float] | np.ndarray,
) -> dict:
    """BH-FDR（Benjamini-Hochberg）多重检验校正（D-07）。

    BH-FDR 算法:
        1. 将 p 值按升序排序，记录原始索引
        2. 对排序后的第 i 个 p 值 (i 从 1 开始)，校正值: p_adj = p_i × m / i
        3. 从最大 rank 开始向前取 min，确保 step-down 单调性
        4. 映射回原始顺序

    参数:
        pvalues: list[float] | ndarray — 原始 p 值列表

    返回:
        dict 包含:
            corrected_pvalues: ndarray — BH-FDR 校正后 p 值（原始顺序）
            rejected: ndarray(bool) — 校正后 p < 0.05 的拒绝标记
    """
    pv = np.asarray(pvalues, dtype=np.float64).ravel()
    m = len(pv)

    if m == 0:
        return {
            "corrected_pvalues": np.array([], dtype=np.float64),
            "rejected": np.array([], dtype=bool),
        }

    # 记录原始索引
    original_indices = np.argsort(pv)
    sorted_pvalues = pv[original_indices]

    # 步骤 2: 计算校正值 p_adj[i] = p_i * m / rank_i
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adjusted = sorted_pvalues * m / ranks

    # 步骤 3: 从最大 rank 开始向前取 min（step-down 单调性）
    # 从后往前: adjusted[i] = min(adjusted[i], adjusted[i+1], ..., adjusted[m-1])
    for i in range(m - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])

    # 上限裁剪到 1.0（p 值不能超过 1）
    adjusted = np.minimum(adjusted, 1.0)

    # 步骤 4: 映射回原始顺序
    corrected = np.empty(m, dtype=np.float64)
    corrected[original_indices] = adjusted

    rejected = corrected < 0.05

    return {
        "corrected_pvalues": corrected,
        "rejected": rejected,
    }


# ═══════════════════════════════════════════════════════════════════════
# 5. 多 seed 稳健性汇总
# ═══════════════════════════════════════════════════════════════════════

def compute_multi_seed_robustness(
    per_seed_results: dict[int, dict],
    test_name: str,
    pvalue_key: str,
) -> dict:
    """汇总多个 seed 的统计检验结果，评估结论稳健性（D-11/D-12）。

    计算:
        1. 收集所有 seed 的 p 值列表
        2. BH-FDR 校正
        3. 结论一致性检查: 所有 seed 的原始 p 值是否在 0.05 同侧（D-12）
        4. p 值汇总统计（均值、中位数、最小值、最大值）
        5. 效果量汇总（均值、标准差）

    参数:
        per_seed_results: dict[int, dict] — 键为 seed 值，值为 compare_* 返回 dict
        test_name: str — 检验名称（如 "ks", "chi2_fixation", "chi2_path"）
        pvalue_key: str — 从 per_seed_results 值中提取 p 值的键名

    返回:
        dict 包含:
            pvalues: list[float] — 每 seed 的原始 p 值
            corrected_pvalues: ndarray — BH-FDR 校正后
            rejected: ndarray(bool) — 是否拒绝
            conclusion_consistent: bool — 所有 seed 结论是否一致（D-12）
            n_seeds: int
            pvalue_mean, pvalue_median, pvalue_min, pvalue_max: float
            effect_size_key: str — 自动检测的效果量键名
            effect_size_mean, effect_size_std: float
    """
    if not per_seed_results:
        return {
            "pvalues": [],
            "corrected_pvalues": np.array([], dtype=np.float64),
            "rejected": np.array([], dtype=bool),
            "conclusion_consistent": True,
            "n_seeds": 0,
            "pvalue_mean": 0.0,
            "pvalue_median": 0.0,
            "pvalue_min": 0.0,
            "pvalue_max": 0.0,
            "effect_size_key": "",
            "effect_size_mean": 0.0,
            "effect_size_std": 0.0,
        }

    # 收集 p 值
    pvalues = [
        float(seed_result.get(pvalue_key, 1.0))
        for seed_result in per_seed_results.values()
    ]

    # BH-FDR 校正
    fdr_result = bh_fdr_correct(pvalues)

    # 结论一致性: 所有 seed 的 p 值是否在 0.05 同侧（D-12）
    pv_array = np.asarray(pvalues)
    all_above = bool(np.all(pv_array >= 0.05))
    all_below = bool(np.all(pv_array < 0.05))
    conclusion_consistent = all_above or all_below

    # p 值汇总统计
    pvalue_mean = float(np.mean(pv_array))
    pvalue_median = float(np.median(pv_array))
    pvalue_min = float(np.min(pv_array))
    pvalue_max = float(np.max(pv_array))

    # 自动检测效果量键名
    # 优先检测: cohens_d (KS), cramers_v (χ²)
    effect_size_key = _detect_effect_size_key(
        next(iter(per_seed_results.values())),
    )
    effect_sizes = [
        float(seed_result.get(effect_size_key, 0.0))
        for seed_result in per_seed_results.values()
    ]
    ef_array = np.asarray(effect_sizes, dtype=np.float64)
    effect_size_mean = float(np.mean(ef_array)) if len(ef_array) > 0 else 0.0
    effect_size_std = float(np.std(ef_array, ddof=1)) if len(ef_array) > 1 else 0.0

    return {
        "pvalues": pvalues,
        "corrected_pvalues": fdr_result["corrected_pvalues"],
        "rejected": fdr_result["rejected"],
        "conclusion_consistent": conclusion_consistent,
        "n_seeds": len(per_seed_results),
        "pvalue_mean": pvalue_mean,
        "pvalue_median": pvalue_median,
        "pvalue_min": pvalue_min,
        "pvalue_max": pvalue_max,
        "effect_size_key": effect_size_key,
        "effect_size_mean": effect_size_mean,
        "effect_size_std": effect_size_std,
    }


def _detect_effect_size_key(sample_result: dict) -> str:
    """从 compare_* 结果 dict 中自动检测效果量键名。

    优先级:
        1. cohens_d（来自 compare_exploration_length）
        2. cramers_v（来自 compare_fixation_probability / compare_path_choice）

    参数:
        sample_result: dict — 任一 compare_* 函数的返回值

    返回:
        str — 效果量键名
    """
    if "cohens_d" in sample_result:
        return "cohens_d"
    if "cramers_v" in sample_result:
        return "cramers_v"
    return ""
