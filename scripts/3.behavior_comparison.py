# -*- coding: utf-8 -*-
# 3.behavior_comparison.py — 行为分布统计对比脚本
#
# 功能概述：
#   统计层面对比猴子模型仿真与真实数据的行为分布，做多 seed 稳健性汇总报告。
#   支持 KS/Wasserstein/ECDF（探索长度）、χ²/Cramér's V（注视概率 + 路径选择）、
#   BH-FDR 多重检验校正、多 seed 结论一致性检验。
#
# 使用方式：
#   python scripts/3.behavior_comparison.py --sim-dir outputs/monkey_simulation/xxx/  |
#       --data-path data/xxx_clean.joblib --fit-path outputs/subject_fit/xxx.joblib
#
# 输出：
#   {subject}_{spec_suffix}_comparison.joblib — 含全部统计检验结果
#   3 个 PNG 图: ECDF / 注视热图 / 路径柱状图

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

# 确保 model 包可被导入
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.comparison import extract_fit_params
from model.distribution import (
    bh_fdr_correct,
    compare_exploration_length,
    compare_fixation_probability,
    compare_path_choice,
    compute_multi_seed_robustness,
)
from model.geometry import LEGAL_PATHS
from model.utils import model_spec_suffix, normalize_model_spec


# ═══════════════════════════════════════════════════════════════════════
# 1. 数据加载
# ═══════════════════════════════════════════════════════════════════════

def load_simulation_data(
    sim_dir: str | Path,
    subject: str,
    spec_suffix: str,
    seeds: tuple[int, ...],
) -> dict:
    """加载 Phase 5 仿真数据（per-seed joblib）。

    从 sim_dir 自动扫描匹配 `{subject}_{spec_suffix}_seed{N}.joblib` 的文件，
    合并所有 seed 的仿真试次。同时加载 `_metrics.joblib` 获取跨 seed 汇总。

    参数:
        sim_dir: str | Path — 仿真输出目录
        subject: str — subject 名称
        spec_suffix: str — model_spec 后缀
        seeds: tuple[int, ...] — seed 列表

    返回:
        dict 包含:
            all_sim_trials: list[dict] — 合并所有 seed 的仿真试次
            per_seed_trials: dict[int, list[dict]] — 每 seed 的仿真试次
            metrics: dict — _metrics.joblib 内容
            n_seeds: int
            n_repeats: int
    """
    sim_path = Path(sim_dir)
    if not sim_path.exists():
        raise FileNotFoundError(f"仿真目录不存在: {sim_path}")

    all_sim_trials: list[dict] = []
    per_seed_trials: dict[int, list[dict]] = {}
    n_repeats: int = 0

    for seed in seeds:
        seed_filename = f"{subject}_{spec_suffix}_seed{seed}.joblib"
        seed_path = sim_path / seed_filename
        if not seed_path.exists():
            print(f"警告: seed {seed} 文件不存在 ({seed_filename})，跳过")
            continue

        seed_data = joblib.load(seed_path)
        trials = seed_data.get("simulated_trials", [])
        per_seed_trials[seed] = trials
        all_sim_trials.extend(trials)

        # 记录 n_repeats（取最后一个 seed 的值，应该都相同）
        n_repeats = seed_data.get("n_repeats", 0)

    # 加载 metrics 文件
    metrics_filename = f"{subject}_{spec_suffix}_metrics.joblib"
    metrics_path = sim_path / metrics_filename
    metrics: dict = {}
    if metrics_path.exists():
        metrics = joblib.load(metrics_path)
    else:
        print(f"警告: metrics 文件不存在 ({metrics_filename})")

    return {
        "all_sim_trials": all_sim_trials,
        "per_seed_trials": per_seed_trials,
        "metrics": metrics,
        "n_seeds": len(per_seed_trials),
        "n_repeats": n_repeats,
    }


def load_real_trials(data_path: str | Path) -> list[dict]:
    """加载真实试次数据。

    复用 scripts/3.simulate_monkey_batch.py 的 _load_trials_from_joblib 模式。
    兼容 DataFrame 格式和 dict 格式的 joblib。

    参数:
        data_path: str | Path — 真实数据 joblib 路径

    返回:
        list[dict] — 试次列表，每个 dict 含 fixation_seq 和 chosen_path
    """
    import pandas as pd

    dp = Path(data_path)
    if not dp.exists():
        raise FileNotFoundError(f"找不到数据文件: {dp}")

    data = joblib.load(dp)

    # DataFrame 格式
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, dict) and "df" in data:
        df = data["df"]
    elif isinstance(data, dict) and "trials" in data:
        # 已经是 trial 列表格式
        return data["trials"]
    else:
        raise ValueError(
            f"无法识别数据格式。期望 DataFrame 或含 'df'/'trials' 键的 dict。"
            f"实际类型: {type(data).__name__}"
        )

    trials: list[dict] = []
    for _idx, row in df.iterrows():
        node_rewards = np.asarray(
            row.get("node_rewards", row.get("reward", None)), dtype=np.float64
        )
        if node_rewards is None:
            reward_cols = [c for c in df.columns if c.startswith("r") and c[1:].isdigit()]
            if reward_cols:
                reward_cols = sorted(reward_cols, key=lambda c: int(c[1:]))
                node_rewards = np.asarray([row[c] for c in reward_cols], dtype=np.float64)

        trial: dict[str, Any] = {"node_rewards": node_rewards}
        # 提取注视序列（1-based 节点列表）
        if "fixation_seq" in row:
            trial["fixation_seq"] = row["fixation_seq"]
        if "chosen_path" in row:
            trial["chosen_path"] = row["chosen_path"]
        if "stop_step" in row:
            trial["stop_step"] = row["stop_step"]
        trials.append(trial)

    print(f"从 {dp.name} 加载了 {len(trials)} 个试次")
    return trials


# ═══════════════════════════════════════════════════════════════════════
# 2. CLI 参数解析
# ═══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="行为分布对比：猴子模型仿真 vs 真实数据的统计检验与多 seed 稳健性",
    )
    parser.add_argument(
        "--sim-dir",
        type=str,
        required=True,
        help="Phase 5 仿真输出目录（自动扫描 *seed*.joblib）（D-02）",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="真实数据 joblib 路径（data/*_clean.joblib）（D-02）",
    )
    parser.add_argument(
        "--fit-path",
        type=str,
        required=True,
        help="拟合结果 joblib 路径（获取参数和 model_spec）（D-02）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/behavior_comparison",
        help="输出目录，默认 outputs/behavior_comparison",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4,5,6,7,8,9",
        help="逗号分隔整数，默认 0-9（D-11）",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="注视频率矩阵步数上限，默认 20",
    )
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="subject 名称（默认从 --data-path 推导）",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="跳过已存在的输出文件",
    )
    return parser


# ═══════════════════════════════════════════════════════════════════════
# 3. 主对比分析流程
# ═══════════════════════════════════════════════════════════════════════

def _derive_subject_name(data_path: str) -> str:
    """从数据文件路径推导 subject 名称。"""
    stem = Path(data_path).stem
    for suffix in ("_sim_clean", "_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def run_comparison(args: argparse.Namespace) -> Path:
    """执行行为分布对比分析的主流程。

    流程:
        1. 加载真实数据
        2. 加载拟合结果 → explore_params, stop_params, choice_params, model_spec
        3. 解析 subject 名称和 model_spec_suffix
        4. 从 --sim-dir 加载仿真数据（per seed）
        5. 单 pool 对比（全 seed 合并后 vs 真实数据）
        6. 多 seed 稳健性（每 seed 单独 vs 真实数据）
        7. BH-FDR 校正（3 个检验的 p 值）
        8. 保存输出 joblib
        9. 输出对比图
        10. 打印汇总表

    参数:
        args: argparse.Namespace — CLI 参数

    返回:
        Path — 输出 joblib 文件路径
    """
    start_time = time.perf_counter()

    # ── 1. 加载真实数据 ──
    data_trials = load_real_trials(args.data_path)

    # ── 2. 加载拟合结果 ──
    fit_path = Path(args.fit_path)
    if not fit_path.exists():
        raise FileNotFoundError(f"找不到拟合结果文件: {fit_path}")
    fit_data = joblib.load(fit_path)
    explore_params, stop_params, choice_params, model_spec_raw, normalization_stats = extract_fit_params(fit_data)
    model_spec = normalize_model_spec(model_spec_raw)

    # ── 3. 解析 subject 和 spec_suffix ──
    subject = args.subject if args.subject else _derive_subject_name(args.data_path)
    spec_suffix = model_spec_suffix(model_spec)

    # 尝试从同目录下加载停止和选择阶段的参数
    fit_dir = fit_path.parent
    fit_stem = fit_path.stem
    if "_exploration_params" in fit_stem:
        base_stem = fit_stem.replace("_exploration_params", "")
        stopping_path = fit_dir / f"{base_stem}_stopping_params.joblib"
        choice_path_file = fit_dir / f"{base_stem}_choice_params.joblib"

        if stopping_path.exists():
            stopping_data = joblib.load(stopping_path)
            if "params" in stopping_data:
                stop_params = dict(stopping_data["params"])

        if choice_path_file.exists():
            choice_data = joblib.load(choice_path_file)
            if "params" in choice_data:
                choice_params = dict(choice_data["params"])

    # ── 4. 从 --sim-dir 加载仿真数据 ──
    seeds_tuple = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    max_steps = args.max_steps

    sim_data = load_simulation_data(
        sim_dir=args.sim_dir,
        subject=subject,
        spec_suffix=spec_suffix,
        seeds=seeds_tuple,
    )
    all_sim_trials = sim_data["all_sim_trials"]
    per_seed_trials = sim_data["per_seed_trials"]
    n_seeds = sim_data["n_seeds"]
    n_repeats = sim_data["n_repeats"]

    if n_seeds == 0:
        raise ValueError(
            f"未找到任何仿真数据。请检查 --sim-dir、--subject 和 model_spec 是否匹配。"
            f"期望文件名模式: {subject}_{spec_suffix}_seedN.joblib"
        )

    # ── 5. 单 pool 对比（全 seed 合并后 vs 真实数据）──
    # 提取步数列表
    sim_steps = [len(t["fixation_seq"]) for t in all_sim_trials]
    data_steps = [len(t["fixation_seq"]) for t in data_trials if "fixation_seq" in t]

    exploration_result = compare_exploration_length(sim_steps, data_steps)
    fixation_result = compare_fixation_probability(all_sim_trials, data_trials, max_steps=max_steps)
    path_result = compare_path_choice(all_sim_trials, data_trials)

    # ── 6. 多 seed 稳健性（每 seed 单独 vs 真实数据）──
    per_seed_exploration: dict[int, dict] = {}
    per_seed_fixation: dict[int, dict] = {}
    per_seed_path: dict[int, dict] = {}

    for seed, seed_trials in per_seed_trials.items():
        seed_sim_steps = [len(t["fixation_seq"]) for t in seed_trials]
        per_seed_exploration[seed] = compare_exploration_length(seed_sim_steps, data_steps)
        per_seed_fixation[seed] = compare_fixation_probability(seed_trials, data_trials, max_steps=max_steps)
        per_seed_path[seed] = compare_path_choice(seed_trials, data_trials)

    exploration_robustness = compute_multi_seed_robustness(
        per_seed_exploration, "ks", "ks_pvalue",
    )
    fixation_robustness = compute_multi_seed_robustness(
        per_seed_fixation, "chi2", "chi2_pvalue",
    )
    path_robustness = compute_multi_seed_robustness(
        per_seed_path, "chi2", "chi2_pvalue",
    )

    # ── 7. BH-FDR 校正（单 pool 的 3 个 p 值）──
    pool_pvalues = [
        exploration_result["ks_pvalue"],
        fixation_result["chi2_pvalue"],
        path_result["chi2_pvalue"],
    ]
    fdr_result = bh_fdr_correct(pool_pvalues)

    # ── 8. 保存输出 ──
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = f"{subject}_{spec_suffix}_comparison.joblib"
    output_path = output_dir / output_filename

    if args.skip_existing and output_path.exists():
        print(f"跳过已有文件: {output_filename}")
        return output_path

    output: dict[str, Any] = {
        "metadata": {
            "data_path": str(Path(args.data_path).resolve()),
            "fit_path": str(Path(args.fit_path).resolve()),
            "sim_dir": str(Path(args.sim_dir).resolve()),
            "model_spec": model_spec,
            "subject": subject,
            "spec_suffix": spec_suffix,
            "seeds": list(seeds_tuple),
            "n_seeds": n_seeds,
            "n_repeats": n_repeats,
            "max_steps": max_steps,
        },
        "exploration": exploration_result,
        "fixation": fixation_result,
        "path_choice": path_result,
        "fdr_correction": fdr_result,
        "robustness": {
            "exploration": exploration_robustness,
            "fixation": fixation_robustness,
            "path_choice": path_robustness,
        },
        "per_seed": {
            "exploration": per_seed_exploration,
            "fixation": per_seed_fixation,
            "path_choice": per_seed_path,
        },
    }

    joblib.dump(output, output_path, compress=3)

    # ── 9. 输出对比图 ──
    fig_paths = plot_comparison_figures(output, output_dir, subject)

    # ── 10. 打印汇总表 ──
    elapsed = time.perf_counter() - start_time
    _print_summary(output, elapsed)

    print(f"输出已保存: {output_path}")
    return output_path


# ═══════════════════════════════════════════════════════════════════════
# 4. 图表输出
# ═══════════════════════════════════════════════════════════════════════

def plot_comparison_figures(
    comparison_result: dict,
    output_dir: Path,
    subject: str,
) -> dict:
    """生成行为分布对比的 3 张图表。

    图 1: 探索长度 ECDF 对比图
    图 2: 14 节点注视频率热图
    图 3: 路径选择频率柱状图

    参数:
        comparison_result: dict — run_comparison 的输出
        output_dir: Path — 输出目录
        subject: str — subject 名称

    返回:
        dict — 键为 "ecdf"/"heatmap"/"path_bar"，值为输出文件路径
    """
    import matplotlib
    matplotlib.use("agg")  # 非交互后端
    import matplotlib.pyplot as plt

    fig_paths: dict[str, Path] = {}

    # ── 图 1: 探索长度 ECDF 对比图 ──
    ex = comparison_result["exploration"]
    ecdf_x = ex.get("ecdf_x", np.array([]))
    sim_ecdf = ex.get("sim_ecdf", np.array([]))
    data_ecdf = ex.get("data_ecdf", np.array([]))

    if len(ecdf_x) > 0:
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.step(ecdf_x, sim_ecdf, where="post", color="steelblue", linewidth=2, label="Simulation")
        ax1.step(ecdf_x, data_ecdf, where="post", color="black", linewidth=2, label="Data")
        ax1.set_xlabel("Exploration Steps", fontsize=12)
        ax1.set_ylabel("Cumulative Probability", fontsize=12)
        ax1.set_title(f"ECDF: Exploration Length — {subject}", fontsize=13)
        # 标注 KS 统计量和 p 值
        ks_text = f"KS={ex['ks_stat']:.3f}, p={ex['ks_pvalue']:.4f}"
        ax1.text(0.65, 0.15, ks_text, transform=ax1.transAxes, fontsize=10,
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
        ax1.legend(loc="upper left", fontsize=10)
        ax1.set_ylim(0, 1.05)
        ax1.grid(True, alpha=0.3)
        fig1.tight_layout()
        ecdf_path = output_dir / f"{subject}_ecdf.png"
        fig1.savefig(ecdf_path, dpi=150)
        plt.close(fig1)
        fig_paths["ecdf"] = ecdf_path

    # ── 图 2: 14 节点注视频率热图 ──
    fix = comparison_result["fixation"]
    sim_freq = fix.get("sim_freq_matrix", np.zeros((14, max_steps)))
    data_freq = fix.get("data_freq_matrix", np.zeros((14, max_steps)))

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    # 仿真热图
    im1 = ax2a.imshow(sim_freq, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax2a.set_ylabel("Node (1-14)", fontsize=11)
    ax2a.set_yticks(range(14))
    ax2a.set_yticklabels([str(i + 1) for i in range(14)], fontsize=8)
    ax2a.set_title("Simulation", fontsize=12)
    plt.colorbar(im1, ax=ax2a, label="Fixation Frequency")

    # 真实数据热图
    im2 = ax2b.imshow(data_freq, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    ax2b.set_xlabel("Step (1-based)", fontsize=11)
    ax2b.set_ylabel("Node (1-14)", fontsize=11)
    ax2b.set_yticks(range(14))
    ax2b.set_yticklabels([str(i + 1) for i in range(14)], fontsize=8)
    ax2b.set_title("Data", fontsize=12)
    plt.colorbar(im2, ax=ax2b, label="Fixation Frequency")

    fig2.suptitle(f"Fixation Probability Heatmap — {subject}", fontsize=13, y=1.02)
    fig2.tight_layout()
    heatmap_path = output_dir / f"{subject}_heatmap.png"
    fig2.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    fig_paths["heatmap"] = heatmap_path

    # ── 图 3: 路径选择频率柱状图 ──
    pc = comparison_result["path_choice"]
    sim_path_freq = pc.get("sim_path_freq", {})
    data_path_freq = pc.get("data_path_freq", {})

    # 在 LEGAL_PATHS 顺序上取频率
    sim_freqs = [sim_path_freq.get(path, 0.0) for path in LEGAL_PATHS]
    data_freqs = [data_path_freq.get(path, 0.0) for path in LEGAL_PATHS]

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(LEGAL_PATHS))
    width = 0.35
    ax3.bar(x_pos - width / 2, sim_freqs, width, color="steelblue", label="Simulation", alpha=0.8)
    ax3.bar(x_pos + width / 2, data_freqs, width, color="black", label="Data", alpha=0.8)
    ax3.set_xlabel("Path (1-8)", fontsize=12)
    ax3.set_ylabel("Selection Frequency", fontsize=12)
    ax3.set_title(f"Path Choice Distribution — {subject}", fontsize=13)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([str(i + 1) for i in range(len(LEGAL_PATHS))], fontsize=9)
    # 标注 χ² 统计量和 p 值
    chi2_text = f"χ²={pc['chi2_stat']:.2f}, p={pc['chi2_pvalue']:.4f}"
    ax3.text(0.65, 0.92, chi2_text, transform=ax3.transAxes, fontsize=10,
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    ax3.legend(loc="upper left", fontsize=10)
    ax3.set_ylim(0, max(max(sim_freqs, default=0), max(data_freqs, default=0)) * 1.15 + 0.01)
    fig3.tight_layout()
    path_bar_path = output_dir / f"{subject}_path_bar.png"
    fig3.savefig(path_bar_path, dpi=150)
    plt.close(fig3)
    fig_paths["path_bar"] = path_bar_path

    return fig_paths


# ═══════════════════════════════════════════════════════════════════════
# 5. 汇总打印
# ═══════════════════════════════════════════════════════════════════════

def _sig_mark(p: float) -> str:
    """根据 p 值返回显著性标记。"""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _print_summary(
    comparison_result: dict,
    elapsed: float,
) -> None:
    """打印行为分布对比汇总表。"""
    ex = comparison_result["exploration"]
    fix = comparison_result["fixation"]
    pc = comparison_result["path_choice"]
    fdr = comparison_result["fdr_correction"]
    robust = comparison_result["robustness"]

    corr_pv = fdr["corrected_pvalues"]
    rejected = fdr["rejected"]

    print(f"{'=' * 70}")
    print(f"  行为分布对比汇总")
    print(f"{'=' * 70}")

    # 探索长度
    ks_sig = _sig_mark(ex["ks_pvalue"])
    fdr_sig = _sig_mark(corr_pv[0]) if len(corr_pv) > 0 else ""
    print(f"  探索长度分布:")
    print(f"    KS 统计量: {ex['ks_stat']:.4f}  p 值(原始): {ex['ks_pvalue']:.4f}{ks_sig}")
    if len(corr_pv) > 0:
        print(f"    p 值(FDR): {float(corr_pv[0]):.4f}{fdr_sig}")
    print(f"    Wasserstein: {ex['wasserstein']:.4f}")
    print(f"    Cohen's d: {ex['cohens_d']:.4f}")

    # 注视概率
    fix_sig = _sig_mark(fix["chi2_pvalue"])
    fdr_fix_sig = _sig_mark(float(corr_pv[1])) if len(corr_pv) > 1 else ""
    print(f"  注视概率分布:")
    print(f"    χ² 统计量: {fix['chi2_stat']:.2f}  p 值(原始): {fix['chi2_pvalue']:.4f}{fix_sig}")
    if len(corr_pv) > 1:
        print(f"    p 值(FDR): {float(corr_pv[1]):.4f}{fdr_fix_sig}")
    print(f"    Cramér's V: {fix['cramers_v']:.4f}")

    # 路径选择
    pc_sig = _sig_mark(pc["chi2_pvalue"])
    fdr_pc_sig = _sig_mark(float(corr_pv[2])) if len(corr_pv) > 2 else ""
    print(f"  路径选择分布:")
    print(f"    χ² 统计量: {pc['chi2_stat']:.2f}  p 值(原始): {pc['chi2_pvalue']:.4f}{pc_sig}")
    if len(corr_pv) > 2:
        print(f"    p 值(FDR): {float(corr_pv[2]):.4f}{fdr_pc_sig}")
    print(f"    Cramér's V: {pc['cramers_v']:.4f}")

    # 显著性标记图例
    print(f"  显著性: * p<0.05, ** p<0.01, *** p<0.001")

    # 多 seed 稳健性
    print(f"  多 seed 稳健性 ({robust['exploration']['n_seeds']} seeds):")

    for name, rob in [("探索长度", robust["exploration"]),
                      ("注视概率", robust["fixation"]),
                      ("路径选择", robust["path_choice"])]:
        consistent = rob["conclusion_consistent"]
        status = "一致" if consistent else "不一致"
        pval_range = f"[{rob['pvalue_min']:.4f}, {rob['pvalue_max']:.4f}]"
        es_key = rob["effect_size_key"]
        es_info = f", {es_key}={rob['effect_size_mean']:.4f}±{rob['effect_size_std']:.4f}" if es_key else ""
        print(f"    {name}: 结论{status}, p 值范围 {pval_range}{es_info}")

    print(f"  耗时: {elapsed:.1f}s")
    print(f"{'=' * 70}")


# ═══════════════════════════════════════════════════════════════════════
# 6. 脚本入口
# ═══════════════════════════════════════════════════════════════════════

def main() -> int:
    """脚本入口。"""
    parser = build_parser()
    args = parser.parse_args()
    run_comparison(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
