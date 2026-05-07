# -*- coding: utf-8 -*-
# 3.simulate_monkey_batch.py — 批量猴子模型仿真验证脚本
#
# 功能概述：
#   基于已拟合的猴子模型参数，批量生成合成行为数据，验证模型可重现自身行为统计特征。
#   支持多 model_spec 笛卡尔积、多 seed 仿真、破坏性对照。
#
# 使用方式：
#   python scripts/3.simulate_monkey_batch.py --fit-path outputs/subject_fit/xxx.joblib --data-path data/xxx_clean.joblib
#   python scripts/3.simulate_monkey_batch.py --fit-path xxx.joblib --data-path data/xxx.joblib --n-repeats 100 --seeds 0,1,2
#
# 输出：
#   per-seed .joblib: 每个 seed 独立仿真结果
#   _metrics.joblib: 跨 seed 汇总指标
#   _destructive.joblib: 破坏性对照结果（可选）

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

from model.comparison import DEFAULT_CHOICE_PARAMS, DEFAULT_STOP_PARAMS, extract_fit_params
from model.geometry import build_geometry
from model.utils import model_spec_suffix, normalize_model_spec
from model.validation import (
    compute_validation_metrics,
    generate_destructive_controls,
    generate_model_spec_cartesian,
    simulate_monkey_multi_seed,
)


# ═══════════════════════════════════════════════════════════════════════
# 1. 数据加载与参数提取
# ═══════════════════════════════════════════════════════════════════════

def load_fit_and_trials(
    fit_path: str | Path,
    data_path: str | Path,
) -> tuple[dict, dict, dict, dict, dict | None, list[dict], list[np.ndarray]]:
    """加载拟合结果和真实试次数据。

    复用 scripts/3.compare_agent.py 的 load_fit_results 和 load_subject_trials 模式。

    参数:
        fit_path: str | Path — 拟合结果 joblib 路径
        data_path: str | Path — 真实数据 joblib 路径

    返回:
        (explore_params, stop_params, choice_params, model_spec,
         normalization_stats, trials, node_rewards_list)
    """
    # 加载拟合结果
    fp = Path(fit_path)
    if not fp.exists():
        raise FileNotFoundError(f"找不到拟合结果文件: {fp}")
    fit_data = joblib.load(fp)
    explore_params, stop_params, choice_params, model_spec, normalization_stats = extract_fit_params(fit_data)

    # 尝试从同目录下加载停止和选择阶段的参数（与 compare_agent.py 一致）
    fit_dir = fp.parent
    fit_stem = fp.stem
    if "_exploration_params" in fit_stem:
        base_stem = fit_stem.replace("_exploration_params", "")
        stopping_path = fit_dir / f"{base_stem}_stopping_params.joblib"
        choice_path_file = fit_dir / f"{base_stem}_choice_params.joblib"

        if stopping_path.exists():
            stopping_data = joblib.load(stopping_path)
            if "params" in stopping_data:
                stop_params = dict(stopping_data["params"])
                print(f"从 {stopping_path.name} 加载了停止参数")

        if choice_path_file.exists():
            choice_data = joblib.load(choice_path_file)
            if "params" in choice_data:
                choice_params = dict(choice_data["params"])
                print(f"从 {choice_path_file.name} 加载了选择参数")

    # 加载真实试次数据
    dp = Path(data_path)
    if not dp.exists():
        raise FileNotFoundError(f"找不到数据文件: {dp}")
    trials = _load_trials_from_joblib(dp)

    # 提取 node_rewards 列表
    node_rewards_list = [np.asarray(t["node_rewards"], dtype=np.float64) for t in trials]

    print(f"从 {dp.name} 加载了 {len(trials)} 个试次")
    print(f"model_spec: {model_spec}")
    return explore_params, stop_params, choice_params, model_spec, normalization_stats, trials, node_rewards_list


def _load_trials_from_joblib(data_path: Path) -> list[dict]:
    """从 .joblib 文件加载试次数据（兼容 DataFrame 和 dict 格式）。"""
    import pandas as pd

    data = joblib.load(data_path)

    # DataFrame 格式：遍历行提取 trial dict
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, dict) and "df" in data:
        df = data["df"]
    elif isinstance(data, dict) and "trials" in data:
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
        # 尝试提取注视序列（如果存在）
        if "fixation_seq" in row:
            trial["fixation_seq"] = row["fixation_seq"]
        if "chosen_path" in row:
            trial["chosen_path"] = row["chosen_path"]
        if "stop_step" in row:
            trial["stop_step"] = row["stop_step"]
        trials.append(trial)

    return trials


# ═══════════════════════════════════════════════════════════════════════
# 2. 偏置组合名称解析
# ═══════════════════════════════════════════════════════════════════════

def _parse_bias_combo_arg(bias_text: str) -> list[str | tuple[str, ...]]:
    """将 CLI 的 --biases 参数解析为偏置组合列表。

    支持格式：
        "all,none" → ["all", "none"]
        "all,none,side" → ["all", "none", "side"]
    """
    tokens = [t.strip() for t in bias_text.split(",") if t.strip()]
    return tokens


# ═══════════════════════════════════════════════════════════════════════
# 3. CLI 参数解析
# ═══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="批量猴子模型仿真验证：基于拟合参数生成合成行为数据",
    )
    parser.add_argument(
        "--fit-path",
        type=str,
        required=True,
        help="拟合结果 joblib 路径（包含 explore_params 等）",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="真实数据 joblib 路径（data/*_clean.joblib）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/monkey_simulation",
        help="输出目录，默认 outputs/monkey_simulation",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=500,
        help="每试次重复次数（D-02），默认 500",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4,5,6,7,8,9",
        help="逗号分隔的种子列表（D-02），默认 0-9",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="最大探索步数，默认 20",
    )
    parser.add_argument(
        "--update-modes",
        type=str,
        default="separate",
        help="逗号分隔的 update_mode 列表（D-04），默认 separate",
    )
    parser.add_argument(
        "--normalizations",
        type=str,
        default="stepwise_zscore,raw",
        help="逗号分隔的 normalization 列表（D-05），默认 stepwise_zscore,raw",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="all,none",
        help="逗号分隔的偏置组合列表（D-05/D-08），默认 all,none",
    )
    parser.add_argument(
        "--destructive",
        action="store_true",
        help="启用破坏性对照（D-09）",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="跳过已存在的输出文件",
    )
    return parser


# ═══════════════════════════════════════════════════════════════════════
# 4. 主仿真流程
# ═══════════════════════════════════════════════════════════════════════

def _derive_subject_name(fit_path: str, data_path: str) -> str:
    """从文件路径推导 subject 名称。"""
    # 优先从 data_path 推导（通常更简洁）
    stem = Path(data_path).stem
    for suffix in ("_sim_clean", "_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def run_simulation(args: argparse.Namespace) -> Path:
    """执行批量猴子模型仿真验证的主流程。

    流程:
        1. 加载拟合结果和试次数据
        2. 生成 model_spec 笛卡尔积
        3. 对每个 model_spec 运行多 seed 仿真并保存结果
        4. 若启用 --destructive，运行破坏性对照
        5. 打印汇总

    参数:
        args: argparse.Namespace — CLI 参数

    返回:
        Path — 输出目录
    """
    start_time = time.perf_counter()

    # ── 1. 加载数据 ──
    (explore_params, stop_params, choice_params,
     model_spec, normalization_stats, trials, node_rewards_list) = load_fit_and_trials(
        args.fit_path, args.data_path
    )

    # 主 model_spec（来自拟合文件的规格）
    main_spec = normalize_model_spec(model_spec)
    subject = _derive_subject_name(args.fit_path, args.data_path)
    geom = build_geometry(l=1.0)

    # ── 2. 解析参数 ──
    seeds_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    seeds_tuple = tuple(seeds_list)
    update_modes = tuple(um.strip() for um in args.update_modes.split(",") if um.strip())
    normalizations = tuple(n.strip() for n in args.normalizations.split(",") if n.strip())
    bias_combos = tuple(_parse_bias_combo_arg(args.biases))

    n_repeats = args.n_repeats
    max_steps = args.max_steps

    # ── 3. 生成 model_spec 笛卡尔积 ──
    model_specs = generate_model_spec_cartesian(
        update_modes=update_modes,
        normalizations=normalizations,
        bias_combos=bias_combos,
    )
    print(f"model_spec 笛卡尔积: {len(model_specs)} 个组合")
    for i, spec in enumerate(model_specs):
        print(f"  [{i}] {model_spec_suffix(spec)}")

    # ── 4. 输出目录 ──
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 5. 对每个 model_spec 运行仿真 ──
    for spec_idx, spec in enumerate(model_specs):
        spec_suffix = model_spec_suffix(spec)
        print(f"[{spec_idx + 1}/{len(model_specs)}] 仿真 model_spec: {spec_suffix}")

        # 检查 global_scaling 的 normalization_stats
        if spec["normalization"] == "global_scaling" and normalization_stats is None:
            raise ValueError(
                "global_scaling 模式需要 normalization_stats，但拟合文件中未找到。"
            )

        # 多 seed 仿真
        multi_seed_results = simulate_monkey_multi_seed(
            explore_params=explore_params,
            stop_params=stop_params,
            choice_params=choice_params,
            trials=trials,
            geom=geom,
            model_spec=spec,
            seeds=seeds_tuple,
            n_repeats=n_repeats,
            max_steps=max_steps,
            normalization_stats=normalization_stats,
        )

        # ── 5a. 保存每个 seed 的仿真结果 ──
        per_seed_metrics: dict[int, dict] = {}
        for seed, result in multi_seed_results.items():
            seed_filename = f"{subject}_{spec_suffix}_seed{seed}.joblib"
            seed_path = output_dir / seed_filename

            if args.skip_existing and seed_path.exists():
                print(f"  跳过已有文件: {seed_filename}")
            else:
                seed_payload = {
                    "simulated_trials": result["simulated_trials"],
                    "seed": seed,
                    "model_spec": spec,
                    "n_repeats": n_repeats,
                    "max_steps": max_steps,
                }
                joblib.dump(seed_payload, seed_path, compress=3)

            per_seed_metrics[seed] = result["metrics"]

        # ── 5b. 计算跨 seed 汇总 ──
        avg_steps_list = [m["avg_steps"] for m in per_seed_metrics.values()]
        avg_steps_mean = float(np.mean(avg_steps_list))
        avg_steps_std = float(np.std(avg_steps_list))
        avg_steps_cv = avg_steps_std / avg_steps_mean if avg_steps_mean > 0 else 0.0

        forced_stop_list = [m["forced_stop_rate"] for m in per_seed_metrics.values()]

        metrics_payload: dict[str, Any] = {
            "per_seed_metrics": per_seed_metrics,
            "cross_seed_summary": {
                "avg_steps_mean": avg_steps_mean,
                "avg_steps_std": avg_steps_std,
                "avg_steps_cv": avg_steps_cv,
                "forced_stop_rate_mean": float(np.mean(forced_stop_list)),
                "n_seeds": len(seeds_tuple),
            },
            "model_spec": spec,
            "n_repeats": n_repeats,
            "seeds": list(seeds_tuple),
        }
        metrics_path = output_dir / f"{subject}_{spec_suffix}_metrics.joblib"
        joblib.dump(metrics_payload, metrics_path, compress=3)

        print(
            f"  avg_steps={avg_steps_mean:.2f} ± {avg_steps_std:.2f} "
            f"(CV={avg_steps_cv:.4f}), forced_stop={np.mean(forced_stop_list):.3f}"
        )

    # ── 6. 破坏性对照（可选）──
    if args.destructive:
        print(f"运行破坏性对照（主 model_spec: {model_spec_suffix(main_spec)}）...")

        destructive_controls = generate_destructive_controls(
            explore_params=explore_params,
            stop_params=stop_params,
            choice_params=choice_params,
            model_spec=main_spec,
            seed=42,
        )

        original_metrics_result = simulate_monkey_multi_seed(
            explore_params=explore_params,
            stop_params=stop_params,
            choice_params=choice_params,
            trials=trials,
            geom=geom,
            model_spec=main_spec,
            seeds=(0,),  # 破坏性对照用单 seed 即可
            n_repeats=min(n_repeats, 200),  # 减少重复次数以加速
            max_steps=max_steps,
            normalization_stats=normalization_stats,
        )
        original_metrics = original_metrics_result[0]["metrics"]

        controls_result: dict[str, dict] = {}
        for ctrl_name, (ctrl_explore, ctrl_stop, ctrl_choice) in destructive_controls.items():
            print(f"  对照组: {ctrl_name}")
            ctrl_results = simulate_monkey_multi_seed(
                explore_params=ctrl_explore,
                stop_params=ctrl_stop,
                choice_params=ctrl_choice,
                trials=trials,
                geom=geom,
                model_spec=main_spec,
                seeds=(0,),
                n_repeats=min(n_repeats, 200),
                max_steps=max_steps,
                normalization_stats=normalization_stats,
            )
            ctrl_metrics = ctrl_results[0]["metrics"]
            controls_result[ctrl_name] = {
                "explore_params": ctrl_explore,
                "stop_params": ctrl_stop,
                "choice_params": ctrl_choice,
                "metrics": ctrl_metrics,
            }

        destructive_payload: dict[str, Any] = {
            "controls": controls_result,
            "original_metrics": original_metrics,
            "model_spec": main_spec,
        }
        destructive_path = output_dir / f"{subject}_{model_spec_suffix(main_spec)}_destructive.joblib"
        joblib.dump(destructive_payload, destructive_path, compress=3)
        print(f"破坏性对照结果已保存: {destructive_path}")

    # ── 7. 打印汇总 ──
    elapsed = time.perf_counter() - start_time
    print(f"仿真完成，耗时 {elapsed:.1f}s，输出目录: {output_dir}")

    return output_dir


def main() -> int:
    """脚本入口。"""
    parser = build_parser()
    args = parser.parse_args()
    run_simulation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
