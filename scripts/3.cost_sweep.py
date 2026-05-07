# -*- coding: utf-8 -*-
# 3.cost_sweep.py — cost_per_fixation 参数扫描脚本
#
# 功能概述：
#   对多种 cost × depth 组合批量运行 VOI agent 仿真，
#   计算每配置的 4 项输出指标（D-08），保存为 .joblib 格式。
#
# 使用方式：
#   python scripts/3.cost_sweep.py --joblib-path outputs/subject_fit/xxx.joblib
#   python scripts/3.cost_sweep.py --joblib-path xxx.joblib --depth 2 --n-repeats 50
#
# 输出指标（D-08）：
#   - avg_steps:       平均探索步数
#   - path_accuracy:   路径正确率（chosen_path == true best path 的比例）
#   - avg_D_t:         最终 D_t 均值
#   - residual_max_voi: 剩余最大 VOI 均值

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

# 确保 model 包可被导入
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.geometry import LEGAL_PATHS, build_geometry
from model.optimal import simulate_voi_batch
from model.utils import normalize_model_spec
from model.voi import cost_sweep_configs


# ═══════════════════════════════════════════════════════════════════════
# 1. 默认 reward 配置生成
# ═══════════════════════════════════════════════════════════════════════

def generate_default_rewards(n_configs: int = 100, seed: int = 42) -> list[dict]:
    """生成默认随机 reward 配置列表（D-12 补充）。

    当 joblib 不含 trials 数据且未指定 --reward-config 时使用。
    每个配置包含 14 个节点的奖励值，范围 [1, 6]，均匀采样。

    参数:
        n_configs: int — 配置数量，默认 100
        seed: int — 随机种子，默认 42

    返回:
        list[dict] — 每个 dict 包含 "node_rewards" 键
    """
    rng = np.random.default_rng(seed)
    configs: list[dict] = []
    for _ in range(n_configs):
        rewards = rng.uniform(1.0, 6.0, size=14).astype(np.float64)
        configs.append({"node_rewards": rewards})
    return configs


# ═══════════════════════════════════════════════════════════════════════
# 2. 真实最佳路径计算
# ═══════════════════════════════════════════════════════════════════════

def find_best_path(node_rewards: np.ndarray) -> tuple[int, int, int]:
    """根据节点真实奖励选出总价值最大的合法路径。

    参数:
        node_rewards: ndarray(14,) — 14 个节点的真实奖励值（1-based 节点 1..14）

    返回:
        tuple[int, int, int] — 最佳路径的 1-based 节点编号
    """
    best_path: tuple[int, int, int] = LEGAL_PATHS[0]
    best_value = -np.inf
    for path in LEGAL_PATHS:
        # 节点编号 n 对应 0-based 索引 n-1
        idx = [n - 1 for n in path]
        value = float(node_rewards[idx].sum())
        if value > best_value:
            best_value = value
            best_path = path
    return best_path


# ═══════════════════════════════════════════════════════════════════════
# 3. 指标计算
# ═══════════════════════════════════════════════════════════════════════

def compute_sweep_metrics(
    results: list[dict],
    best_paths: list[tuple[int, int, int]],
) -> dict[str, float]:
    """从仿真结果列表计算 4 项输出指标（D-08）。

    参数:
        results: list[dict] — simulate_voi_batch 返回的结果列表
        best_paths: list[tuple[int,int,int]] — 每个 trial_config 的真实最佳路径，
            长度应与 trial_configs 相同。best_paths 按 trial_config 顺序重复
            n_repeats 次后与 results 对齐。

    返回:
        dict — 包含 4 项指标的字典:
            avg_steps: float — 平均探索步数
            path_accuracy: float — 路径正确率 [0, 1]
            avg_D_t: float — 最终 D_t 均值
            residual_max_voi: float — 剩余最大 VOI 均值
    """
    if not results:
        return {
            "avg_steps": 0.0,
            "path_accuracy": 0.0,
            "avg_D_t": 0.0,
            "residual_max_voi": 0.0,
        }

    # 平均探索步数
    steps = [len(r["fixation_seq"]) for r in results]
    avg_steps = float(np.mean(steps))

    # 路径正确率
    correct = [
        1 if r["chosen_path"] == bp else 0
        for r, bp in zip(results, best_paths)
    ]
    path_accuracy = float(np.mean(correct))

    # 最终 D_t 均值
    dt_values = [float(r["D_t_seq"][-1]) for r in results]
    avg_D_t = float(np.mean(dt_values))

    # 剩余最大 VOI 均值
    residual_voi = [float(np.max(r["voi_seq"][-1])) for r in results]
    residual_max_voi = float(np.mean(residual_voi))

    return {
        "avg_steps": avg_steps,
        "path_accuracy": path_accuracy,
        "avg_D_t": avg_D_t,
        "residual_max_voi": residual_max_voi,
    }


# ═══════════════════════════════════════════════════════════════════════
# 4. 主扫描流程
# ═══════════════════════════════════════════════════════════════════════

def run_cost_sweep(args: argparse.Namespace) -> Path:
    """执行成本参数扫描主流程。

    参数:
        args: argparse.Namespace — CLI 参数

    返回:
        Path — 输出 joblib 文件路径
    """
    start_time = time.perf_counter()

    # ── 加载 joblib 数据 ──
    joblib_path = Path(args.joblib_path)
    if not joblib_path.exists():
        raise FileNotFoundError(f"找不到数据文件: {joblib_path}")

    data = joblib.load(joblib_path)

    # 提取探索参数
    if "params" in data:
        # 直接从拟合输出的 params 字典提取
        explore_params = data["params"]
    elif "explore_params" in data:
        explore_params = data["explore_params"]
    else:
        raise ValueError(
            f"joblib 文件中未找到 params 或 explore_params 键。"
            f"可用键: {list(data.keys())}"
        )

    # 构建 model_spec
    if "metadata" in data and "model_spec" in data["metadata"]:
        model_spec = data["metadata"]["model_spec"]
    else:
        model_spec = None

    # ── 确定 trial 配置 ──
    if args.reward_config != "default":
        # 从 JSON 字符串解析 reward 配置
        try:
            reward_list = json.loads(args.reward_config)
            if isinstance(reward_list, dict):
                # 单个配置 → 包装为列表
                reward_list = [reward_list]
            trial_configs = [
                {"node_rewards": np.asarray(rc["node_rewards"], dtype=np.float64)}
                for rc in reward_list
            ]
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(
                f"--reward-config 必须是合法 JSON，"
                f"格式: [{{\"node_rewards\": [...]}}]，错误: {exc}"
            ) from exc
    else:
        # 尝试从 joblib 的 trials 数据提取
        trials_data = data.get("trials", None)
        if trials_data is not None:
            trial_configs = [
                {"node_rewards": np.asarray(t["node_rewards"], dtype=np.float64)}
                for t in trials_data
            ]
            print(f"从 joblib 提取 {len(trial_configs)} 个 trial 配置")
        else:
            # 生成默认随机 reward 配置
            trial_configs = generate_default_rewards(
                n_configs=100, seed=42,
            )
            print("使用默认随机 reward 配置（100 个）")

    # ── 构建几何 ──
    geom = build_geometry(l=1.0)

    # ── 获取成本扫描配置 ──
    costs = cost_sweep_configs()

    # ── 为每个 trial 配置计算真实最佳路径 ──
    best_paths_per_config = [
        find_best_path(tc["node_rewards"]) for tc in trial_configs
    ]

    # ── 对每个 cost 值执行批量仿真（D-07: depth 参数控制 VOI 深度）──
    depth = args.depth
    n_repeats = args.n_repeats
    all_batch_results: list[list[dict]] = []

    # 尝试导入 tqdm 用于进度显示
    try:
        from tqdm import tqdm
        cost_iter = tqdm(costs, desc=f"depth={depth}")
    except ImportError:
        cost_iter = costs

    for cost in cost_iter:
        # 对每个 trial_config 重复 n_repeats 次
        # best_paths 需要对齐: 每个 config 重复 n_repeats 次
        results = simulate_voi_batch(
            trial_configs=trial_configs,
            explore_params=explore_params,
            geom=geom,
            model_spec=model_spec,
            cost_per_fixation=cost,
            stop_mode=args.stop_mode,
            dt_threshold=args.dt_threshold,
            max_steps=args.max_steps,
            n_repeats=n_repeats,
            seed=args.seed,
            depth=depth,
        )
        all_batch_results.append(results)

    # ── 计算 4 项输出指标 ──
    results_by_cost: dict[str, dict[str, Any]] = {}
    for cost, results in zip(costs, all_batch_results):
        # best_paths 按 trial_config × n_repeats 展开，对齐 results 列表
        expanded_best_paths = []
        for bp in best_paths_per_config:
            expanded_best_paths.extend([bp] * n_repeats)

        metrics = compute_sweep_metrics(results, expanded_best_paths)
        metrics["all_results"] = results  # 保留完整结果供后续分析
        results_by_cost[str(cost)] = metrics

    elapsed_seconds = time.perf_counter() - start_time

    # ── 构建输出结构（D-09）──
    output: dict[str, Any] = {
        "costs": costs,
        "depth": depth,
        "model_spec": model_spec,
        "results_by_cost": results_by_cost,
        "metadata": {
            "n_repeats": n_repeats,
            "max_steps": args.max_steps,
            "stop_mode": args.stop_mode,
            "seed": args.seed,
            "source_joblib": str(joblib_path.resolve()),
            "elapsed_seconds": elapsed_seconds,
        },
    }

    # ── 保存输出 ──
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 从 joblib 路径推导数据集名称
    dataset_name = joblib_path.stem.replace("_clean", "").replace("_merged", "")

    # 输出文件名格式: cost_sweep_depth{d}_{dataset}_{timestamp}.joblib
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"cost_sweep_depth{depth}_{dataset_name}_{timestamp}.joblib"
    output_path = output_dir / output_filename

    joblib.dump(output, output_path, compress=3)

    # ── 打印汇总 ──
    print(f"\n成本扫描完成 (depth={depth}, n_repeats={n_repeats})")
    print(f"耗时: {elapsed_seconds:.1f}s")
    print(f"输出: {output_path}")
    print(f"\n{'cost':>10s}  {'avg_steps':>10s}  {'accuracy':>10s}  {'avg_D_t':>10s}  {'resid_voi':>10s}")
    print("-" * 58)
    for cost in costs:
        m = results_by_cost[str(cost)]
        print(
            f"{cost:>10.3f}  {m['avg_steps']:>10.2f}  "
            f"{m['path_accuracy']:>10.3f}  {m['avg_D_t']:>10.3f}  "
            f"{m['residual_max_voi']:>10.4f}"
        )

    return output_path


# ═══════════════════════════════════════════════════════════════════════
# 5. CLI 参数解析
# ═══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="cost_per_fixation 参数扫描：对多种 cost × depth 组合批量运行 VOI agent 仿真",
    )
    parser.add_argument(
        "--joblib-path",
        type=str,
        required=True,
        help="拟合输出 joblib 文件路径，包含 explore_params 等",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/cost_sweep",
        help="输出目录，默认 outputs/cost_sweep",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=1,
        choices=(1, 2),
        help="VOI 深度，1=myopic，2=2-step 前瞻（D-07），默认 1",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=100,
        help="每试次配置重复次数（D-11），默认 100",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="最大探索步数，默认 20",
    )
    parser.add_argument(
        "--dt-threshold",
        type=float,
        default=1.5,
        help="D_t 停止阈值（当 stop_mode=dt 时），默认 1.5",
    )
    parser.add_argument(
        "--stop-mode",
        type=str,
        default="voi",
        choices=("voi", "dt"),
        help="停止模式 voi/dt，默认 voi",
    )
    parser.add_argument(
        "--reward-config",
        type=str,
        default="default",
        help="自定义 reward 配置（JSON 字符串或 'default'），默认 'default'",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="随机种子（D-11），默认 0",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="并行 worker 数（当前 VOI agent 为纯确定性，默认 1）",
    )
    return parser


def main() -> int:
    """脚本入口。"""
    parser = build_parser()
    args = parser.parse_args()
    output_path = run_cost_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
