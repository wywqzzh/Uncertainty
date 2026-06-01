# -*- coding: utf-8 -*-
"""Optimal agent 结果可视化工具。

本模块只消费 ``scripts/optimal_agent/run_optimal_agent.py`` 写出的 payload，
不重新运行 planner，也不改变任何模型行为。它提供两类图：

- 单 trial 诊断图：解释 agent 为什么看某些点、何时停止、最后为什么选某条路径；
- batch 汇总图：比较 optimal agent、no-look baseline 和 oracle 的整体表现。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from uncertainty.model.task import LEGAL_PATHS, NODE_COUNT, build_geometry


_NODE_IDS = np.arange(1, NODE_COUNT + 1, dtype=np.int64)
_PATH_LABELS = ["-".join(str(node) for node in path) for path in LEGAL_PATHS]
_PATH_COLORS = (
    "#1f77b4",
    "#4c78a8",
    "#f58518",
    "#e45756",
    "#54a24b",
    "#72b7b2",
    "#b279a2",
    "#9d755d",
)
_CHOSEN_COLOR = "#006d77"
_ORACLE_COLOR = "#2a9d8f"
_NO_LOOK_COLOR = "#8a8f98"
_FIXATION_COLOR = "#c1121f"


def load_optimal_agent_payload(path: str | Path) -> dict[str, Any]:
    """加载并校验 optimal agent payload。"""
    payload_path = Path(path)
    payload = joblib.load(payload_path)
    if not isinstance(payload, dict):
        raise TypeError(f"Optimal agent payload must be a dict, got {type(payload).__name__}.")
    if "results" not in payload or not isinstance(payload["results"], list):
        raise KeyError("Optimal agent payload must contain a list key 'results'.")
    if "metadata" not in payload or not isinstance(payload["metadata"], dict):
        raise KeyError("Optimal agent payload must contain a dict key 'metadata'.")
    return payload


def select_trial_result(
    payload: dict[str, Any],
    *,
    trial_id: int | None = None,
    repeat: int | None = None,
    index: int = 0,
) -> dict[str, Any]:
    """从 payload 中选择一个 trial 结果。

    如果传入 ``trial_id``，优先按 trial_id / repeat 筛选；否则使用列表索引。
    """
    results = _payload_results(payload)
    if trial_id is None:
        if index < 0 or index >= len(results):
            raise IndexError(f"index must be in [0, {len(results) - 1}], got {index}.")
        return results[index]

    matches = [result for result in results if int(result.get("trial_id", -1)) == int(trial_id)]
    if repeat is not None:
        matches = [result for result in matches if int(result.get("repeat", -1)) == int(repeat)]
    if not matches:
        suffix = "" if repeat is None else f" repeat={repeat}"
        raise ValueError(f"No optimal agent result found for trial_id={trial_id}{suffix}.")
    return matches[0]


def compute_batch_metrics(payload: dict[str, Any], geom: dict | None = None) -> dict[str, Any]:
    """计算 batch 级性能指标，供汇总图和脚本输出使用。"""
    results = _payload_results(payload)
    if geom is None:
        geom = build_geometry(l=float(payload.get("metadata", {}).get("l", 1.0)))
    legal_paths = _legal_paths_from_geom(geom)

    rows: list[dict[str, Any]] = []
    for result in results:
        node_rewards = _node_rewards(result)
        chosen_path = _path_tuple(result["chosen_path"])
        oracle_idx, oracle_path, oracle_reward = _oracle_path(node_rewards, legal_paths)
        no_look_idx = int(np.argmax(_array(result["mu_path_traj"], "mu_path_traj")[0]))
        no_look_path = legal_paths[no_look_idx]
        no_look_reward = _path_reward(node_rewards, no_look_path)
        reward = float(result["reward"])
        rows.append(
            {
                "trial_id": int(result.get("trial_id", len(rows))),
                "repeat": int(result.get("repeat", 0)),
                "n_fixations": int(len(result.get("fixation_seq", ()))),
                "forced_stop": bool(result.get("forced_stop", False)),
                "reward": reward,
                "utility": float(result["utility"]),
                "regret": float(oracle_reward - reward),
                "is_oracle": bool(chosen_path == oracle_path),
                "no_look_reward": float(no_look_reward),
                "no_look_is_oracle": bool(no_look_idx == oracle_idx),
            }
        )

    if not rows:
        raise ValueError("Optimal agent payload has no results.")

    reward = np.array([row["reward"] for row in rows], dtype=np.float64)
    utility = np.array([row["utility"] for row in rows], dtype=np.float64)
    regret = np.array([row["regret"] for row in rows], dtype=np.float64)
    no_look_reward = np.array([row["no_look_reward"] for row in rows], dtype=np.float64)
    n_fixations = np.array([row["n_fixations"] for row in rows], dtype=np.int64)
    forced_stop = np.array([row["forced_stop"] for row in rows], dtype=bool)
    is_oracle = np.array([row["is_oracle"] for row in rows], dtype=bool)
    no_look_is_oracle = np.array([row["no_look_is_oracle"] for row in rows], dtype=bool)

    return {
        "rows": rows,
        "n_results": len(rows),
        "accuracy": float(np.mean(is_oracle)),
        "no_look_accuracy": float(np.mean(no_look_is_oracle)),
        "oracle_accuracy": 1.0,
        "mean_reward": float(np.mean(reward)),
        "mean_no_look_reward": float(np.mean(no_look_reward)),
        "mean_utility": float(np.mean(utility)),
        "mean_regret": float(np.mean(regret)),
        "forced_stop_rate": float(np.mean(forced_stop)),
        "reward": reward,
        "utility": utility,
        "regret": regret,
        "no_look_reward": no_look_reward,
        "n_fixations": n_fixations,
        "forced_stop": forced_stop,
        "is_oracle": is_oracle,
        "no_look_is_oracle": no_look_is_oracle,
    }


def plot_optimal_trial_diagnostics(
    payload_or_result: dict[str, Any],
    output_path: str | Path,
    title: str = "Optimal Agent Trial Diagnostics",
    geom: dict | None = None,
) -> Path:
    """绘制单个 trial 的 optimal agent 诊断图。"""
    result = _coerce_result(payload_or_result)
    if geom is None:
        geom = build_geometry(l=1.0)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(15.0, 10.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=(1.15, 1.25, 1.0), height_ratios=(1.0, 1.0))

    _plot_task_graph(fig.add_subplot(gs[:, 0]), result, geom)
    _plot_action_values(fig.add_subplot(gs[0, 1]), result)
    _plot_node_uncertainty(fig.add_subplot(gs[1, 1]), result)
    _plot_path_belief(fig.add_subplot(gs[0, 2]), result, geom)
    _plot_terminal_paths(fig.add_subplot(gs[1, 2]), result, geom)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_optimal_batch_summary(
    payload: dict[str, Any],
    output_path: str | Path,
    title: str = "Optimal Agent Batch Summary",
    geom: dict | None = None,
) -> Path:
    """绘制 batch 级 optimal agent 性能汇总图。"""
    if geom is None:
        geom = build_geometry(l=float(payload.get("metadata", {}).get("l", 1.0)))
    metrics = compute_batch_metrics(payload, geom)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.5), constrained_layout=True)
    _plot_accuracy_bars(axes[0, 0], metrics)
    _plot_reward_boxplot(axes[0, 1], metrics)
    _plot_fixation_histogram(axes[1, 0], metrics)
    _plot_reward_gain_scatter(axes[1, 1], metrics)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _payload_results(payload: dict[str, Any]) -> list[dict[str, Any]]:
    results = payload.get("results")
    if not isinstance(results, list):
        raise KeyError("payload['results'] must be a list.")
    return results


def _coerce_result(payload_or_result: dict[str, Any]) -> dict[str, Any]:
    if "results" in payload_or_result:
        return select_trial_result(payload_or_result, index=0)
    return payload_or_result


def _array(result_value: Any, name: str) -> np.ndarray:
    arr = np.asarray(result_value, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain finite values.")
    return arr


def _node_rewards(result: dict[str, Any]) -> np.ndarray:
    rewards = _array(result["node_rewards"], "node_rewards")
    if rewards.shape != (NODE_COUNT,):
        raise ValueError(f"node_rewards must have shape ({NODE_COUNT},), got {rewards.shape}.")
    return rewards


def _legal_paths_from_geom(geom: dict) -> list[tuple[int, int, int]]:
    return [_path_tuple(path) for path in geom.get("legal_paths", LEGAL_PATHS)]


def _path_tuple(path: Any) -> tuple[int, int, int]:
    values = tuple(int(node) for node in path)
    if len(values) != 3:
        raise ValueError(f"path must contain 3 nodes, got {path!r}.")
    return values


def _path_reward(node_rewards: np.ndarray, path: tuple[int, int, int]) -> float:
    return float(sum(float(node_rewards[node - 1]) for node in path))


def _oracle_path(
    node_rewards: np.ndarray,
    legal_paths: list[tuple[int, int, int]],
) -> tuple[int, tuple[int, int, int], float]:
    values = np.array([_path_reward(node_rewards, path) for path in legal_paths], dtype=np.float64)
    idx = int(np.argmax(values))
    return idx, legal_paths[idx], float(values[idx])


def _no_look_path(result: dict[str, Any], legal_paths: list[tuple[int, int, int]]) -> tuple[int, tuple[int, int, int]]:
    mu_path = _array(result["mu_path_traj"], "mu_path_traj")
    idx = int(np.argmax(mu_path[0]))
    return idx, legal_paths[idx]


def _unique_task_edges(legal_paths: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    edges: list[tuple[int, int]] = []
    for path in legal_paths:
        for edge in ((0, path[0]), (path[0], path[1]), (path[1], path[2])):
            if edge not in edges:
                edges.append(edge)
    return edges


def _plot_task_graph(ax: plt.Axes, result: dict[str, Any], geom: dict) -> None:
    coords = np.asarray(geom["all_coords"], dtype=np.float64)
    legal_paths = _legal_paths_from_geom(geom)
    node_rewards = _node_rewards(result)
    chosen_path = _path_tuple(result["chosen_path"])
    _, oracle_path, _ = _oracle_path(node_rewards, legal_paths)
    _, no_look_path = _no_look_path(result, legal_paths)

    segments = [(coords[a], coords[b]) for a, b in _unique_task_edges(legal_paths)]
    ax.add_collection(LineCollection(segments, colors="#c8cdd3", linewidths=1.4, zorder=1))

    _draw_path(ax, coords, no_look_path, _NO_LOOK_COLOR, "--", 2.0, "no-look")
    _draw_path(ax, coords, oracle_path, _ORACLE_COLOR, ":", 3.0, "oracle")
    _draw_path(ax, coords, chosen_path, _CHOSEN_COLOR, "-", 3.0, "chosen")

    scatter = ax.scatter(
        coords[1:, 0],
        coords[1:, 1],
        c=node_rewards,
        cmap="viridis",
        s=230,
        edgecolors="#20252b",
        linewidths=0.9,
        zorder=4,
    )
    for node_id, (x, y) in enumerate(coords[1:], start=1):
        ax.text(x, y, str(node_id), ha="center", va="center", fontsize=8, color="white", zorder=5)

    ax.scatter([coords[0, 0]], [coords[0, 1]], s=80, color="#ffffff", edgecolors="#20252b", zorder=5)
    ax.text(coords[0, 0], coords[0, 1] - 0.13, "O", ha="center", va="top", fontsize=9, color="#20252b")

    fixation_seq = [int(node) for node in result.get("fixation_seq", ())]
    if fixation_seq:
        path_nodes = [0] + fixation_seq
        xy = coords[path_nodes]
        ax.plot(xy[:, 0], xy[:, 1], color=_FIXATION_COLOR, linewidth=2.0, alpha=0.8, zorder=6)
        ax.scatter(xy[1:, 0], xy[1:, 1], s=85, color=_FIXATION_COLOR, edgecolors="white", zorder=7)
        for order, node in enumerate(fixation_seq, start=1):
            x, y = coords[node]
            ax.text(x, y + 0.12, str(order), ha="center", va="bottom", fontsize=8, color=_FIXATION_COLOR)

    cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("true node reward", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False, fontsize=8)
    ax.set_title("Task Graph / Fixation Trajectory")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(0.16)


def _draw_path(
    ax: plt.Axes,
    coords: np.ndarray,
    path: tuple[int, int, int],
    color: str,
    linestyle: str,
    linewidth: float,
    label: str,
) -> None:
    nodes = [0, *path]
    xy = coords[nodes]
    ax.plot(xy[:, 0], xy[:, 1], color=color, linestyle=linestyle, linewidth=linewidth, label=label, zorder=3)


def _plot_action_values(ax: plt.Axes, result: dict[str, Any]) -> None:
    decisions = list(result.get("action_value_traj", ()))
    if not decisions:
        ax.text(0.5, 0.5, "No planning steps", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    q = np.vstack([np.asarray(decision["fixation_values"], dtype=np.float64) for decision in decisions])
    stop = np.array([float(decision["stop_value"]) for decision in decisions], dtype=np.float64)
    selected = [decision.get("fixation_node") for decision in decisions]

    image = ax.imshow(q.T, aspect="auto", origin="lower", cmap="magma")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="Q(fixate node)")
    ax.set_yticks(np.arange(NODE_COUNT))
    ax.set_yticklabels([str(node) for node in _NODE_IDS], fontsize=7)
    ax.set_xticks(np.arange(len(decisions)))
    ax.set_xticklabels([str(i) for i in range(len(decisions))], fontsize=8)
    ax.set_xlabel("planning step")
    ax.set_ylabel("candidate fixation")
    ax.set_title("Action Values")

    for step, node in enumerate(selected):
        if node is not None:
            ax.scatter([step], [int(node) - 1], s=45, facecolors="none", edgecolors="#00f5d4", linewidths=1.5)

    twin = ax.twinx()
    twin.plot(np.arange(len(stop)), stop, color="#4cc9f0", marker="o", linewidth=1.6, label="V_stop")
    twin.set_ylabel("V_stop", color="#4cc9f0")
    twin.tick_params(axis="y", labelcolor="#4cc9f0")


def _plot_node_uncertainty(ax: plt.Axes, result: dict[str, Any]) -> None:
    sigma = _array(result["sigma_traj"], "sigma_traj")
    image = ax.imshow(sigma.T, aspect="auto", origin="lower", cmap="cividis")
    plt.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="posterior sigma")
    ax.set_yticks(np.arange(NODE_COUNT))
    ax.set_yticklabels([str(node) for node in _NODE_IDS], fontsize=7)
    ax.set_xticks(np.arange(sigma.shape[0]))
    ax.set_xticklabels([str(i) for i in range(sigma.shape[0])], fontsize=8)
    ax.set_xlabel("belief state index")
    ax.set_ylabel("node")
    ax.set_title("Node Uncertainty Dynamics")


def _plot_path_belief(ax: plt.Axes, result: dict[str, Any], geom: dict) -> None:
    legal_paths = _legal_paths_from_geom(geom)
    node_rewards = _node_rewards(result)
    mu_path = _array(result["mu_path_traj"], "mu_path_traj")
    sigma_path = _array(result["sigma_path_traj"], "sigma_path_traj")
    chosen_path = _path_tuple(result["chosen_path"])
    _, oracle_path, _ = _oracle_path(node_rewards, legal_paths)
    _, no_look_path = _no_look_path(result, legal_paths)

    x = np.arange(mu_path.shape[0])
    for idx, label in enumerate(_PATH_LABELS):
        mu = mu_path[:, idx]
        sig = sigma_path[:, idx]
        color = _PATH_COLORS[idx % len(_PATH_COLORS)]
        linewidth = 2.2 if legal_paths[idx] in {chosen_path, oracle_path, no_look_path} else 1.1
        alpha = 0.95 if linewidth > 1.1 else 0.55
        ax.plot(x, mu, color=color, linewidth=linewidth, alpha=alpha, label=label)
        if legal_paths[idx] in {chosen_path, oracle_path}:
            ax.fill_between(x, mu - sig, mu + sig, color=color, alpha=0.08)

    ax.set_title("Path Belief Dynamics")
    ax.set_xlabel("belief state index")
    ax.set_ylabel("mu_path")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=6, ncol=2, frameon=False)


def _plot_terminal_paths(ax: plt.Axes, result: dict[str, Any], geom: dict) -> None:
    legal_paths = _legal_paths_from_geom(geom)
    node_rewards = _node_rewards(result)
    true_rewards = np.array([_path_reward(node_rewards, path) for path in legal_paths], dtype=np.float64)
    chosen_path = _path_tuple(result["chosen_path"])
    oracle_idx, oracle_path, oracle_reward = _oracle_path(node_rewards, legal_paths)
    no_look_idx, no_look_path = _no_look_path(result, legal_paths)
    chosen_idx = legal_paths.index(chosen_path)

    colors = ["#d8dee5"] * len(legal_paths)
    colors[no_look_idx] = _NO_LOOK_COLOR
    colors[oracle_idx] = _ORACLE_COLOR
    colors[chosen_idx] = _CHOSEN_COLOR

    x = np.arange(len(legal_paths))
    ax.bar(x, true_rewards, color=colors, edgecolor="#20252b", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(_PATH_LABELS, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("true path reward")
    ax.set_title("Terminal Choice")
    ax.grid(axis="y", alpha=0.25)

    reward = float(result["reward"])
    utility = float(result["utility"])
    regret = float(oracle_reward - reward)
    lines = [
        f"trial={int(result.get('trial_id', -1))} repeat={int(result.get('repeat', 0))}",
        f"chosen={_PATH_LABELS[chosen_idx]} reward={reward:.3g}",
        f"oracle={_PATH_LABELS[oracle_idx]} reward={oracle_reward:.3g}",
        f"no-look={_PATH_LABELS[no_look_idx]}",
        f"n_fix={len(result.get('fixation_seq', ()))}, regret={regret:.3g}, utility={utility:.3g}",
        f"forced_stop={bool(result.get('forced_stop', False))}",
    ]
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#c8cdd3", "alpha": 0.92},
    )


def _plot_accuracy_bars(ax: plt.Axes, metrics: dict[str, Any]) -> None:
    labels = ["no-look", "optimal", "oracle"]
    values = [metrics["no_look_accuracy"], metrics["accuracy"], metrics["oracle_accuracy"]]
    ax.bar(labels, values, color=[_NO_LOOK_COLOR, _CHOSEN_COLOR, _ORACLE_COLOR])
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("oracle-path accuracy")
    ax.set_title("Choice Accuracy")
    for idx, value in enumerate(values):
        ax.text(idx, value + 0.03, f"{value:.1%}", ha="center", va="bottom", fontsize=9)


def _plot_reward_boxplot(ax: plt.Axes, metrics: dict[str, Any]) -> None:
    data = [metrics["no_look_reward"], metrics["reward"], metrics["utility"], metrics["regret"]]
    labels = ["no-look\nreward", "optimal\nreward", "utility", "regret"]
    try:
        box = ax.boxplot(data, tick_labels=labels, patch_artist=True, showmeans=True)
    except TypeError:
        # Matplotlib < 3.9 使用 labels；新版本改名为 tick_labels。
        box = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
    colors = [_NO_LOOK_COLOR, _CHOSEN_COLOR, "#f4a261", "#e76f51"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set_title("Reward / Utility / Regret")
    ax.grid(axis="y", alpha=0.25)


def _plot_fixation_histogram(ax: plt.Axes, metrics: dict[str, Any]) -> None:
    n_fix = np.asarray(metrics["n_fixations"], dtype=np.int64)
    max_fix = int(np.max(n_fix)) if n_fix.size else 0
    bins = np.arange(-0.5, max_fix + 1.5, 1.0)
    ax.hist(n_fix, bins=bins, color=_FIXATION_COLOR, alpha=0.75, edgecolor="white")
    ax.set_xticks(np.arange(0, max_fix + 1))
    ax.set_xlabel("n_fixations")
    ax.set_ylabel("trial count")
    ax.set_title(f"Exploration Length / forced_stop={metrics['forced_stop_rate']:.1%}")
    ax.grid(axis="y", alpha=0.25)


def _plot_reward_gain_scatter(ax: plt.Axes, metrics: dict[str, Any]) -> None:
    x = np.asarray(metrics["no_look_reward"], dtype=np.float64)
    y = np.asarray(metrics["reward"], dtype=np.float64)
    n_fix = np.asarray(metrics["n_fixations"], dtype=np.float64)
    scatter = ax.scatter(x, y, c=n_fix, cmap="plasma", s=42, alpha=0.85, edgecolors="#20252b", linewidths=0.4)
    lim_min = float(min(np.min(x), np.min(y)))
    lim_max = float(max(np.max(x), np.max(y)))
    pad = max(1e-6, 0.05 * (lim_max - lim_min))
    ax.plot([lim_min - pad, lim_max + pad], [lim_min - pad, lim_max + pad], color="#8a8f98", linestyle="--")
    ax.set_xlim(lim_min - pad, lim_max + pad)
    ax.set_ylim(lim_min - pad, lim_max + pad)
    ax.set_xlabel("no-look reward")
    ax.set_ylabel("optimal agent reward")
    ax.set_title("Reward Gain vs No-Look")
    ax.grid(True, alpha=0.25)
    plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.02, label="n_fixations")


__all__ = [
    "compute_batch_metrics",
    "load_optimal_agent_payload",
    "plot_optimal_batch_summary",
    "plot_optimal_trial_diagnostics",
    "select_trial_result",
]
