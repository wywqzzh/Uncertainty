#!/usr/bin/env python
"""Select existing profile fits using mean NLL + lambda * gamma; no fitting."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

from scripts.descriptive.categorical.plot_gamma_profile import (
    build_tasks, load_data, read_result, replay_group,
)
from scripts.descriptive.categorical.plot_diagnostics import _nll, _save

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np

from uncertainty.categorical import parse_model_config
from uncertainty.task import make_geometry


def penalty_intervals(gammas: np.ndarray, mean_nll: np.ndarray) -> list[tuple]:
    """Intersect pairwise linear inequalities to get each candidate's interval.

    Returns (lower lambda, upper lambda, candidate index), with isolated ties
    omitted. At a switch both adjacent candidates have the same objective.
    """
    gammas = np.asarray(gammas, dtype=float)
    mean_nll = np.asarray(mean_nll, dtype=float)
    if (gammas.ndim != 1 or mean_nll.shape != gammas.shape or not len(gammas)
            or not np.all(np.isfinite(gammas)) or not np.all(np.isfinite(mean_nll))
            or np.any(gammas <= 0) or len(np.unique(gammas)) != len(gammas)):
        raise ValueError("Expected matching finite vectors and unique positive gamma values.")
    intervals = []
    for i, gamma in enumerate(gammas):
        lower, upper = 0., np.inf
        for j, other in enumerate(gammas):
            if i == j:
                continue
            crossing = (mean_nll[j] - mean_nll[i]) / (gamma - other)
            if gamma > other:
                upper = min(upper, crossing)
            else:
                lower = max(lower, crossing)
        if upper > lower:
            intervals.append((lower, upper, i))
    return sorted(intervals)


def plot_penalty(groups: list[dict], predictions: int, output: Path) -> None:
    gammas = np.array([g["gamma"] for g in groups])
    losses = np.array([g["nll"][0] for g in groups])
    mean_nll = losses / predictions
    top1 = np.array([g["top1"][0] for g in groups])
    top2 = np.array([g["top2"][0] for g in groups])
    intervals = penalty_intervals(gammas, mean_nll)
    switches = np.array([low for low, _, _ in intervals if low > 0])
    left = switches.min() / 10 if len(switches) else 1e-6
    right = switches.max() * 10 if len(switches) else 1.
    weights = np.unique(np.concatenate((np.geomspace(left, right, 1600), switches)))
    selected = np.argmin(mean_nll[:, None] + gammas[:, None] * weights, axis=0)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    fig.suptitle("Gamma penalty sensitivity: mean NLL + lambda * gamma\n"
                 f"Xixi_mask_8_mask-20 | {predictions:,} predictions | best of 100 seeds per gamma")
    blue, orange = "#315B8A", "#B35C2E"
    ax = axes[0, 0]
    ax.step(weights, gammas[selected], where="post", color=blue)
    ax.set(yscale="log", ylabel="Selected gamma", title="Choice among 9 existing gamma candidates")
    ax.set_yticks(gammas)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax = axes[0, 1]
    ax.step(weights, (mean_nll - mean_nll.min())[selected], where="post", color=blue)
    ax.set(ylabel="Unpenalized mean NLL increase (nats)",
           title="Likelihood cost relative to gamma=100")
    ax = axes[1, 0]
    ax.step(weights, top1[selected], where="post", color=blue, label="Top-1")
    ax.step(weights, top2[selected], where="post", color=orange, ls="--", label="Top-2")
    ax.set(ylabel="Accuracy of the selected minimum-NLL seed", title="In-sample prediction accuracy", ylim=(0, .8))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set(xscale="log", xlabel="Penalty strength lambda (log scale)", xlim=(left, right))
        for switch in switches:
            ax.axvline(switch, color="#999999", lw=.5, alpha=.4)
        ax.grid(axis="y", alpha=.15)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("Exact selection intervals on the existing grid")
    rows = []
    print("lambda_lower lambda_upper gamma best_seed NLL mean_NLL_increase top1 top2")
    for lower, upper, index in intervals:
        gamma = gammas[index]
        seed = groups[index]["selected"][0]["fit_seed"]
        rows.append([f"{lower:.3g}", f"{upper:.3g}", f"{gamma:g}",
                     f"{top1[index]:.2%}", f"{top2[index]:.2%}"])
        print(f"{lower:.10g} {upper:.10g} {gamma:g} {seed} {losses[index]:.8f} "
              f"{mean_nll[index] - mean_nll.min():.8f} {top1[index]:.6%} {top2[index]:.6%}")
    table = ax.table(cellText=rows, colLabels=["Lambda from", "Lambda to", "Gamma", "Top-1", "Top-2"],
                     cellLoc="center", loc="center", bbox=[0, .18, 1, .72])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        if row == 0:
            cell.set_facecolor("#E8EDF2")
    note = ("Only existing fixed-gamma fits are compared; this is not continuous penalized refitting. "
            "At interval boundaries both candidates tie.\n"
            "Lambda=0 selects gamma=100. Accuracy is replayed from the minimum-NLL seed, not a seed mean. "
            "For total-NLL penalties, multiply lambda by the prediction count.")
    _save(fig, output / "gamma_penalty_sensitivity.png", note)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "exploration/categorical_gamma_profile")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args(argv)
    gammas = [.2, 1., 3., 5., 10., 20., 40., 70., 100.]
    name = "Xixi_mask_8_mask-20"
    first_directory = args.results_dir / "data/gamma-0.2" / name
    files = sorted(first_directory.glob("*.joblib"))
    if len(files) != 100:
        raise ValueError(f"Expected 100 paired seeds in {first_directory}.")
    configuration = joblib.load(files[0])["config"]
    seeds = sorted(int(path.stem.rsplit("_seed-", 1)[1]) for path in files)
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    data_path = args.data_dir / f"{name}.joblib"
    data = load_data(data_path, geometry, model)
    tasks = build_tasks(configuration, gammas, seeds, data_path, args.results_dir)
    grouped = {gamma: [] for gamma in gammas}
    for task in tasks:
        payload = read_result(task, data, model)
        grouped[task[3]["fit"]["parameters"]["gamma"]["fixed"]].append(payload)
    groups = []
    for gamma, results in grouped.items():
        best = min(results, key=lambda r: (_nll(r), r["fit_seed"]))
        groups.append(replay_group([best], data, geometry, model))
        print(f"Replayed gamma={gamma:g}, seed={best['fit_seed']}", flush=True)
    plot_penalty(groups, int(data.lengths.sum()), args.results_dir / "figs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
