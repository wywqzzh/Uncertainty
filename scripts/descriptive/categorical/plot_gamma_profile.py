#!/usr/bin/env python
"""Analyze completed fixed-gamma fits on Xixi_mask_8_mask-20; never fit data."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

# This import sets Numba/BLAS/OpenMP thread limits before numerical imports.
from scripts.descriptive.categorical.fit_gamma_profile import build_tasks, load_data, read_result

import joblib
import numpy as np

from scripts.descriptive.categorical.plot_diagnostics import (
    _flat_params, _nll, _params, _save, _select_first_basin,
)
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from uncertainty.categorical import observation_accuracy, parse_model_config, run_model
from uncertainty.task import make_geometry


def replay_group(results: list[dict], data, geometry, model) -> dict:
    """Replay selected seeds once; retain summaries and best-fit decision entropy."""
    ordered = sorted(results, key=lambda r: (_nll(r), r["fit_seed"]))
    selected = _select_first_basin(ordered)
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    targets = data.fixations[active] - 1
    state_masks = [np.ones(data.trial_count, dtype=bool)] * 2 + [
        data.lengths > step for step in range(data.max_fixations)
    ]
    raw_distances = geometry.distances.ravel()
    _, indices = np.unique(np.round(raw_distances, 12), return_index=True)
    distances = raw_distances[indices].copy()
    distances[-1] = geometry.distances.max()
    curves, entropy, top1, top2, step1, step2, parameters = [], [], [], [], [], [], []
    best_entropy = None
    for index, payload in enumerate(selected):
        params = _params(payload)
        run = run_model(data, geometry, model, params)
        if (abs(run.score.exploration_nll - _nll(payload)) >= 1e-8
                or run.score.prediction_count != len(targets)):
            raise ValueError(f"Replay differs from saved result: seed={payload['fit_seed']}")
        probabilities = run.fixation_probabilities[active]
        ranking = np.argsort(-probabilities, axis=1, kind="stable")
        correct1 = ranking[:, 0] == targets
        correct2 = np.any(ranking[:, :2] == targets[:, None], axis=1)
        top1.append(correct1.mean())
        top2.append(correct2.mean())
        # Preserve actual fixation numbering despite flattened trial-major rows.
        steps = np.broadcast_to(np.arange(data.max_fixations), active.shape)[active]
        step1.append([correct1[steps == t].mean() for t in range(data.max_fixations)])
        step2.append([correct2[steps == t].mean() for t in range(data.max_fixations)])
        entropy.append([run.uncertainty_trajectory[mask, t].mean(axis=0)
                        for t, mask in enumerate(state_masks)])
        curves.append(observation_accuracy(distances, geometry.distances.max(),
                                           params.q_near, params.a_far, params.gamma))
        parameters.append(_flat_params(payload))
        if index == 0:
            # The state immediately before each actual fixation, all 14 nodes.
            best_entropy = run.uncertainty_trajectory[:, 1:-1][active].copy()
        del run
    return {
        "ordered": ordered, "selected": selected, "gamma": _params(ordered[0]).gamma,
        "nll": np.array([_nll(r) for r in selected]), "parameters": parameters,
        "top1": np.array(top1), "top2": np.array(top2),
        "step1": np.array(step1), "step2": np.array(step2),
        "entropy": np.array(entropy), "curves": np.array(curves),
        "distances": distances, "best_entropy": best_entropy,
    }


def plot_profile(groups: list[dict], data, output: Path) -> None:
    """Write five figures; no summary tables or replay arrays are persisted."""
    gammas = np.array([g["gamma"] for g in groups])
    best = np.array([g["nll"][0] for g in groups])
    colors = plt.get_cmap("cividis")(np.linspace(.05, .85, len(groups)))
    styles = ["-", "--", "-.", ":"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    context = f"Xixi_mask_8_mask-20 | {data.trial_count:,} trials | {int(data.lengths.sum()):,} predictions"
    note = ("In-sample teacher forcing. Bands/errors: +/-1 population SD across first-basin seeds, not confidence intervals. "
            "Best-fit lines use the lowest NLL seed at each gamma.")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    fig.suptitle("Gamma profile and prediction\n" + context)
    ax = axes[0, 0]
    ax.plot(gammas, best - best.min(), "o-", color="#315B8A", label="Minimum NLL (profile)")
    ax.plot(gammas, [g["nll"].mean() - best.min() for g in groups], "s--",
            color="#926445", label="Selected-seed mean (not profile)")
    ax.set(xlabel="Fixed gamma", ylabel="NLL - lowest profile NLL", title=f"Lowest NLL = {best.min():,.4f}")
    ax.legend(fontsize=8)
    for ax, key, title in [(axes[0, 1], "top1", "Top-1 accuracy"), (axes[1, 0], "top2", "Top-2 accuracy")]:
        ax.errorbar(gammas, [g[key].mean() for g in groups],
                    yerr=[g[key].std() if len(g[key]) > 1 else np.nan for g in groups],
                    fmt="o-", capsize=3, color="#315B8A", label="Selected mean +/- SD")
        ax.plot(gammas, [g[key][0] for g in groups], "x--", color="#926445", label="Minimum-NLL seed")
        ax.set(title=title, xlabel="Fixed gamma", ylabel="Accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    positions = np.arange(len(groups))
    counts = [len(g["selected"]) for g in groups]
    ax.bar(positions, counts, color="#315B8A")
    for position, count, group in zip(positions, counts, groups):
        ax.text(position, count, f"{count}/{len(group['ordered'])}", ha="center", va="bottom", fontsize=8)
    ax.set(xticks=positions, xticklabels=[f"{g:g}" for g in gammas],
           xlabel="Fixed gamma", ylabel="Selected seeds", title="First significant NLL jump selection",
           ylim=(0, max(counts) * 1.18))
    _save(fig, output / "profile_summary.png", note)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    fig.suptitle("Optimization stability at fixed gamma\n" + context)
    for group, color, index in zip(groups, colors, range(len(groups))):
        losses = np.array([_nll(r) for r in group["ordered"]])
        sequence = [_nll(r) for r in sorted(group["ordered"], key=lambda r: r["fit_seed"])]
        rank = np.arange(1, len(losses) + 1)
        axes[0].plot(rank, losses - losses.min(), color=color, ls=styles[index % 4], label=f"gamma={group['gamma']:g}")
        count = len(group["selected"])
        axes[0].scatter([count], [losses[count - 1] - losses.min()], color=color, s=22)
        axes[1].plot(rank, np.minimum.accumulate(sequence) - losses.min(), color=color, ls=styles[index % 4],
                     marker="o" if len(rank) == 1 else None)
        near_best = int(np.sum(losses <= losses.min() + 1))
        print(f"gamma={group['gamma']:g}: selected={count}/{len(losses)}, "
              f"within 1 NLL={near_best}, first-half improvement="
              f"{min(sequence[:max(1, len(sequence)//2)]) - losses.min():.6f}", flush=True)
    axes[0].set(title="Sorted NLL; dots mark selected-basin end", xlabel="NLL rank", ylabel="NLL - gamma-specific best")
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set(title="Best NLL after first k seeds (seed-number order)", xlabel="Number of seeds", ylabel="Running best - final best")
    _save(fig, output / "optimization_diagnostics.png", "Finite results are not proof of convergence. NLL differences use raw nats.")

    names = list(groups[0]["parameters"][0])
    rows = (len(names) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 3), layout="constrained", squeeze=False)
    fig.suptitle("Parameter profiles: reoptimized at each fixed gamma\n" + context)
    for ax, name in zip(axes.flat, names):
        values = [np.array([p[name] for p in g["parameters"]]) for g in groups]
        ax.errorbar(gammas, [v.mean() for v in values],
                    yerr=[v.std() if len(v) > 1 else np.nan for v in values], fmt="o-", capsize=3, color="#315B8A")
        ax.plot(gammas, [v[0] for v in values], "x--", color="#926445")
        ax.set(title=name + (" (fixed)" if name == "gamma" else ""), xlabel="Fixed gamma")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    _save(fig, output / "parameter_profiles.png", note)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    fig.suptitle("Observation, entropy and fixation predictions\n" + context)
    state_count = groups[0]["entropy"].shape[1]
    state_labels = ["Prior", "Center"] + [f"F{i}" for i in range(1, state_count - 1)]
    for group, color, index in zip(groups, colors, range(len(groups))):
        series = [(axes[0, 0], group["distances"], group["curves"]),
                  (axes[0, 1], np.arange(state_count), group["entropy"].mean(axis=2)),
                  (axes[1, 0], np.arange(1, data.max_fixations + 1), group["step1"]),
                  (axes[1, 1], np.arange(1, data.max_fixations + 1), group["step2"])]
        for ax, x, values in series:
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(x, mean, color=color, ls=styles[index % 4], label=f"gamma={group['gamma']:g}")
            if len(values) > 1:
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=.08)
        axes[0, 0].scatter(group["distances"], group["curves"].mean(axis=0), s=9, color=color)
    axes[0, 0].set(title="Correct-observation probability at task distances", xlabel="Distance d", ylabel="Probability", ylim=(0, 1.02))
    axes[0, 0].legend(ncol=3, fontsize=8)
    axes[0, 1].set(title="Mean node entropy: trial mean, then seed mean", xlabel="Belief state", ylabel="Entropy / log(6)", ylim=(0, 1.02))
    axes[0, 1].set_xticks(np.arange(state_count), state_labels, rotation=60, fontsize=8)
    for ax, title in [(axes[1, 0], "Top-1 by actual fixation"), (axes[1, 1], "Top-2 by actual fixation")]:
        ax.set(title=title, xlabel="Actual fixation number", ylabel="Accuracy", ylim=(0, 1.02))
        ax.set_xticks(np.arange(1, data.max_fixations + 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    support = [data.trial_count] * 2 + [int((data.lengths > t).sum()) for t in range(data.max_fixations)]
    _save(fig, output / "belief_distance_profiles.png", note + "\nState trial counts (Prior, Center, F1, ...): " + str(support))

    best_states = np.array([g["best_entropy"].ravel() for g in groups])
    rmse = np.array([[np.sqrt(np.mean((a - b) ** 2)) for b in best_states] for a in best_states])
    centered = best_states - best_states.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    denominator = norms[:, None] * norms[None, :]
    correlation = np.divide(centered @ centered.T, denominator,
                            out=np.full_like(rmse, np.nan), where=denominator > 0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    fig.suptitle("Best-fit entropy agreement across gamma\n" + context)
    for ax, matrix, title, limits in [(axes[0], rmse, "Absolute entropy RMSE", (0, max(float(rmse.max()), 1e-12))),
                                     (axes[1], correlation, "Pearson correlation", (-1, 1))]:
        artist = ax.imshow(matrix, vmin=limits[0], vmax=limits[1], cmap="cividis")
        labels = [f"{g:g}" for g in gammas]
        ax.set(title=title, xlabel="Fixed gamma", ylabel="Fixed gamma", xticks=positions, yticks=positions,
               xticklabels=labels, yticklabels=labels)
        fig.colorbar(artist, ax=ax, shrink=.8)
        for i, j in np.ndindex(matrix.shape):
            normalized = (matrix[i, j] - limits[0]) / (limits[1] - limits[0])
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if normalized < .5 else "black")
    _save(fig, output / "entropy_agreement.png",
          "Aligned pre-fixation states, all 14 nodes; decisions weighted equally. High correlation alone does not imply equal entropy levels.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "exploration/categorical_gamma_profile")
    parser.add_argument("--gammas", nargs="+", type=float, default=[.2, 1, 3, 5, 10, 20, 40, 70, 100],
                        help="Gamma values to compare; defaults match fit_gamma_profile.py")
    parser.add_argument("--n-seeds", type=int, default=100, help="Required number of saved seeds per gamma")
    parser.add_argument("--dry-run", action="store_true", help="Check completeness and metadata without replay or plotting")
    args = parser.parse_args(argv)
    if args.n_seeds < 1:
        parser.error("n-seeds must be positive")
    gammas = args.gammas
    if any(not np.isfinite(g) or g <= 0 for g in gammas) or len(set(gammas)) != len(gammas):
        parser.error("gammas must be unique, finite and positive")
    gammas = sorted(gammas)
    if len({f"{g:g}" for g in gammas}) != len(gammas):
        parser.error("gamma directory names collide; use distinct gamma values")
    name = "Xixi_mask_8_mask-20"
    directories = [args.results_dir / "data" / f"gamma-{g:g}" / name for g in gammas]
    for directory in directories:
        count = len(list(directory.glob("*.joblib")))
        if count != args.n_seeds:
            raise ValueError(f"Incomplete profile: {directory} has {count}/{args.n_seeds} fits; missing or extra results.")
    files = sorted(directories[0].glob("*.joblib"))
    first = joblib.load(files[0])
    configuration = first["config"]
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    data_path = args.data_dir / f"{name}.joblib"
    data = load_data(data_path, geometry, model)
    seed_start = min(int(path.stem.rsplit("_seed-", 1)[1]) for path in files)
    seeds = list(range(seed_start, seed_start + args.n_seeds))
    tasks = build_tasks(configuration, gammas, seeds, data_path, args.results_dir)
    grouped = {gamma: [] for gamma in gammas}
    for task in tasks:
        if not task[1].exists():
            raise ValueError(f"Profile requires paired consecutive seeds; missing {task[1]}.")
        payload = read_result(task, data, model)
        grouped[task[3]["fit"]["parameters"]["gamma"]["fixed"]].append(payload)
    print(f"Validated {len(tasks)}/{len(tasks)} matching fit files", flush=True)
    if args.dry_run:
        return 0
    metrics = []
    for gamma, results in grouped.items():
        group = replay_group(results, data, geometry, model)
        metrics.append(group)
        print(f"gamma={gamma:g}: selected={len(group['selected'])}/{len(results)}, "
              f"best NLL={group['nll'][0]:.6f}, top1={group['top1'].mean():.4%}, "
              f"top2={group['top2'].mean():.4%}", flush=True)
    plot_profile(metrics, data, args.results_dir / "figs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
