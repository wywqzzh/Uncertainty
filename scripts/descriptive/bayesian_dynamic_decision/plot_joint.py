#!/usr/bin/env python
"""Compare the old DDM stop baseline with two joint-commitment modes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, JOINT_SCHEMA, load_dataset, load_result, make_tensors,
)
from scripts.descriptive.bayesian_dynamic_decision.fit_joint import DATASET, predictive_score
from uncertainty.bayesian_dynamic_decision import load_fitted_model


LABELS = ("Old DDM", "State", "Increment")
COLORS = ("#777777", "#326a9c", "#d07835")


def correlation_after_time(x: np.ndarray, y: np.ndarray, time: np.ndarray) -> float:
    design = np.column_stack((np.ones_like(time), time))
    x_residual = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    y_residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.corrcoef(x_residual, y_residual)[0, 1])


def plot_thresholds(root: Path, output: Path):
    table = pd.read_csv(root / "summary" / "threshold_search.csv")
    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for mode, color in (("state", COLORS[1]), ("increment", COLORS[2])):
        rows = table.loc[table["mode"] == mode].sort_values("threshold")
        axis.plot(rows.threshold, rows.validation_score, "o-", color=color, label=mode.capitalize())
        winner = rows.loc[rows.validation_score.idxmin()]
        axis.scatter([winner.threshold], [winner.validation_score], s=100,
                     facecolors="none", edgecolors=color, linewidths=2)
    axis.set(xlabel="Aspiration threshold", ylabel="Validation predictive loss",
             title="Threshold search")
    axis.legend(frameon=False)
    figure.savefig(output / "0_threshold_search.png", dpi=180)
    plt.close(figure)


def fit_path(root: Path, label: str, seed: int, baseline_dir: Path) -> Path:
    directory = baseline_dir if label == "Old DDM" else root / label.lower()
    return directory / "data" / DATASET / f"{DATASET}_seed-{seed}.joblib"


def simulation_path(root: Path, label: str, simulation_seed: int, policy: str) -> Path:
    name = f"{policy}_maxfix-30_seed-{simulation_seed}"
    directory = "baseline" if label == "Old DDM" else label.lower()
    return root / directory / "simulations" / name / "data" / DATASET / f"{DATASET}.joblib"


def plot_accuracy(results: dict, output: Path):
    keys = ("fixation_top1", "terminal_stop_top1", "choice_top1")
    names = ("Fixation top1", "Terminal stop top1", "Choice top1")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.arange(3)
    for index, label in enumerate(LABELS):
        metrics = results[label]["test"]
        axes[0].bar(x + (index - 1) * .24, [metrics[key] for key in keys],
                    width=.23, color=COLORS[index], label=label)
    axes[0].set_xticks(x, names)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False)
    for index, label in enumerate(LABELS):
        result = results[label]
        axes[1].bar(index, predictive_score(result["test"], result["train_mean_length"]),
                    color=COLORS[index])
    axes[1].set_xticks(x, LABELS)
    axes[1].set_ylabel("Comparable test predictive loss")
    figure.savefig(output / "1_test_prediction.png", dpi=180)
    plt.close(figure)


def plot_mode(result: dict, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    history = result["history"]
    axes[0].plot([row["epoch"] for row in history],
                 [row["validation_score"] for row in history], color="#326a9c")
    axes[0].axvline(result["best_epoch"], color="black", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Epoch", ylabel="Validation predictive loss")
    for axis, key, labels in ((axes[1], "stop_confusion", ("Continue", "Stop")),
                               (axes[2], "choice_confusion", tuple(str(n) for n in range(1, 9)))):
        counts = result["test"][key]
        fractions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        axis.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        axis.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
                 xticklabels=labels, yticklabels=labels,
                 xlabel="Predicted", ylabel="Actual", title=key.replace("_", " ").title())
    figure.suptitle(f"{result['model']}: theta={result['config']['model']['threshold']}")
    figure.savefig(output / "prediction_diagnostics.png", dpi=180)
    plt.close(figure)


def plot_counts(root: Path, simulation_seed: int, policy: str, output: Path):
    real = joblib.load(DATASET_PATHS[DATASET])
    real = real.loc[real.choice_valid]
    real_count = real.fixation_seq.map(len).to_numpy()
    bins = np.arange(32) - .5
    figure, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    axis.hist(real_count, bins=bins, density=True, histtype="step", linewidth=2.4,
              color="black", label=f"Real (mean={real_count.mean():.2f})")
    rows = [{"model": "Real", "mean": real_count.mean(),
             "tail_ge_15": (real_count >= 15).mean(),
             "total_variation": 0., "cap_rate": np.nan}]
    for label, color in zip(LABELS, COLORS):
        path = simulation_path(root, label, simulation_seed, policy)
        simulated = joblib.load(path)
        counts = simulated.fixation_seq.map(len).to_numpy()
        frequencies = np.bincount(counts, minlength=31)[:31] / len(counts)
        real_frequencies = np.bincount(real_count, minlength=31)[:31] / len(real_count)
        status = pd.read_csv(path.with_name(f"{DATASET}_stop_status.csv"))
        capped = float((status.stop_reason == "max_fixations").mean())
        axis.step(np.arange(31), frequencies, where="mid", color=color, linewidth=1.9,
                  label=f"{label} (mean={counts.mean():.2f}, cap={capped:.1%})")
        rows.append({"model": label, "mean": counts.mean(), "tail_ge_15": (counts >= 15).mean(),
                     "total_variation": .5 * np.abs(frequencies - real_frequencies).sum(),
                     "cap_rate": capped})
    axis.set(xlim=(-.5, 24.5), xlabel="Fixation count", ylabel="Probability",
             title="Closed-loop fixation count distribution")
    axis.legend(frameon=False)
    figure.savefig(output / f"2_{policy}_fixation_count_distribution.png", dpi=180)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(output / f"simulation_metrics_{policy}.csv", index=False)


def evidence_diagnostics(root: Path, seed: int, device: str, output: Path):
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), sharex="col", layout="constrained")
    mechanism_figure, mechanism_axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    summary = []
    for row, mode in enumerate(("state", "increment")):
        path = fit_path(root, mode.capitalize(), seed, root)
        model, geometry, result = load_fitted_model(path, device=device)
        prepared = load_dataset(DATASET, result["config"])
        tensors = make_tensors(prepared, result["config"], device)["test"]
        lengths = tensors.lengths.cpu().numpy()
        targets = np.quantile(lengths, [.1, .5, .9])
        indices = [int(np.argmin(np.abs(lengths - target))) for target in targets]
        all_evidence = []
        all_acceptance = []
        all_hazards = []
        all_times = []
        with torch.no_grad():
            for column, index in enumerate(indices):
                batch = tensors.select(slice(index, index + 1))
                _, stop, _, beliefs = model(batch.value_indices, batch.fixations, batch.lengths)
                evidence = model.evidence_sequence(beliefs, batch.fixations, batch.lengths)[0]
                count = int(batch.lengths[0])
                axis = axes[row, column]
                axis.plot(np.arange(count + 1), evidence[:count + 1].cpu().numpy(), linewidth=1.2)
                axis.axhline(1., color="black", linestyle="--", linewidth=1)
                axis.axvline(count, color="black", linewidth=1, alpha=.5)
                axis.set(title=f"{mode.capitalize()}, real count={count}", xlabel="Fixation state",
                         ylabel="Path evidence")
            for start in range(0, len(lengths), 128):
                batch = tensors.select(slice(start, start + 128))
                _, stop, _, beliefs = model(batch.value_indices, batch.fixations, batch.lengths)
                evidence = model.evidence_sequence(beliefs, batch.fixations, batch.lengths)
                acceptance = model.acceptability(beliefs)
                active = torch.arange(evidence.shape[1], device=evidence.device)[None, :] <= batch.lengths[:, None]
                all_evidence.append(evidence[active].cpu().numpy())
                all_acceptance.append(acceptance[active].cpu().numpy())
                all_hazards.append(stop.softmax(-1)[..., 1][active].cpu().numpy())
                times = torch.arange(evidence.shape[1], device=evidence.device)[None, :].expand_as(active)
                all_times.append(times[active].cpu().numpy())
        scores = np.concatenate(all_evidence)
        acceptance = np.concatenate(all_acceptance)
        hazard = np.concatenate(all_hazards)
        time = np.concatenate(all_times)
        common = scores.mean(axis=1)
        centered_best = scores.max(axis=1) - common
        max_acceptance = acceptance.max(axis=1)
        selected = np.linspace(0, len(hazard) - 1, min(4000, len(hazard)), dtype=int)
        mechanism_axes[row, 0].scatter(max_acceptance[selected], hazard[selected],
                                       c=time[selected], cmap="viridis", vmin=0, vmax=21,
                                       s=4, alpha=.3)
        mechanism_axes[row, 0].set(xlabel="Highest path acceptability", ylabel="Stop probability",
                                   title=f"{mode.capitalize()}: acceptance")
        scatter = mechanism_axes[row, 1].scatter(common[selected], hazard[selected],
                                                 c=time[selected], cmap="viridis", vmin=0, vmax=21,
                                                 s=4, alpha=.3)
        mechanism_axes[row, 1].set(xlabel="Mean path evidence", ylabel="Stop probability",
                                   title=f"{mode.capitalize()}: common evidence")
        summary.append({
            "mode": mode,
            "max_acceptability_mean": max_acceptance.mean(),
            "max_acceptability_std": max_acceptance.std(),
            "max_acceptability_above_0p9": (max_acceptance > .9).mean(),
            "corr_hazard_max_acceptability": np.corrcoef(hazard, max_acceptance)[0, 1],
            "corr_hazard_acceptability_given_time": correlation_after_time(hazard, max_acceptance, time),
            "corr_hazard_fixation_count": np.corrcoef(hazard, time)[0, 1],
            "corr_hazard_common_evidence": np.corrcoef(hazard, common)[0, 1],
            "corr_hazard_centered_best": np.corrcoef(hazard, centered_best)[0, 1],
        })
    figure.suptitle("Path evidence along held-out fixation sequences")
    figure.legend([f"Path {index}" for index in range(1, 9)],
                  loc="lower center", bbox_to_anchor=(.5, -.04), ncol=8, frameon=False)
    figure.savefig(output / "3_path_evidence_examples.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    mechanism_figure.suptitle("Stop probability on held-out fixation sequences")
    mechanism_figure.colorbar(scatter, ax=mechanism_axes, label="Fixation count")
    mechanism_figure.savefig(output / "4_stop_mechanism.png", dpi=180)
    plt.close(mechanism_figure)
    pd.DataFrame(summary).to_csv(output / "evidence_diagnostics.csv", index=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_joint")
    parser.add_argument("--baseline-dir", type=Path,
                        default=ROOT / "exploration" / "bayesian_dynamic_decision_mlp_xixi00625_terminal_sweep" / "lambda_0")
    parser.add_argument("--fit-seed", type=int, default=1234)
    parser.add_argument("--simulation-seed", type=int, default=20260926)
    parser.add_argument("--policy", choices=("stochastic", "deterministic"), default="stochastic")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    root = args.result_dir
    baseline = joblib.load(fit_path(root, "Old DDM", args.fit_seed, args.baseline_dir))
    results = {"Old DDM": baseline}
    for mode in ("state", "increment"):
        results[mode.capitalize()] = load_result(fit_path(root, mode.capitalize(), args.fit_seed,
                                                          args.baseline_dir), JOINT_SCHEMA)
        if results[mode.capitalize()]["split"] != baseline["split"]:
            raise ValueError("Baseline and joint models use different session splits.")
        plot_mode(results[mode.capitalize()], root / mode / "figs" / DATASET)
    output = root / "figs"
    output.mkdir(parents=True, exist_ok=True)
    plot_thresholds(root, output)
    plot_accuracy(results, output)
    plot_counts(root, args.simulation_seed, args.policy, output)
    evidence_diagnostics(root, args.fit_seed, args.device, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
