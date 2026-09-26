#!/usr/bin/env python
"""Visual diagnostics for DDM-stop evidence and terminal-state separation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset, make_tensors, restore_model


RUNS = {
    "lambda0": ROOT / "exploration" / "bayesian_dynamic_decision_mlp_survival_temperature",
    "lambda0.5": ROOT / "exploration" / "bayesian_dynamic_decision_mlp_survival_temperature_terminal_0p5",
}
COLORS = {"lambda0": "#1f77b4", "lambda0.5": "#d62728"}


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def load_result(result_dir: Path, dataset: str) -> dict:
    return joblib.load(result_dir / "data" / dataset / f"{dataset}_seed-1234.joblib")


@torch.no_grad()
def stop_arrays(result: dict, device: str, subset: str) -> dict:
    prepared = load_dataset(result["dataset"], result["config"])
    tensors = make_tensors(prepared, result["config"], device)[subset]
    model = restore_model(result, device)
    _, stop_logits, _, beliefs = model(tensors.value_indices, tensors.fixations, tensors.lengths)
    logits = (stop_logits[..., 1] - stop_logits[..., 0]).detach().cpu().numpy()
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    lengths = tensors.lengths.detach().cpu().numpy()
    states = np.arange(logits.shape[1])[None, :]
    continue_mask = states < lengths[:, None]
    terminal_mask = states == lengths[:, None]
    temperature = float(model.stop_temperature.detach().cpu())
    boundary = float(model.stop_boundary.detach().cpu())
    evidence = logits * temperature + boundary
    return {
        "dataset": result["dataset"],
        "sessions": prepared["subsets"][subset]["sessions"],
        "trials": prepared["subsets"][subset]["trials"],
        "fixations": tensors.fixations.detach().cpu().numpy(),
        "lengths": lengths,
        "logits": logits,
        "probabilities": probabilities,
        "evidence": evidence,
        "beliefs": beliefs.detach().cpu().numpy(),
        "continue_mask": continue_mask,
        "terminal_mask": terminal_mask,
        "temperature": temperature,
        "boundary": boundary,
    }


def auc_score(negative: np.ndarray, positive: np.ndarray) -> float:
    values = np.concatenate([negative, positive])
    ranks = pd.Series(values).rank(method="average").to_numpy()
    n0 = len(negative)
    n1 = len(positive)
    rank_sum_positive = ranks[n0:].sum()
    return float((rank_sum_positive - n1 * (n1 + 1) / 2) / (n0 * n1))


def diagnostic_summary(label: str, arrays: dict) -> dict:
    z_continue = arrays["logits"][arrays["continue_mask"]]
    z_terminal = arrays["logits"][arrays["terminal_mask"]]
    terminal_hit = z_terminal > 0
    return {
        "run": label,
        "trial_count": int(len(arrays["lengths"])),
        "continue_count": int(arrays["continue_mask"].sum()),
        "terminal_count": int(arrays["terminal_mask"].sum()),
        "continue_z_mean": float(z_continue.mean()),
        "terminal_z_mean": float(z_terminal.mean()),
        "continue_p_mean": float((1 / (1 + np.exp(-z_continue))).mean()),
        "terminal_p_mean": float((1 / (1 + np.exp(-z_terminal))).mean()),
        "terminal_top1": float(terminal_hit.mean()),
        "continue_top1": float((z_continue < 0).mean()),
        "balanced_top1": float(0.5 * ((z_continue < 0).mean() + terminal_hit.mean())),
        "auc_terminal_vs_continue": auc_score(z_continue, z_terminal),
        "temperature": arrays["temperature"],
        "boundary": arrays["boundary"],
    }


def plot_logit_distributions(runs: dict[str, dict], output: Path) -> None:
    fig, axes = plt.subplots(2, len(runs), figsize=(6.2 * len(runs), 8), sharex=True, sharey="row")
    if len(runs) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    bins = np.linspace(-5, 5, 61)
    for column, (label, arrays) in enumerate(runs.items()):
        z_continue = arrays["logits"][arrays["continue_mask"]]
        z_terminal = arrays["logits"][arrays["terminal_mask"]]
        axes[0, column].hist(z_continue, bins=bins, density=True, alpha=.55, color="#888888", label="continue states")
        axes[0, column].hist(z_terminal, bins=bins, density=True, alpha=.55, color=COLORS.get(label, "#1f77b4"), label="terminal states")
        axes[0, column].axvline(0, color="#222222", linestyle="--", linewidth=1)
        axes[0, column].set_title(f"{label}: all stop logits")
        axes[0, column].set_xlabel("stop logit z")
        axes[0, column].set_ylabel("density")
        axes[0, column].legend(frameon=False, fontsize=9)

        hit = z_terminal > 0
        axes[1, column].hist(z_terminal[~hit], bins=bins, density=True, alpha=.65, color="#b54a3a", label="terminal predicted continue")
        axes[1, column].hist(z_terminal[hit], bins=bins, density=True, alpha=.65, color="#42855b", label="terminal predicted stop")
        axes[1, column].axvline(0, color="#222222", linestyle="--", linewidth=1)
        axes[1, column].set_title(f"{label}: terminal split")
        axes[1, column].set_xlabel("terminal stop logit z_T")
        axes[1, column].set_ylabel("density")
        axes[1, column].legend(frameon=False, fontsize=9)
    savefig(output / "1_stop_logit_distributions.png")


def choose_trial_indices(arrays: dict, n_each: int = 4) -> list[int]:
    lengths = arrays["lengths"]
    z_terminal = arrays["logits"][np.arange(len(lengths)), lengths]
    order_low = np.argsort(z_terminal)[:n_each]
    near = np.argsort(np.abs(z_terminal))[:n_each]
    order_high = np.argsort(-z_terminal)[:n_each]
    selected = []
    for group in (order_low, near, order_high):
        for idx in group.tolist():
            if idx not in selected:
                selected.append(idx)
    return selected[:12]


def plot_trial_trajectories(label: str, arrays: dict, output: Path) -> None:
    selected = choose_trial_indices(arrays)
    fig, axes = plt.subplots(3, 4, figsize=(16, 9), sharey=False)
    for axis, trial in zip(axes.flat, selected):
        length = int(arrays["lengths"][trial])
        times = np.arange(length + 1)
        evidence = arrays["evidence"][trial, :length + 1]
        probability = arrays["probabilities"][trial, :length + 1]
        logits = arrays["logits"][trial, :length + 1]
        axis.plot(times, evidence, "o-", color=COLORS.get(label, "#1f77b4"), label="evidence")
        axis.axhline(arrays["boundary"], color="#222222", linestyle="--", linewidth=1, label="boundary")
        axis.axvline(length, color="#b54a3a", linestyle=":", linewidth=1)
        twin = axis.twinx()
        twin.plot(times, probability, ".-", color="#8f6bb1", alpha=.75, label="p(stop)")
        twin.axhline(.5, color="#8f6bb1", linestyle="--", linewidth=.8, alpha=.55)
        twin.set_ylim(-.03, 1.03)
        axis.set_title(f"trial {trial}, T={length}, z_T={logits[-1]:.2f}, p_T={probability[-1]:.2f}", fontsize=9)
        axis.set_xlabel("belief state t")
        axis.set_ylabel("evidence")
        twin.set_ylabel("p(stop)")
        axis.grid(alpha=.22)
    fig.suptitle(f"STOP evidence trajectories: {label}")
    savefig(output / f"2_trial_evidence_{label}.png")


def plot_terminal_by_length(runs: dict[str, dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharex=True)
    for label, arrays in runs.items():
        lengths = arrays["lengths"]
        z_terminal = arrays["logits"][np.arange(len(lengths)), lengths]
        probability = arrays["probabilities"][np.arange(len(lengths)), lengths]
        frame = pd.DataFrame({"length": lengths, "z": z_terminal, "p": probability})
        grouped = frame.groupby("length").agg(z_mean=("z", "mean"), p_mean=("p", "mean"), count=("z", "size")).reset_index()
        grouped = grouped[grouped["count"] >= 5]
        axes[0].plot(grouped.length, grouped.z_mean, "o-", color=COLORS.get(label, None), label=label)
        axes[1].plot(grouped.length, grouped.p_mean, "o-", color=COLORS.get(label, None), label=label)
    axes[0].axhline(0, color="#222222", linestyle="--", linewidth=1)
    axes[0].set(title="Mean terminal logit by true fixation count", xlabel="true fixation count", ylabel="mean z_T")
    axes[1].axhline(.5, color="#222222", linestyle="--", linewidth=1)
    axes[1].set(title="Mean terminal p(stop) by true fixation count", xlabel="true fixation count", ylabel="mean p_T(stop)")
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend(frameon=False)
    savefig(output / "3_terminal_logit_by_length.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_bhv-c0.25_dedup")
    parser.add_argument("--subset", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "exploration" / "bayesian_dynamic_decision_stop_diagnostics")
    args = parser.parse_args(argv)

    output = args.output_dir / args.dataset / args.subset
    runs = {label: stop_arrays(load_result(path, args.dataset), args.device, args.subset)
            for label, path in RUNS.items()}
    summary = pd.DataFrame([diagnostic_summary(label, arrays) for label, arrays in runs.items()])
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "summary.csv", index=False)
    savefig_path = output
    plot_logit_distributions(runs, savefig_path)
    plot_terminal_by_length(runs, savefig_path)
    for label, arrays in runs.items():
        plot_trial_trajectories(label, arrays, savefig_path)
    print(summary.to_string(index=False), flush=True)
    print(output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
