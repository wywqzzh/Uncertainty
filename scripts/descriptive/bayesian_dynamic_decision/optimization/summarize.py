#!/usr/bin/env python
"""Aggregate all training seeds, select on validation, then summarize test once."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.descriptive.bayesian_dynamic_decision.optimization.fit import DATASET, OUTPUT, VARIANTS, CANDIDATES, result_path
from scripts.descriptive.bayesian_dynamic_decision.optimization.analyze import COLORS, LABELS, STYLES, histogram


def summarize_all_legal(args):
    """Describe all legal tasks; these include training and are not held out."""
    target = args.output_dir / "analysis" / args.dataset / "summary" / "all_legal_descriptive"
    target.mkdir(parents=True, exist_ok=True)
    rows, pooled = [], {}
    for variant in args.variants:
        distributions = []
        for seed in args.seeds:
            folder = args.output_dir / variant / "simulations" / args.dataset / f"seed-{seed}"
            data = np.load(folder / "counts.npz")
            real, simulated = data["real"], data["simulated"]
            observed = histogram(real)
            hist = np.stack([histogram(counts) for counts in simulated])
            distributions.extend(hist)
            repeats = pd.read_csv(folder / "simulation_repeats.csv")
            rows.append(dict(variant=variant, seed=seed, sim_mean=simulated.mean(), real_mean=real.mean(),
                             tv=np.abs(hist.mean(0)-observed).sum()/2,
                             sim_tail=(simulated > 10).mean(), real_tail=(real > 10).mean(),
                             truncated=repeats.truncated.mean()))
        pooled[variant] = np.stack(distributions)
    table = pd.DataFrame(rows)
    mean = table.groupby("variant").mean(numeric_only=True).drop(columns="seed").reindex(args.variants)
    mean["pooled_tv"] = [np.abs(pooled[v].mean(0)-observed).sum()/2 for v in args.variants]
    table.to_csv(target / "all_seeds.csv", index=False)
    mean.to_csv(target / "mean.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    x = np.arange(32)
    for variant, hist in pooled.items():
        lower, upper = np.quantile(hist, [.1, .9], axis=0)
        axes[0].plot(x, hist.mean(0), color=COLORS[variant], ls=STYLES.get(variant, "-"), label=LABELS[variant])
        axes[0].fill_between(x, lower, upper, color=COLORS[variant], alpha=.12)
        axes[1].plot(x, hist.mean(0).cumsum(), color=COLORS[variant], ls=STYLES.get(variant, "-"), label=LABELS[variant])
    axes[0].bar(x, observed, color="black", alpha=.15, label="Observed", zorder=0)
    axes[1].plot(x, observed.cumsum(), color="black", label="Observed")
    support = np.flatnonzero(observed + sum(h.sum(0) for h in pooled.values()))[-1]
    for ax, title, ylabel in zip(axes, ("Fixation count", "Cumulative distribution"),
                                 ("Probability", "Cumulative probability")):
        ax.set(title=title, xlabel="Fixation count (31 = overflow)", ylabel=ylabel, xlim=(-.5, support+.5))
        ax.legend(fontsize=8)
    fig.suptitle("All legal tasks (descriptive)", fontsize=12)
    fig.savefig(target / "fixation_count.png", dpi=180)
    plt.close(fig)
    print(mean.to_string(), flush=True)


def summarize(args):
    base = args.output_dir / "analysis" / args.dataset
    frames = []
    for seed in args.seeds:
        frame = pd.read_csv(base / f"seed-{seed}" / args.subset / "comparison.csv")
        frames.append(frame.assign(seed=seed))
    table = pd.concat(frames, ignore_index=True)
    table = table.loc[table.variant.isin(args.variants)]
    if any(len(table.loc[table.variant == v]) != len(args.seeds) for v in args.variants):
        raise ValueError("Every requested variant must have every requested training seed.")
    measures = ["score", "fixation_top1", "terminal_stop_top1", "choice_top1", "stop_top1", "continue_top1",
                "tv", "sim_mean", "real_mean", "sim_tail", "real_tail", "truncated",
                "trial_count_correlation", "short_real_mean", "short_sim_mean"]
    grouped = table.groupby("variant")[measures]
    mean = grouped.mean().reindex(args.variants)
    sd = grouped.std().reindex(args.variants)
    target = base / "summary" / args.subset
    target.mkdir(parents=True, exist_ok=True)
    table.to_csv(target / "all_seeds.csv", index=False)
    mean.to_csv(target / "mean.csv")
    sd.to_csv(target / "sd_across_training_seeds.csv")
    print(mean.to_string(), flush=True)
    if args.freeze:
        if args.subset != "validation":
            raise ValueError("Only validation may select the model.")
        eligible = mean.loc[mean.tv <= mean.loc[args.reference, "tv"] + .02]
        if args.accuracy_tolerance is not None:
            keys = ["fixation_top1", "terminal_stop_top1", "choice_top1"]
            floors = mean.loc[args.reference, keys] - args.accuracy_tolerance
            eligible = eligible.loc[(eligible[keys] >= floors).all(axis=1)]
        selected = eligible.score.idxmin()
        for seed in args.seeds:
            hashes = {v: hashlib.sha256(result_path(args.output_dir, v, args.dataset, seed).read_bytes()).hexdigest()
                      for v in args.variants}
            decision = dict(selected=selected, subset="validation", selection="mean across all training seeds",
                            seeds=args.seeds, checkpoint_hashes=hashes, means=mean.to_dict("index"),
                            reference=args.reference, accuracy_tolerance=args.accuracy_tolerance,
                            tv_tolerance=.02)
            (args.output_dir / f"selection_{args.dataset}_seed-{seed}.json").write_text(json.dumps(decision, indent=2))
        print("Selected on validation:", selected, flush=True)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), layout="constrained")
    for ax, key, title in zip(axes, ("fixation_top1", "terminal_stop_top1", "choice_top1", "stop_top1"),
                             ("Exploration accuracy", "Terminal stop accuracy", "Choice accuracy", "Overall stop accuracy")):
        for i, variant in enumerate(args.variants):
            value, error = mean.loc[variant, key]*100, sd.loc[variant, key]*100
            error_bar = error if np.isfinite(error) else None
            ax.bar(i, value, yerr=error_bar, capsize=4, color=COLORS[variant])
            ax.text(i, value+(error_bar or 0)+1, f"{value:.1f}", ha="center", fontsize=9)
        ax.set(xticks=range(len(args.variants)), xticklabels=[LABELS[v] for v in args.variants],
               title=title, ylim=(0, 100), ylabel="Accuracy (%)")
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle("Prediction accuracy", fontsize=12)
    fig.savefig(target / "1_accuracy.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    max_support = 0
    for variant in args.variants:
        distributions = []
        for seed in args.seeds:
            data = np.load(base / f"seed-{seed}" / args.subset / variant / "fixation_counts.npz")
            real = histogram(data["real"])
            distributions.extend(histogram(counts) for counts in data["simulated"])
        hist = np.stack(distributions)
        x = np.arange(32)
        lower, upper = np.quantile(hist, [.1, .9], axis=0)
        axes[0].plot(x, hist.mean(0), color=COLORS[variant], ls=STYLES.get(variant, "-"), label=LABELS[variant])
        axes[0].fill_between(x, lower, upper, color=COLORS[variant], alpha=.12)
        axes[1].plot(x, np.cumsum(hist.mean(0)), color=COLORS[variant], ls=STYLES.get(variant, "-"), label=LABELS[variant])
        max_support = max(max_support, np.flatnonzero(hist.sum(0) + real)[-1])
    axes[0].bar(x, real, color="black", alpha=.15, label="Observed", zorder=0)
    axes[1].plot(x, np.cumsum(real), color="black", label="Observed")
    for ax, title, ylabel in zip(axes, ("Fixation count", "Cumulative distribution"), ("Probability", "Cumulative probability")):
        ax.set(title=title, xlabel="Fixation count (31 = overflow)", ylabel=ylabel, xlim=(-.5, max_support+.5))
        ax.legend(fontsize=8)
    fig.savefig(target / "2_fixation_count.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234, 2345, 3456])
    parser.add_argument("--variants", nargs="+", choices=CANDIDATES, default=VARIANTS)
    parser.add_argument("--reference", choices=CANDIDATES, default="baseline")
    parser.add_argument("--accuracy-tolerance", type=float)
    parser.add_argument("--subset", choices=("validation", "test", "all_legal"), default="validation")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.subset == "all_legal":
        if args.freeze:
            raise ValueError("All-task descriptions cannot select the model.")
        summarize_all_legal(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
