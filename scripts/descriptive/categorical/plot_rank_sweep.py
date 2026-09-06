#!/usr/bin/env python
"""Analyze completed ranking-weight fits; never launch or resume an optimizer.

Each group uses its own first objective basin. Compare raw NLL, accuracy and
entropy across weights, never the absolute values of differently weighted losses.
The existing zero-weight baseline is read-only and follows the same batch rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

from scripts.descriptive.categorical.fit_rank_sweep import (
    DEFAULT_CONFIG, DEFAULT_OUTPUT, DEFAULT_WEIGHTS, load_data,
    read_result, required_count, select_first_basin, weight_config,
)
from scripts.descriptive.categorical import plot_diagnostics as diagnostic

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import yaml

from uncertainty.categorical import observation_accuracy, parse_model_config
from uncertainty.task import make_geometry


def load_group(directory, configuration, data, model, dataset, batch_size,
               min_effective, *, baseline=False):
    """Require complete adaptive batches before plotting; no fitting side effects."""
    start = int(configuration["fit"]["seed"])
    if baseline:
        paths = [directory / f"{dataset}_seed-{seed}.joblib" for seed in range(start, start + batch_size)]
    else:
        paths = sorted(directory.glob("*.joblib"))
    records = {}
    for path in paths:
        result = read_result(path, configuration, data, model, dataset)
        seed = result["fit_seed"]
        if not start <= seed < start + 2 * batch_size:
            raise ValueError(f"Unexpected seed outside two-batch range: {path}")
        records[seed] = result
    count = required_count(records, start, batch_size, min_effective)
    for seed in range(start, start + count):
        if seed not in records:
            path = directory / f"{dataset}_seed-{seed}.joblib"
            if baseline:
                records[seed] = read_result(path, configuration, data, model, dataset)
            else:
                raise ValueError(f"Incomplete rank group; required fit is missing: {path}")
    ordered = sorted(records.values(), key=lambda r: (diagnostic._objective(r), r["fit_seed"]))
    return ordered, select_first_basin(ordered)


def accuracy_scopes(metrics, top2=False):
    overall = metrics["overall_top2" if top2 else "overall_accuracy"]
    steps = metrics["top2_accuracy" if top2 else "accuracy"]
    counts = metrics["step_count"]
    later = (steps[:, 1:] @ counts[1:] / counts[1:].sum()
             if counts[1:].sum() else np.full(len(overall), np.nan))
    return np.column_stack((overall, steps[:, 0], later))


def plot_comparison(groups, data, dataset, output):
    """Write four comparison PNGs; seed SD describes optimization variability."""
    x = np.arange(len(groups))
    labels = [f"{g['weight']:g}" for g in groups]
    colors = ["#555555"] + [plt.get_cmap("tab10")(i) for i in range(len(groups) - 1)]
    note = ("In-sample teacher forcing. Selection: first significant jump within each group's full objective. "
            "Error bars/bands: population SD across selected seeds, not confidence intervals. "
            "Markers: the minimum-objective seed, not the highest-accuracy seed.")
    context = f"{dataset} | {data.trial_count:,} trials | {int(data.lengths.sum()):,} predictions"
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
    fig.suptitle("Ranking-weight comparison\n" + context)
    for ax, top2, title in ((axes[0, 0], False, "Top-1 accuracy"), (axes[0, 1], True, "Top-2 accuracy")):
        values = [accuracy_scopes(g["metrics"], top2) for g in groups]
        for index, (scope, color) in enumerate(zip(("All", "F1", "F2+"), ("#315b8a", "#bc8132", "#568258"))):
            position = x + (index - 1) * .25
            means = [v[:, index].mean() for v in values]
            stds = [v[:, index].std() if len(v) > 1 else np.nan for v in values]
            ax.bar(position, means, .25, color=color, label=scope)
            ax.errorbar(position, means, yerr=stds, fmt="none", capsize=2, color="#252525")
        ax.set(title=title, ylabel="Accuracy", ylim=(0, 1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
    for ax, key, title, ylabel in ((axes[0, 2], "mean_nll", "Raw likelihood (not total loss)", "NLL / prediction"),
                                   (axes[1, 0], "gamma", "Fitted gamma", "Gamma")):
        values = [g[key] for g in groups]
        ax.bar(x, [v.mean() for v in values], color=colors)
        ax.errorbar(x, [v.mean() for v in values],
                    yerr=[v.std() if len(v) > 1 else np.nan for v in values], fmt="none", capsize=3, color="#252525")
        ax.scatter(x, [v[0] for v in values], marker="x", color="#111111", label="Best-objective seed")
        ax.set(title=title, ylabel=ylabel, ylim=(0, None))
        ax.legend(fontsize=8)
    counts = [len(g["selected"]) for g in groups]
    axes[1, 1].bar(x, counts, color=colors)
    for position, count, group in zip(x, counts, groups):
        axes[1, 1].text(position, count, f"{count}/{len(group['ordered'])}", ha="center", va="bottom")
    axes[1, 1].set(title="Effective / attempted seeds", ylabel="Effective fits", ylim=(0, max(counts) * 1.2))
    for group, color in zip(groups, colors):
        nll = group["mean_nll"]
        accuracy = group["metrics"]["overall_accuracy"]
        axes[1, 2].scatter(nll, accuracy, color=color, s=13, alpha=.35)
        axes[1, 2].scatter([nll.mean()], [accuracy.mean()], marker="D", color=color,
                           label=f"rank={group['weight']:g}")
    axes[1, 2].set(title="Likelihood versus Top-1", xlabel="Raw NLL / prediction", ylabel="Top-1 accuracy")
    axes[1, 2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 2].legend(fontsize=8)
    for ax in list(axes.flat)[:-1]:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Ranking weight")
    diagnostic._save(fig, output / "rank_summary.png", note)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    fig.suptitle("Observation, uncertainty and prediction trajectories\n" + context)
    for group, color, index in zip(groups, colors, range(len(groups))):
        metrics = group["metrics"]
        series = ((axes[0, 0], group["distances"], group["curves"]),
                  (axes[0, 1], np.arange(metrics["mean_entropy"].shape[1]), metrics["mean_entropy"]),
                  (axes[1, 0], np.arange(1, data.max_fixations + 1), metrics["accuracy"]),
                  (axes[1, 1], np.arange(1, data.max_fixations + 1), metrics["top2_accuracy"]))
        for ax, positions, values in series:
            mean, std = values.mean(axis=0), values.std(axis=0)
            ax.plot(positions, mean, color=color, ls=("-", "--", "-.")[index % 3], label=f"rank={group['weight']:g}")
            if len(values) > 1:
                ax.fill_between(positions, mean - std, mean + std, color=color, alpha=.08)
            ax.set_ylim(0, 1.03)
    axes[0, 0].set(title="Correct-observation probability", xlabel="Task distance", ylabel="Probability")
    axes[0, 0].legend(fontsize=8, ncol=2)
    states = ["Prior", "Center"] + [f"F{i}" for i in range(1, data.max_fixations + 1)]
    axes[0, 1].set(title="Mean normalized entropy", ylabel="Entropy / log(6)", xlabel="Belief state")
    axes[0, 1].set_xticks(np.arange(len(states)), states, rotation=60, fontsize=8)
    for ax, title in ((axes[1, 0], "Top-1 by actual fixation"), (axes[1, 1], "Top-2 by actual fixation")):
        ax.set(title=title, xlabel="Actual fixation number", ylabel="Accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    support = groups[0]["metrics"]["state_count"].tolist()
    diagnostic._save(fig, output / "rank_trajectories.png", note + f"\nState trial counts: {support}")

    names = list(diagnostic._flat_params(groups[0]["selected"][0]))
    fig, axes = plt.subplots((len(names) + 3) // 4, 4, figsize=(17, 10), layout="constrained", squeeze=False)
    fig.suptitle("Parameter stability across ranking weights\n" + context)
    for ax, name in zip(axes.flat, names):
        values = [np.array([diagnostic._flat_params(r)[name] for r in g["selected"]]) for g in groups]
        ax.errorbar(x, [v.mean() for v in values], yerr=[v.std() if len(v) > 1 else np.nan for v in values],
                    fmt="o-", color="#315b8a", capsize=3)
        ax.scatter(x, [v[0] for v in values], marker="x", color="#bc8132")
        ax.set(title=name, xlabel="Ranking weight", xticks=x, xticklabels=labels)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    diagnostic._save(fig, output / "rank_parameters.png", note)

    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for group, color in zip(groups, colors):
        loss = np.array([diagnostic._objective(r) for r in group["ordered"]])
        ax.plot(np.arange(1, len(loss) + 1), loss - loss[0], color=color, label=f"rank={group['weight']:g}")
        count = len(group["selected"])
        ax.scatter([count], [loss[count - 1] - loss[0]], color=color)
    ax.set(title="Within-group optimization basins\n" + context, xlabel="Objective rank", ylabel="Objective - own best")
    ax.legend()
    diagnostic._save(fig, output / "rank_optimization.png",
                     "Dots mark the first-basin endpoint. Objective scales differ across weights; do not rank models by these heights.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--baseline-dir", type=Path, default=diagnostic.DEFAULT_RESULTS)
    parser.add_argument("--include-baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "figs")
    parser.add_argument("--rank-lambdas", type=float, nargs="+", default=list(DEFAULT_WEIGHTS))
    parser.add_argument("--seed-batch-size", type=int, default=100)
    parser.add_argument("--min-effective", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="Check complete batches without replay or figures")
    args = parser.parse_args(argv)
    weights = sorted(args.rank_lambdas)
    if (not weights or any(not np.isfinite(w) or w <= 0 for w in weights)
            or len({f"{w:g}" for w in weights}) != len(weights)
            or not 1 <= args.min_effective <= args.seed_batch_size):
        parser.error("Use unique positive finite weights and 1 <= min-effective <= seed-batch-size")
    configuration = yaml.safe_load(args.config.read_text())
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    data_path = args.data_dir / f"{args.dataset}.joblib"
    data = load_data(data_path, geometry, model)
    if args.include_baseline:
        weights = [0.] + weights
    groups = []
    for weight in weights:
        directory = (args.baseline_dir / args.dataset if weight == 0 else
                     args.results_dir / "data" / f"rank-{weight:g}" / args.dataset)
        ordered, selected = load_group(directory, weight_config(configuration, weight), data, model,
                                       args.dataset, args.seed_batch_size, args.min_effective, baseline=weight == 0)
        groups.append(dict(weight=weight, ordered=ordered, selected=selected))
        status = "target reached" if len(selected) >= args.min_effective else "target NOT reached after two batches"
        print(f"rank={weight:g}: effective={len(selected)}/{len(ordered)}; {status}", flush=True)
    if args.dry_run:
        return 0
    paths = diagnostic._load_trial_paths(data_path, data.trial_ids)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    for group in groups:
        weight, selected = group["weight"], group["selected"]
        metrics = diagnostic.replay_metrics(selected, data, geometry, model, paths)
        group["metrics"] = metrics
        group["mean_nll"] = np.array([diagnostic._nll(r) for r in selected]) / int(data.lengths.sum())
        params = [diagnostic._params(r) for r in selected]
        group["gamma"] = np.array([p.gamma for p in params])
        distances = np.linspace(0, geometry.distances.max(), 201)
        group["distances"] = distances
        group["curves"] = np.array([observation_accuracy(distances, geometry.distances.max(), p.q_near, p.a_far, p.gamma)
                                    for p in params])
        context = f"{args.dataset} | rank lambda={weight:g} | {len(selected)}/{len(group['ordered'])} fits"
        note = "First-objective-basin seeds. Population SD across seeds measures optimization variability, not sampling uncertainty."
        output = args.output_dir / f"rank-{weight:g}" / args.dataset
        diagnostic.plot_parameters(selected, output, context, note)
        diagnostic.plot_predictions(metrics, output, context, note)
        diagnostic.plot_observation(selected, geometry, model, output, context, note)
        diagnostic.plot_beliefs(metrics["beliefs"], model, output,
                               context + f" | best-objective seed={selected[0]['fit_seed']}",
                               "Best-objective seed only. Bands: 95% trial bootstrap; terminal cells: mean +/- trial-node SD.")
        for label, values in (("Top1", accuracy_scopes(metrics)), ("Top2", accuracy_scopes(metrics, True))):
            print(f"rank={weight:g} {label} [all,F1,F2+] mean={values.mean(axis=0)} SD={values.std(axis=0)} "
                  f"best-objective={values[0]}", flush=True)
        print(f"rank={weight:g} raw NLL/prediction: mean={group['mean_nll'].mean():.6f} "
              f"SD={group['mean_nll'].std():.6f}; gamma={group['gamma'].mean():.6f} +/- {group['gamma'].std():.6f}", flush=True)
        del metrics["beliefs"]
    plot_comparison(groups, data, args.dataset, args.output_dir / "comparison" / args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
