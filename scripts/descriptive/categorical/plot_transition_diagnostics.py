#!/usr/bin/env python
"""Diagnose fixation transition errors in the best existing categorical fit.

Chart contract: one 3x3 PNG, previous-node transition heatmaps plus frequency,
history, and ranking bars. First fixations are a separate center row; relation
and history panels use F2 onward. Empirical modes are in-sample descriptive
benchmarks, not fitted competitors or estimates of achievable accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

from scripts.descriptive.categorical import plot_diagnostics as diagnostic

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from uncertainty.categorical import parse_model_config, run_model
from uncertainty.task import make_geometry


def transition_relations(geometry) -> tuple[np.ndarray, tuple[str, ...]]:
    """Classify each source/candidate pair using the existing task geometry."""
    names = ("Same node", "Child", "Deeper descendant", "Parent", "Higher ancestor",
             "Sibling", "Other same-tree", "Cross-tree", "Center")
    parents = np.zeros(15, dtype=int)
    for path in geometry.paths:
        parents[path[1:]] = path[:-1]
    relation = np.full((15, 14), 8, dtype=int)
    for source in range(1, 15):
        for target in range(1, 15):
            distance = geometry.tree_distances[source, target]
            if source == target:
                code = 0
            elif geometry.side[source] != geometry.side[target]:
                code = 7
            elif distance > 0:
                code = 1 if distance == 1 else 2
            elif geometry.tree_distances[target, source] > 0:
                code = 3 if distance == -1 else 4
            elif parents[source] == parents[target]:
                code = 5
            else:
                code = 6
            relation[source, target - 1] = code
    return relation, names


def analyze_transitions(data, probabilities: np.ndarray, geometry) -> dict:
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    probabilities = probabilities[active]
    targets = data.fixations[active] - 1
    steps = np.nonzero(active)[1] + 1
    previous = np.zeros_like(data.fixations)
    previous[:, 1:] = data.fixations[:, :-1]
    previous = previous[active]
    rows = np.arange(len(targets))
    ranking = np.argsort(-probabilities, axis=1, kind="stable")
    predicted = ranking[:, 0]
    ranks = np.argmax(ranking == targets[:, None], axis=1) + 1
    later = steps > 1

    # A node becomes visited only AFTER its actual fixation, not at center observation.
    visited = np.empty((len(targets), 14), dtype=bool)
    row = 0
    for trial, length in enumerate(data.lengths):
        seen = np.zeros(14, dtype=bool)
        for step in range(length):
            visited[row] = seen
            seen[data.fixations[trial, step] - 1] = True
            row += 1

    counts = np.zeros((15, 14), dtype=int)
    mass = np.zeros((15, 14))
    hard_counts = np.zeros_like(counts)
    np.add.at(counts, (previous, targets), 1)
    np.add.at(hard_counts, (previous, predicted), 1)
    np.add.at(mass, previous, probabilities)
    support = counts.sum(axis=1)
    observed = np.divide(counts, support[:, None], out=np.full((15, 14), np.nan),
                         where=support[:, None] > 0)
    mean_probability = np.divide(mass, support[:, None], out=np.full((15, 14), np.nan),
                                 where=support[:, None] > 0)
    correct_by_source = np.bincount(previous[ranks == 1], minlength=15)
    accuracy = np.divide(correct_by_source, support, out=np.full(15, np.nan), where=support > 0)
    empirical = np.divide(counts.max(axis=1), support, out=np.full(15, np.nan), where=support > 0)
    step_counts = np.zeros((data.max_fixations, 15, 14), dtype=int)
    np.add.at(step_counts, (steps - 1, previous, targets), 1)

    relation, names = transition_relations(geometry)
    candidate_relation = relation[previous]
    actual_relation = candidate_relation[rows, targets]
    predicted_relation = candidate_relation[rows, predicted]
    relation_shares, relation_errors = [], []
    for code in range(8):
        actual = actual_relation[later] == code
        relation_shares.append((actual.mean(),
                                np.mean(np.sum(probabilities[later] * (candidate_relation[later] == code), axis=1)),
                                np.mean(predicted_relation[later] == code)))
        relation_errors.append([np.sum(actual & outcome[later])
                                for outcome in (ranks == 1, ranks == 2, ranks > 2)])
    actual_seen = visited[rows, targets]
    predicted_seen = visited[rows, predicted]
    seen_share = np.array([actual_seen[later].mean(),
                          np.sum(probabilities[later] * visited[later], axis=1).mean(),
                          predicted_seen[later].mean()])
    rank2 = later & (ranks == 2)
    swaps, frequencies = np.unique(np.column_stack((previous[rank2], targets[rank2] + 1,
                                                    predicted[rank2] + 1)), axis=0, return_counts=True)
    order = np.argsort(-frequencies, kind="stable")
    return dict(previous=previous, targets=targets, predicted=predicted, steps=steps,
                ranks=ranks, probabilities=probabilities, visited=visited, later=later,
                counts=counts, hard_counts=hard_counts, observed=observed, mean_probability=mean_probability,
                support=support, accuracy=accuracy, empirical=empirical, step_counts=step_counts,
                relation=relation, names=names, actual_relation=actual_relation,
                relation_shares=np.array(relation_shares), relation_errors=np.array(relation_errors),
                history_shares=np.array([1 - seen_share, seen_share]),
                swaps=swaps[order], swap_counts=frequencies[order])


def print_findings(stats: dict) -> None:
    ranks, later = stats["ranks"], stats["later"]
    print("scope | decisions | top1 | top2")
    for name, mask in (("All", np.ones(len(ranks), dtype=bool)), ("F1", ~later), ("F2+", later)):
        print(f"{name}: {mask.sum()} | {(ranks[mask] == 1).mean():.4%} | {(ranks[mask] <= 2).mean():.4%}")
    print(f"Empirical in-sample previous-node mode: {stats['counts'].max(axis=1).sum() / len(ranks):.4%}")
    print(f"Empirical in-sample step+previous mode: {stats['step_counts'].max(axis=2).sum() / len(ranks):.4%}")
    print("F2+ relationship | N | top1 | top2 | actual share | mean P | hard top1 share")
    for code, name in enumerate(stats["names"][:8]):
        hits = stats["relation_errors"][code]
        total = hits.sum()
        shares = stats["relation_shares"][code]
        print(f"{name}: {total} | {hits[0] / total if total else np.nan:.4%} | "
              f"{hits[:2].sum() / total if total else np.nan:.4%} | "
              + " | ".join(f"{s:.4%}" for s in shares))
    print("F2+ history | actual share | mean P | hard top1 share")
    for name, shares in zip(("Unvisited", "Visited"), stats["history_shares"]):
        print(name, " | ".join(f"{s:.4%}" for s in shares))
    actual_seen = stats["visited"][np.arange(len(ranks)), stats["targets"]]
    for name, mask in (("Unvisited", ~actual_seen & later), ("Visited", actual_seen & later)):
        print(f"{name}: N={mask.sum()}, top1={(ranks[mask] == 1).mean():.4%}, "
              f"top2={(ranks[mask] <= 2).mean():.4%}")
    print("F2+ rank-2 mistakes: previous | actual | predicted | count | mean P(top1)-P(actual)")
    for (source, actual, predicted), count in zip(stats["swaps"][:12], stats["swap_counts"][:12]):
        mask = (stats["previous"] == source) & (stats["targets"] == actual - 1) & (stats["predicted"] == predicted - 1) & (ranks == 2)
        gap = stats["probabilities"][mask, predicted - 1] - stats["probabilities"][mask, actual - 1]
        print(source, actual, predicted, count, f"{gap.mean():.4f}")
    rank2 = later & (ranks == 2)
    rows = np.flatnonzero(rank2)
    gaps = stats["probabilities"][rows, stats["predicted"][rows]] - stats["probabilities"][rows, stats["targets"][rows]]
    print(f"F2+ rank-2 gap: median={np.median(gaps):.4f}, fraction <=0.05={np.mean(gaps <= .05):.4%}")
    alternative_relation = stats["relation"][stats["predicted"] + 1, stats["targets"]]
    print("Relation between top1 and actual node in F2+ rank-2 mistakes:")
    for code, name in enumerate(stats["names"][:8]):
        count = np.sum(rank2 & (alternative_relation == code))
        print(name, int(count), f"{count / rank2.sum():.4%}")
    residual = stats["observed"] - stats["mean_probability"]
    eligible = np.isfinite(residual) & (stats["support"][:, None] >= 100) & (stats["counts"] >= 30)
    eligible[0] = False
    pairs = np.argwhere(eligible)
    ordered = np.argsort(-np.abs(residual[eligible]), kind="stable")
    print("Largest F2+ frequency gaps (source N>=100, actual cell count>=30): source actual Nsource Ncell actual meanP delta-pp")
    for source, target in pairs[ordered[:12]]:
        print(source, target + 1, stats["support"][source], stats["counts"][source, target],
              f"{stats['observed'][source, target]:.4%}", f"{stats['mean_probability'][source, target]:.4%}",
              f"{100 * residual[source, target]:+.2f}")


def plot_transitions(stats: dict, output: Path, context: str) -> None:
    # Existing research-figure palette; blue/gold plus neutral, with hatch-coded comparisons.
    blue, gold, gray = "#315b8a", "#b77722", "#a5abb2"
    sequential = LinearSegmentedColormap.from_list("transition_probability", ["#ffffff", blue])
    diverging = LinearSegmentedColormap.from_list("transition_residual", [gold, "#ffffff", blue])
    fig, axes = plt.subplots(3, 3, figsize=(20, 18), layout="constrained")
    fig.suptitle("Fixation transition diagnostics\n" + context, fontsize=15)
    source_labels = [f"{'O' if i == 0 else i} (n={n})" for i, n in enumerate(stats["support"])]
    residual = 100 * (stats["observed"] - stats["mean_probability"])
    limit = max(float(np.nanmax(np.abs(residual))), 1.)
    for ax, matrix, title, cmap, low, high, unit in (
        (axes[0, 0], stats["observed"], "A. Actual next-node frequency", sequential, 0, 1, "Row fraction"),
        (axes[0, 1], stats["mean_probability"], "B. Mean predicted probability", sequential, 0, 1, "Row fraction"),
        (axes[0, 2], residual, "C. Actual minus mean prediction", diverging, -limit, limit, "Percentage points"),
    ):
        artist = ax.imshow(matrix, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        ax.set(title=title, xlabel="Next node ID", ylabel="Previous node (O = first fixation)")
        ax.set_xticks(np.arange(14), np.arange(1, 15))
        ax.set_yticks(np.arange(15), source_labels, fontsize=8)
        fig.colorbar(artist, ax=ax, label=unit, shrink=.8)

    for ax, matrix, names, title in (
        (axes[1, 0], stats["relation_shares"], stats["names"][:8], "D. Transition relationship shares | F2+"),
        (axes[1, 1], stats["history_shares"], ("Unvisited", "Visited"), "E. Visit-history shares | F2+"),
    ):
        positions = np.arange(len(names))
        for i, (label, color, hatch) in enumerate((("Actual", blue, None), ("Mean probability", gold, "//"), ("Hard top1", gray, ".."))):
            ax.barh(positions + (i - 1) * .23, matrix[:, i], height=.21, color=color,
                    edgecolor="#444444", linewidth=.4, hatch=hatch, label=label)
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
        ax.set(title=title, xlabel="Share of all F2+ decisions", xlim=(0, 1))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)

    ax = axes[1, 2]
    positions = np.arange(8)
    left = np.zeros(8)
    for i, (label, color) in enumerate((("Correct top1", blue), ("Actual rank 2", gold), ("Actual rank 3+", gray))):
        counts = stats["relation_errors"][:, i]
        ax.barh(positions, counts, left=left, color=color, label=label)
        left += counts
    ax.set_yticks(positions, stats["names"][:8])
    ax.invert_yaxis()
    ax.set(title="F. Error counts by actual relationship | F2+", xlabel="Number of decisions")
    ax.legend(fontsize=8)

    ax = axes[2, 0]
    positions = np.arange(15)
    ax.barh(positions - .18, stats["accuracy"], height=.34, color=blue, label="Fitted model")
    ax.barh(positions + .18, stats["empirical"], height=.34, facecolor="white", edgecolor=gold,
            hatch="//", label="Empirical previous-node mode")
    ax.set_yticks(positions, source_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set(title="G. Accuracy by previous node", xlabel="In-sample top1 accuracy", xlim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=8)
    ax = axes[2, 1]
    swaps, counts = stats["swaps"][:8], stats["swap_counts"][:8]
    ax.barh(np.arange(len(counts)), counts, color=gold)
    ax.set_yticks(np.arange(len(counts)), [f"prev {s}: actual {a}, top1 {p}" for s, a, p in swaps], fontsize=9)
    for i, count in enumerate(counts):
        ax.text(count, i, f" {count}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(title="H. Frequent rank-2 mistakes | F2+", xlabel="Number of decisions")
    ax.set_xlim(0, max(counts.max(initial=0) * 1.17, 1))

    ax = axes[2, 2]
    masks = (np.ones(len(stats["ranks"]), dtype=bool), ~stats["later"], stats["later"])
    for i, (cutoff, color) in enumerate(((1, blue), (2, gold))):
        values = [(stats["ranks"][mask] <= cutoff).mean() for mask in masks]
        positions = np.arange(3) + (i - .5) * .34
        ax.bar(positions, values, width=.32, color=color, label=f"Top-{cutoff}")
        for x, value in zip(positions, values):
            ax.text(x, value + .01, f"{value:.1%}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(3), [f"{name}\nn={mask.sum():,}" for name, mask in zip(("All", "F1", "F2+"), masks)])
    ax.set(title="I. Accuracy by fixation stage", ylabel="Accuracy", ylim=(0, 1.08))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=8, loc="lower right")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("In-sample teacher forcing; best seed by saved fitting objective. Positive residual = underprediction.\n"
                  "F2+ excludes first fixations. Visited = fixated earlier in the same trial. Empirical modes use the same data and more flexibility; not an accuracy ceiling.", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {output}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20")
    parser.add_argument("--results-dir", type=Path, default=diagnostic.DEFAULT_RESULTS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=diagnostic.DEFAULT_FIGURES)
    args = parser.parse_args(argv)
    best = diagnostic._load_results(args.results_dir / args.dataset)[0]
    geometry = make_geometry(best["config"]["task"]["scale"])
    model = parse_model_config(best["config"]["model"])
    data = diagnostic.load_data(args.data_dir / f"{args.dataset}.joblib", geometry, model)
    if best["dataset"] != args.dataset or not np.array_equal(data.trial_ids, best["trial_ids"]):
        raise ValueError("Dataset/trial IDs do not match the saved fit.")
    run = run_model(data, geometry, model, diagnostic._params(best))
    if abs(run.score.exploration_nll - diagnostic._nll(best)) >= 1e-8:
        raise ValueError("Replay NLL differs from the saved fit.")
    stats = analyze_transitions(data, run.fixation_probabilities, geometry)
    print(f"{args.dataset}, seed={best['fit_seed']}, NLL={run.score.exploration_nll:.9f}")
    print_findings(stats)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    context = f"{args.dataset} | seed={best['fit_seed']} | {data.trial_count:,} trials | {len(stats['ranks']):,} decisions"
    plot_transitions(stats, args.output_dir / args.dataset / "transition_diagnostics.png", context)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
