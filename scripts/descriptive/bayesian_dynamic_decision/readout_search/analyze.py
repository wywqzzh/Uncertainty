#!/usr/bin/env python
"""Summarize saved readout-search metrics without fitting or evaluating models."""

from __future__ import annotations

import argparse
import csv
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from scripts.descriptive.bayesian_dynamic_decision.common import load_result
from scripts.descriptive.bayesian_dynamic_decision.readout_search.catalog import (
    DATASET, OUTPUT_DIR, result_path, screening_pairs,
)
from scripts.descriptive.bayesian_dynamic_decision.readout_search.information_criteria import (
    FIELDS as CRITERIA_FIELDS, IC_KEYS, LIKELIHOOD_KEYS, PARAMETER_KEYS,
    aggregate_rows, comparison_rows,
)


METRICS = (
    ("selection_score", "Joint score (NLL sum; lower is better)"),
    ("fixation_top1", "Fixation accuracy per event"),
    ("choice_top1", "Choice accuracy per trial"),
    ("terminal_stop_top1", "Terminal STOP accuracy per trial"),
)
BLUE, GOLD, GRAY = "#315b8a", "#b48632", "#50565c"
SUMMARY_FIELDS = [
    "candidate", "fixation", "choice", "seed", "seed_group", "dataset", "result_path",
    "epochs", "best_epoch", "parameter_count", "stop_reason", "fit_seconds", "test_available",
] + [f"{subset}_{key}" for subset in ("train", "validation", "test") for key, _ in METRICS]
COMPLEXITY_FIELDS = ["max_epochs", "k_nominal", *PARAMETER_KEYS, *LIKELIHOOD_KEYS,
                     "train_joint_loglik", "pareto_validation_within_seed", *IC_KEYS]
SUMMARY_FIELDS += COMPLEXITY_FIELDS


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_saved(root, dataset):
    """Use catalog paths to keep each candidate/dataset/seed at one grain."""
    saved = {}
    for directory in sorted((root / "candidates").glob("E*_C*")):
        pair = tuple(directory.name.split("_"))
        for path in sorted((directory / "data" / dataset).glob(f"{dataset}_seed-*.joblib")):
            seed = int(path.stem.rsplit("_seed-", 1)[1])
            result = load_result(result_path(root, pair, seed, dataset))
            saved[pair, seed] = result
    return saved


def summary_rows(root, saved, dataset, discovery_seed, fresh_seeds):
    rows = []
    for (pair, seed), result in sorted(saved.items()):
        group = "discovery" if seed == discovery_seed else "fresh" if seed in fresh_seeds else "other"
        row = dict(candidate="_".join(pair), fixation=pair[0], choice=pair[1], seed=seed,
                   seed_group=group, dataset=dataset,
                   result_path=str(result_path(root, pair, seed, dataset)),
                   epochs=result["epochs"], best_epoch=result["best_epoch"],
                   parameter_count=result["parameter_count"], stop_reason=result["stop_reason"],
                   fit_seconds=result["fit_seconds"], test_available="test" in result)
        for subset in ("train", "validation", "test"):
            row.update({f"{subset}_{key}": result.get(subset, {}).get(key, "") for key, _ in METRICS})
        rows.append(row)
    return rows


def style_axis(axis, percentage=False):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e4e6e8", linewidth=.7, zorder=0)
    axis.set_axisbelow(True)
    if percentage:
        axis.yaxis.set_major_formatter(PercentFormatter(1.))
        axis.set_ylim(0., 1.)
    else:
        axis.set_ylim(bottom=0.)


def save_figure(figure, path):
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def plot_screening(saved, seed, figures):
    items = [(pair, saved[pair, seed]) for pair in screening_pairs() if (pair, seed) in saved]
    if not items:
        return None
    items.sort(key=lambda item: (item[1]["validation"]["selection_score"], item[0]))
    labels = ["_".join(pair) for pair, _ in items]
    colors = [GRAY if pair == ("E0", "C0") else BLUE if pair[1] == "C0" else GOLD for pair, _ in items]
    height = max(8., len(items) * .43 + 3.)
    figure, axes = plt.subplots(2, 2, figsize=(14, height), layout="constrained")
    for axis, (metric, title) in zip(axes.flat, METRICS):
        values = [result["validation"][metric] for _, result in items]
        bars = axis.barh(labels, values, color=colors, height=.68)
        axis.invert_yaxis()
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#e4e6e8", linewidth=.7)
        axis.set_axisbelow(True)
        if metric != "selection_score":
            axis.set_xlim(0., 1.12)
            axis.xaxis.set_major_formatter(PercentFormatter(1.))
            mark_labels = [f"{value:.1%}" for value in values]
        else:
            axis.set_xlim(0., max(values) * 1.17)
            mark_labels = [f"{value:.4f}" for value in values]
        axis.bar_label(bars, labels=mark_labels, padding=3, fontsize=8)
    figure.suptitle(f"Readout screening | validation only | discovery seed {seed}\n"
                   f"{len(items)}/{len(screening_pairs())} saved candidates, ordered by validation score", fontsize=15)
    figure.legend(handles=[Patch(color=GRAY, label="E0_C0 baseline"), Patch(color=BLUE, label="Fixation sweep"),
                           Patch(color=GOLD, label="Choice sweep")], loc="outside lower center", ncol=3, frameon=False)
    path = figures / "1_screening_validation.png"
    save_figure(figure, path)
    return path


def plot_learning(saved, pairs, seed, budget, figures):
    if not any((pair, seed) in saved for pair in pairs):
        return None
    columns = 4
    rows = ceil(len(pairs) / columns)
    score_values = [row[f"{subset}_selection_score"]
                    for pair in pairs if (pair, seed) in saved
                    for row in saved[pair, seed]["history"] for subset in ("train", "validation")]
    figure, axes = plt.subplots(rows, columns, figsize=(16, 2.65 * rows),
                                squeeze=False, sharex=True, sharey=True, layout="constrained")
    for axis, pair in zip(axes.flat, pairs):
        axis.set_title("_".join(pair))
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        style_axis(axis)
        if (pair, seed) not in saved:
            axis.text(.5, .5, "Pending", ha="center", va="center", transform=axis.transAxes, color=GRAY)
            continue
        result = saved[pair, seed]
        history = result["history"]
        epochs = [row["epoch"] for row in history]
        for subset, color, linestyle in (("train", GRAY, "-"), ("validation", BLUE, "--")):
            axis.plot(epochs, [row[f"{subset}_selection_score"] for row in history],
                      color=color, linestyle=linestyle, linewidth=1.3)
        axis.axvline(result["best_epoch"], color=GOLD, linestyle=":", linewidth=1.)
        axis.set_xlim(0, max(budget, max(epochs, default=1)))
    axes[0, 0].set_ylim(0., max(score_values, default=1.) * 1.08)
    for axis in list(axes.flat)[len(pairs):]:
        axis.set_visible(False)
    figure.suptitle(f"Discovery learning curves | seed {seed} | {len(pairs)} candidate configurations", fontsize=15)
    figure.supylabel("Joint score: fixation/event + stopping time/trial + choice/trial")
    figure.legend(handles=[Line2D([], [], color=GRAY, label="Train"),
                           Line2D([], [], color=BLUE, linestyle="--", label="Validation"),
                           Line2D([], [], color=GOLD, linestyle=":", label="Best validation epoch")],
                  loc="outside lower center", ncol=3, frameon=False)
    path = figures / "2_discovery_learning_curves.png"
    save_figure(figure, path)
    return path


def final_test_rows(saved, pairs, discovery_seed, fresh_seeds):
    rows = []
    for pair in pairs:
        for seed in [*fresh_seeds, discovery_seed]:
            result = saved.get((pair, seed))
            if result is None or "test" not in result:
                continue
            rows.append(dict(candidate="_".join(pair), seed=seed,
                             seed_group="discovery" if seed == discovery_seed else "fresh",
                             epochs=result["epochs"], best_epoch=result["best_epoch"],
                             **{key: result["test"][key] for key, _ in METRICS}))
    return rows


def aggregate_test(rows, pairs):
    aggregate = []
    for pair in pairs:
        candidate = "_".join(pair)
        for group in ("fresh", "discovery"):
            selected = [row for row in rows if row["candidate"] == candidate and row["seed_group"] == group]
            if not selected:
                continue
            for metric, _ in METRICS:
                values = [row[metric] for row in selected]
                aggregate.append(dict(candidate=candidate, seed_group=group, metric=metric,
                                      n_seeds=len(values), seeds=";".join(str(row["seed"]) for row in selected),
                                      mean=float(np.mean(values)),
                                      seed_sd=float(np.std(values, ddof=1)) if len(values) > 1 else ""))
    return aggregate


def plot_final_test(rows, aggregate, pairs, discovery_seed, fresh_seeds, figures):
    if not rows:
        return None
    figure, axes = plt.subplots(len(METRICS), 2, figsize=(13, 13), sharey="row", layout="constrained")
    labels, x = ["_".join(pair) for pair in pairs], np.arange(len(pairs))
    for metric_index, (metric, title) in enumerate(METRICS):
        for column, group in enumerate(("fresh", "discovery")):
            axis = axes[metric_index, column]
            counts = []
            for index, candidate in enumerate(labels):
                summary = next((row for row in aggregate if row["candidate"] == candidate
                                and row["seed_group"] == group and row["metric"] == metric), None)
                counts.append(0 if summary is None else summary["n_seeds"])
                if summary is None:
                    continue
                axis.bar(index, summary["mean"], color=BLUE if group == "fresh" else GOLD,
                         alpha=.75, width=.55, zorder=2)
                if summary["seed_sd"] != "":
                    axis.errorbar(index, summary["mean"], yerr=summary["seed_sd"],
                                  color="#222222", capsize=5, linewidth=1.3, zorder=4)
                observations = [row for row in rows if row["candidate"] == candidate and row["seed_group"] == group]
                offsets = np.linspace(-.12, .12, len(observations)) if len(observations) > 1 else [0.]
                axis.scatter([index + offset for offset in offsets], [row[metric] for row in observations],
                             facecolors="white", edgecolors="#222222", s=26, linewidths=.8, zorder=5)
            axis.set_xticks(x, [f"{label}\nn={count}" for label, count in zip(labels, counts)])
            style_axis(axis, percentage=metric != "selection_score")
            if not any(counts):
                axis.text(.5, .5, "No saved test evaluation", ha="center", va="center", transform=axis.transAxes)
            axis.set_ylabel(title)
            if metric_index == 0:
                axis.set_title(f"Fresh seeds: {', '.join(map(str, fresh_seeds))}\nMean ± seed SD" if group == "fresh"
                               else f"Discovery seed {discovery_seed}\nSingle run; separate training budget")
        upper = max(row["mean"] + (row["seed_sd"] if row["seed_sd"] != "" else 0.)
                    for row in aggregate if row["metric"] == metric)
        axes[metric_index, 0].set_ylim(0., max(1., upper * 1.06) if metric != "selection_score" else upper * 1.1)
    figure.suptitle("Frozen architectures | exploratory test results\n"
                   "The test set was inspected historically; it is not a pristine confirmation set", fontsize=15)
    figure.supxlabel("Open circles: saved seed results. Error bars: sample SD across seeds (ddof=1), not confidence intervals.\n"
                     "Missing test results remain missing; this script never evaluates a model.", fontsize=10)
    path = figures / "3_final_test_by_seed.png"
    save_figure(figure, path)
    return path


def plot_complexity(rows, discovery_seed, finalists, figures):
    selected = [row for row in rows if row["seed"] == discovery_seed]
    if not selected:
        return None
    selected.sort(key=lambda row: (row["bic_checkpoint_nominal"], row["candidate"]))
    labels = [row["candidate"] for row in selected]
    colors = [GRAY if row["candidate"] == "E0_C0" else BLUE if row["candidate"] in finalists
              else "#94a7b8" for row in selected]
    figure, axes = plt.subplots(2, 2, figsize=(18, max(10, len(selected) * .51)),
                                layout="constrained")
    bars = axes[0, 0].barh(labels, [row["k_nominal"] for row in selected], color=colors)
    axes[0, 0].bar_label(bars, padding=3, fontsize=8)
    axes[0, 0].set_xlim(0, max(row["k_nominal"] for row in selected) * 1.18)
    axes[0, 0].set_title("Nominal number of trained scalars")
    for row, color in zip(selected, colors):
        axes[0, 1].scatter(row["k_nominal"], row["validation_selection_score"],
                           color=color, s=48, zorder=3)
        if row["candidate"] == "E0_C0" or row["candidate"] in finalists or row["pareto_validation_within_seed"]:
            offset = (5, -16) if row["candidate"] in ("E1_C0", "E6_C0") else (5, 7)
            axes[0, 1].annotate(row["candidate"],
                                (row["k_nominal"], row["validation_selection_score"]),
                                xytext=offset, textcoords="offset points", fontsize=9)
    frontier = sorted((row for row in selected if row["pareto_validation_within_seed"]),
                      key=lambda row: row["k_nominal"])
    axes[0, 1].plot([row["k_nominal"] for row in frontier],
                    [row["validation_selection_score"] for row in frontier],
                    color=BLUE, linestyle="--", alpha=.7, label="Pareto frontier among saved models")
    axes[0, 1].legend(frameon=False, fontsize=9)
    axes[0, 1].set_xlabel("Nominal parameter count")
    axes[0, 1].set_ylabel("Validation score: fixation/event + stop/trial + choice/trial")
    axes[0, 1].set_title("Predictive fit versus parameter count")
    for axis, metric, name in ((axes[1, 0], IC_KEYS[0], "AIC"),
                               (axes[1, 1], IC_KEYS[1], "BIC")):
        axis.barh(labels, [row[f"delta_{metric}_within_seed"] for row in selected], color=colors)
        axis.set_title(f"Nominal {name} formula at saved checkpoint (Δ)")
        axis.set_xlabel(f"Difference from smallest saved {name} value in this seed")
    for axis in (axes[0, 0], axes[1, 0], axes[1, 1]):
        axis.invert_yaxis()
        axis.tick_params(axis="y", labelsize=8)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.2)
        axis.set_axisbelow(True)
    figure.suptitle(f"Parameter-count diagnostics | discovery seed {discovery_seed}", fontsize=15)
    figure.supxlabel(
        f"TRAIN: {selected[0]['train_trials']} trials. Raw sequence log likelihood; all trained scalars counted.\n"
        "Weighted, regularized, validation-selected checkpoints: these IC values are descriptive proxies, "
        "not classical MLE criteria or Bayes factors.", fontsize=10)
    path = figures / "4_parameter_count_and_criteria.png"
    save_figure(figure, path)
    return path


def analyze(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    protocol_path, selection_path = root / "protocol.json", root / "selection.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    dataset = protocol.get("dataset", DATASET)
    discovery_seed, fresh_seeds = protocol.get("screen_seed", 1234), protocol.get("replicate_seeds", [2345, 3456, 4567])
    saved = load_saved(root, dataset)
    rows = summary_rows(root, saved, dataset, discovery_seed, fresh_seeds)
    criteria = comparison_rows(saved, discovery_seed, fresh_seeds)
    criteria_index = {(row["candidate"], row["seed"]): row for row in criteria}
    for row in rows:
        row.update({key: criteria_index[row["candidate"], row["seed"]][key] for key in COMPLEXITY_FIELDS})
    write_csv(root / "summary.csv", rows, SUMMARY_FIELDS)
    write_csv(root / "information_criteria_by_seed.csv", criteria, CRITERIA_FIELDS)
    criterion_summary = aggregate_rows(criteria)
    summary_fields = ["candidate", "seed_group", "max_epochs", "n_seeds", "k_nominal"]
    summary_fields += [f"{metric}_{suffix}" for metric in (*IC_KEYS, *LIKELIHOOD_KEYS)
                       for suffix in ("mean", "seed_sd")]
    write_csv(root / "information_criteria_summary.csv", criterion_summary, summary_fields)
    method = {
        "likelihood": "Sum of raw TRAIN fixation NLL, full stopping-time NLL and choice NLL; no normalization or regularization.",
        "aic_checkpoint_nominal": "2 * train_joint_nll + 2 * k_nominal",
        "bic_checkpoint_nominal": "2 * train_joint_nll + k_nominal * log(train_trials)",
        "n": "Independent unit assumed to be one conditional trial sequence, not one fixation/state; TRAIN only.",
        "k_nominal": "All requires_grad scalars: observation parameters, fixation, STOP MLP, learned time baseline and choice; fixed buffers excluded.",
        "limitations": [
            "The fit minimizes a weighted, regularized objective and selects epochs by validation; it is not unpenalized full-sequence MLE.",
            "Softmax gauges, one-hot/intercept redundancy and neural-network singularities mean the nominal scalar count is not an identifiable or effective degrees of freedom estimate.",
            "These are descriptive checkpoint scores, not classical AIC/BIC evidence, Bayes factors or model posterior probabilities.",
        ],
        "seed_policy": "Report seeds separately; aggregate within the same training budget; seeds are neither extra observations nor posterior draws.",
        "pareto": "A saved model is Pareto efficient within its seed/budget if no other saved model has both no more parameters and no higher validation selection score, with at least one strict improvement.",
        "selection_policy": "Existing validation-based selection is unchanged. No test evaluation is triggered by this analysis.",
        "sources": ["https://stat.ethz.ch/R-manual/R-devel/library/stats/html/AIC.html",
                    "https://jmlr.org/papers/v14/watanabe13a.html"],
    }
    (root / "information_criteria_method.json").write_text(json.dumps(method, indent=2) + "\n")
    figures = root / "figs"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11})
    outputs = []
    cross = [tuple(pair) for pair in selection.get("cross", [])]
    pairs = list(dict.fromkeys([*screening_pairs(), *cross]))
    for path in (plot_screening(saved, discovery_seed, figures),
                 plot_learning(saved, pairs, discovery_seed, protocol.get("screen_epochs", 500), figures)):
        if path is not None:
            outputs.append(path)
    finalists = [tuple(pair) for pair in selection.get("finalists", [])]
    frozen = list(dict.fromkeys([("E0", "C0"), *finalists])) if finalists else []
    test_rows = final_test_rows(saved, frozen, discovery_seed, fresh_seeds)
    aggregate = aggregate_test(test_rows, frozen)
    write_csv(root / "final_test_by_seed.csv", test_rows,
              ["candidate", "seed", "seed_group", "epochs", "best_epoch", *[key for key, _ in METRICS]])
    write_csv(root / "final_test_summary.csv", aggregate,
              ["candidate", "seed_group", "metric", "n_seeds", "seeds", "mean", "seed_sd"])
    test_figure = plot_final_test(test_rows, aggregate, frozen, discovery_seed, fresh_seeds, figures)
    if test_figure is not None:
        outputs.append(test_figure)
    complexity_figure = plot_complexity(criteria, discovery_seed,
                                       {"_".join(pair) for pair in frozen}, figures)
    if complexity_figure is not None:
        outputs.append(complexity_figure)
    metadata = dict(dataset=dataset, protocol_path=str(protocol_path) if protocol_path.exists() else None,
                    selection_path=str(selection_path) if selection_path.exists() else None,
                    result_paths=[row["result_path"] for row in rows], figure_paths=list(map(str, outputs)),
                    test_policy="Saved results only; historically inspected test is exploratory, not pristine.",
                    information_criteria_method=str(root / "information_criteria_method.json"),
                    error_bars="Sample SD across available fresh seeds (ddof=1), not confidence intervals.")
    (root / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"已汇总 {len(rows)} 个保存结果，输出 {root / 'summary.csv'}。")
    print(f"已生成 {len(outputs)} 张图；最终 test 共 {len(test_rows)} 个已有结果，未触发模型评估。")
    if not finalists:
        print("尚无最终入围选择；已完成可用的初筛验证图与学习曲线。")
    elif not test_rows:
        print("入围结构尚无保存的 test 指标；最终 test 图暂不生成。")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="Existing experiment directory containing protocol.json and candidates/.")
    args = parser.parse_args(argv)
    analyze(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
