"""Compare three decision accuracies from saved validation predictions only."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

from uncertainty.paths import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from uncertainty.data.datasets import load_dataset, path_targets

MODELS = (
    ("posterior", "Posterior probability", "#0072B2", "o"),
    ("path_entropy", "Mean–entropy", "#D55E00", "s"),
    ("depth_weights", "Depth weights", "#009E73", "^"),
    ("node_weights", "14-node weights", "#CC79A7", "D"),
)
CONDITIONS = ("No mask", "1", "0.25", "0.125", "0.0625")


def collect():
    rows, sources, trial_sets, confusion = [], [], {}, []
    for monkey in ("xixi", "yaya"):
        for model, label, _, _ in MODELS:
            for partition in ("no_mask", "mask"):
                if model == "posterior":
                    folder = (
                        ROOT
                        / "exploration/bayesian_dynamic_decision_posterior_two_confirmation"
                        / monkey
                        / partition
                    )
                else:
                    folder = (
                        ROOT
                        / "exploration/bayesian_dynamic_decision_choice_confirmation_standard"
                        / monkey
                        / partition
                        / model
                    )
                record = joblib.load(folder / "fit.joblib")
                if model == "posterior":
                    assert record["config"]["model"]["path_confidence"]["include_confidence"] is False
                sources.append(
                    dict(
                        monkey=monkey,
                        model=model,
                        checkpoint=str(folder / "fit.joblib"),
                        best_epoch=record["best_epoch"],
                        epochs=record["epochs"],
                    )
                )
                for dataset, expected in record["validation"]["conditions"].items():
                    data = load_dataset(
                        dataset,
                        record["config"],
                        split={"validation": record["split"][dataset]["validation"]},
                    )
                    trials = data["subsets"]["validation"]["trials"]
                    key = (monkey, dataset)
                    signature = (trials.trial_ids, trials.lengths, trials.fixations)
                    if key in trial_sets:
                        for actual, previous in zip(signature, trial_sets[key]):
                            np.testing.assert_array_equal(actual, previous)
                    else:
                        trial_sets[key] = signature
                    prediction = joblib.load(folder / "validation" / dataset / "prediction.joblib")
                    probability = prediction.fixation_probabilities
                    assert probability.shape == (*trials.fixations.shape, 14)
                    np.testing.assert_allclose(probability.sum(-1), 1.0, atol=1e-12)
                    active = np.arange(trials.max_fixations)[None] < trials.lengths[:, None]
                    hit = (probability.argmax(-1) == trials.fixations - 1) & active
                    order = np.argsort(-probability, axis=-1, kind="stable")
                    hit2 = (order[..., :2] == (trials.fixations - 1)[..., None]).any(-1) & active
                    np.testing.assert_allclose(
                        hit.sum() / active.sum(), expected["fixation_top1"], atol=1e-12
                    )
                    np.testing.assert_allclose(
                        hit2.sum() / active.sum(), expected["fixation_top2"], atol=1e-12
                    )
                    contrast = dataset.split("-c")[1].split("_")[0] if "-c" in dataset else "No mask"
                    states = np.arange(trials.max_fixations + 1)[None]
                    stop_active = states <= trials.lengths[:, None]
                    terminal = states == trials.lengths[:, None]
                    stop_hit = (prediction.stop_probabilities.argmax(-1) == terminal) & stop_active
                    choice_hit = prediction.choice_probabilities.argmax(-1) == path_targets(
                        trials, data["geometry"]
                    )
                    np.testing.assert_allclose(
                        stop_hit.sum() / stop_active.sum(), expected["stop_top1"], atol=1e-12
                    )
                    np.testing.assert_allclose(choice_hit.mean(), expected["choice_top1"], atol=1e-12)
                    matrix = np.zeros((2, 2), dtype=int)
                    np.add.at(
                        matrix,
                        (
                            terminal[stop_active].astype(int),
                            prediction.stop_probabilities.argmax(-1)[stop_active],
                        ),
                        1,
                    )
                    assert matrix.sum() == int(stop_active.sum())
                    for actual in range(2):
                        for predicted in range(2):
                            support = int(matrix[actual].sum())
                            confusion.append(
                                dict(
                                    monkey=monkey,
                                    contrast=contrast,
                                    dataset=dataset,
                                    model=model,
                                    actual=actual,
                                    predicted=predicted,
                                    count=int(matrix[actual, predicted]),
                                    support=support,
                                    proportion=(
                                        float(matrix[actual, predicted] / support) if support else np.nan
                                    ),
                                )
                            )
                    series = (
                        ("fixation", active.sum(0), hit.sum(0), 1),
                        ("fixation_top2", active.sum(0), hit2.sum(0), 1),
                        ("choice", terminal.sum(0), (terminal & choice_hit[:, None]).sum(0), 0),
                    )
                    for metric, counts, correct, offset in series:
                        for index, count in enumerate(counts):
                            if count:
                                rows.append(
                                    dict(
                                        monkey=monkey,
                                        contrast=contrast,
                                        dataset=dataset,
                                        model=model,
                                        model_label=label,
                                        metric=metric,
                                        step=index + offset,
                                        n_trials=int(count),
                                        n_correct=int(correct[index]),
                                        accuracy=float(correct[index] / count),
                                    )
                                )
    return pd.DataFrame(rows), sources, pd.DataFrame(confusion)


def plot(table, output, metric):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    table = table[table.metric == metric]
    label, xlabel, filename = {
        "fixation": ("Fixation Top1 accuracy", "Fixation number", "1.1_fixation_top1_by_step"),
        "fixation_top2": ("Fixation Top2 accuracy", "Fixation number", "1.2_fixation_top2_by_step"),
    }[metric]
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5), sharey=True, layout="constrained")
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            panel = table[(table.monkey == monkey) & (table.contrast == condition)]
            for model, model_label, color, marker in MODELS:
                points = panel[panel.model == model].set_index("step").sort_index()
                # Do not connect across fixation lengths with no trials.
                points = points.reindex(range(int(panel.step.min()), int(panel.step.max()) + 1))
                ax.plot(
                    points.index,
                    points.accuracy,
                    color=color,
                    marker=marker,
                    ms=3,
                    lw=1.5,
                    label=model_label,
                    alpha=0.9,
                )
            ax.set_ylim(0, 1)
            ax.set_xlim(panel.step.min() - 0.4, panel.step.max() + 0.4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color=".91", lw=0.7)
            if row == 0:
                ax.set_title("No mask" if condition == "No mask" else f"Contrast {condition}")
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\n{label}")
            if row == 1:
                ax.set_xlabel(xlabel)
    axes[0, 0].legend(
        loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=9, handlelength=1.8
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{filename}.{suffix}", dpi=240)
    plt.close(fig)


def save(fig, output, name):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=240)
    plt.close(fig)


def plot_summary(summary, output, fixation):
    metrics = ("fixation", "fixation_top2") if fixation else ("choice",)
    fig, axes = plt.subplots(
        len(metrics),
        2,
        figsize=(11, 7.3 if fixation else 4.6),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    for row, metric in enumerate(metrics):
        for col, monkey in enumerate(("xixi", "yaya")):
            ax = axes[row, col]
            for model, label, color, marker in MODELS:
                points = (
                    summary[
                        (summary.monkey == monkey) & (summary.model == model) & (summary.metric == metric)
                    ]
                    .set_index("contrast")
                    .reindex(CONDITIONS)
                )
                ax.plot(range(5), points.accuracy, color=color, marker=marker, ms=5, lw=1.7, label=label)
            ax.set(xticks=range(5), xticklabels=CONDITIONS, ylim=(0, 1))
            if row == 0:
                ax.set_title(monkey.capitalize())
            if row == len(metrics) - 1:
                ax.set_xlabel("Condition")
            if col == 0:
                ax.set_ylabel(
                    {
                        "fixation": "Fixation Top1 accuracy",
                        "fixation_top2": "Fixation Top2 accuracy",
                        "choice": "Choice Top1 accuracy",
                    }[metric]
                )
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color=".91", lw=0.7)
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=9)
    save(
        fig, output, "1.3_fixation_accuracy_by_condition" if fixation else "2_choice_accuracy_by_condition"
    )


def plot_confusion(table, output, model, label, index):
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.5), layout="constrained")
    for row, monkey in enumerate(("xixi", "yaya")):
        for col, condition in enumerate(CONDITIONS):
            ax = axes[row, col]
            panel = table[(table.model == model) & (table.monkey == monkey) & (table.contrast == condition)]
            matrix = panel.pivot(index="actual", columns="predicted", values="proportion").to_numpy()
            im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
            for actual in range(2):
                for predicted in range(2):
                    ax.text(
                        predicted,
                        actual,
                        f"{matrix[actual, predicted]:.3f}",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white" if matrix[actual, predicted] > 0.55 else "#222222",
                    )
            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["Continue", "STOP"],
                yticklabels=["Continue", "STOP"],
            )
            if row == 0:
                ax.set_title("No mask" if condition == "No mask" else f"Contrast {condition}")
            if row == 1:
                ax.set_xlabel("Predicted")
            if col == 0:
                ax.set_ylabel(f"{monkey.capitalize()}\nObserved")
            ax.tick_params(length=0)
    fig.suptitle(label, fontsize=13)
    bar = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.01)
    bar.set_label("Within observed class")
    save(fig, output, f"3.{index}_stop_confusion_{model}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "exploration/bayesian_dynamic_decision_four_model_comparison"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table, sources, confusion = collect()
    table.to_csv(args.output / "accuracy_by_step.csv", index=False)
    summary = table.groupby(["monkey", "contrast", "model", "metric"], sort=False, as_index=False)[
        ["n_trials", "n_correct"]
    ].sum()
    summary["accuracy"] = summary.n_correct / summary.n_trials
    summary.to_csv(args.output / "accuracy_by_condition.csv", index=False)
    confusion.to_csv(args.output / "stop_confusion.csv", index=False)
    (args.output / "provenance.json").write_text(
        json.dumps(
            dict(
                subset="validation",
                test_evaluated=False,
                sources=sources,
                definition={
                    "fixation": "At fixation k, correct next-node argmax / trials with length >= k; true preceding history.",
                    "stop": "Pool active states t <= length. Observed STOP iff t == length. Confusion rows normalized within observed class; cells show decimal proportions, counts retained in CSV only.",
                    "choice": "For trials ending after t fixations, correct terminal path argmax / trials with length == t. Not intermediate-state choice accuracy.",
                    "summary": "Fixation: total correct / all valid fixation events. Choice: correct terminal choices / all trials. Not an unweighted mean across step accuracies.",
                },
                rendering="All observed steps; no smoothing, pooling, or tail filtering. CSV contains support counts.",
                paired_trials_checked=True,
            ),
            indent=2,
        )
        + "\n"
    )
    for metric in ("fixation", "fixation_top2"):
        plot(table, args.output, metric)
    plot_summary(summary, args.output, fixation=True)
    plot_summary(summary, args.output, fixation=False)
    for index, (model, label, _, _) in enumerate(MODELS, 1):
        plot_confusion(confusion, args.output, model, label, index)
    # Replace only the previous version of this comparison, as requested.
    for name in ("1_fixation_accuracy_by_step", "2_stop_accuracy_by_step", "3_choice_accuracy_by_length"):
        for suffix in ("png", "pdf"):
            (args.output / f"{name}.{suffix}").unlink(missing_ok=True)
    for metric in ("fixation", "stop", "choice"):
        (args.output / f"{metric}_accuracy_by_step.csv").unlink(missing_ok=True)
    print(args.output)
    print(
        table.groupby(["metric", "monkey", "contrast"], sort=False)
        .agg(max_step=("step", "max"), min_count=("n_trials", "min"))
        .to_string()
    )


if __name__ == "__main__":
    main()
