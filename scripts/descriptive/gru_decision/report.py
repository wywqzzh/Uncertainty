"""Summarize completed GRU seeds and compare frozen models on identical trials."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from scripts.descriptive.gru_decision.common import (
    CONDITIONS, DATA_DIR, OUTPUT, ROOT, fit_path, load_checkpoint, save_json,
)
from scripts.descriptive.gru_decision.analyze import save_figure

ACCURACIES = ("fixation_top1", "stop_top1", "terminal_stop_top1", "choice_top1")
TITLES = ("Fixation", "STOP", "Terminal STOP", "Choice")


def check_split(left, right):
    for subset in ("train", "validation", "test"):
        if set(left[subset]) != set(right[subset]):
            raise ValueError(f"Frozen baseline has a different {subset} split.")


def report(root, group):
    summary = root / group / "summary"
    selection = json.loads((summary / "selection.json").read_text())
    selected_seed = selection["selected_seed"]
    selected = next(row for row in selection["seeds"] if row["seed"] == selected_seed)
    _, record = load_checkpoint(selected["checkpoint"])
    joint_path = ROOT / "exploration/bayesian_dynamic_decision_race_joint" / group / "forgetting/joint_seed-1234.joblib"
    ddm = joblib.load(joint_path)
    baselines = {}
    for dataset in record["datasets"]:
        baseline = joblib.load(fit_path(DATA_DIR, dataset))
        check_split(record["split"][dataset], baseline["split"])
        check_split(record["split"][dataset], ddm["split"][dataset])
        baselines[dataset] = baseline
    save_json(summary / "comparison_sources.json", dict(
        gru_checkpoint=selected["checkpoint"], selected_by="validation", selected_seed=selected_seed,
        ddm_checkpoint=str(joint_path), ddm_variant="joint forgetting F8-8",
        non_ddm_checkpoints={name: str(fit_path(DATA_DIR, name)) for name in record["datasets"]},
        averaging="Equal conditions; STOP pools valid continue and terminal states within each condition.",
        information="GRU sees full actual rewards; mechanistic models use their observation/belief systems.",
        fit_scope="GRU and DDM jointly fit five conditions; Non-DDM fits conditions separately."))

    for subset in ("validation", "test"):
        metrics_path = summary / f"{subset}_all_seeds.csv"
        if not metrics_path.exists():
            continue
        all_seeds = pd.read_csv(metrics_path)
        rows = []
        for condition, dataset in zip(CONDITIONS, record["datasets"]):
            gru = all_seeds.loc[(all_seeds.dataset == dataset) & (all_seeds.fit_seed == selected_seed)].iloc[0]
            for name, metrics in (("GRU", gru), ("Non-DDM", baselines[dataset][subset]),
                                  ("F8-8 DDM", ddm[subset]["conditions"][dataset])):
                rows.append(dict(model=name, dataset=dataset, condition=condition,
                                 **{key: float(metrics[key]) for key in (*ACCURACIES, "selection_score")}))
        comparisons = pd.DataFrame(rows)
        comparisons.to_csv(summary / f"{subset}_model_comparison.csv", index=False)
        comparisons.groupby("model", sort=False)[[*ACCURACIES, "selection_score"]].mean().to_csv(
            summary / f"{subset}_model_means.csv")

        fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), constrained_layout=True)
        colors = {"GRU": "#cc6677", "Non-DDM": "#4477aa", "F8-8 DDM": "#228833"}
        for ax, key, title in zip(axes, ACCURACIES, TITLES):
            for name, color in colors.items():
                values = comparisons.loc[comparisons.model == name].set_index("condition").loc[list(CONDITIONS), key]
                ax.plot(range(5), values, "o-", ms=4, color=color, label=name)
            ax.set(xticks=range(5), xticklabels=CONDITIONS, title=title, ylim=(0, 1.03), ylabel="Accuracy")
            ax.tick_params(axis="x", rotation=35)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="best", frameon=False, fontsize=8)
        save_figure(fig, summary / f"1.1_{subset}_model_accuracy.png")

        fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), constrained_layout=True)
        for ax, key, title in zip(axes, ACCURACIES, TITLES):
            for seed, data in all_seeds.groupby("fit_seed"):
                values = data.set_index("condition").loc[list(CONDITIONS), key]
                ax.plot(range(5), values, "o-", ms=3, label=str(seed))
            ax.set(xticks=range(5), xticklabels=CONDITIONS, title=title, ylim=(0, 1.03), ylabel="Accuracy")
            ax.tick_params(axis="x", rotation=35)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="best", title="Training seed", frameon=False, fontsize=8)
        save_figure(fig, summary / f"1.2_{subset}_seed_accuracy.png")

        analysis = Path(selected["checkpoint"]).parent / subset
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), constrained_layout=True)
        for ax, condition, dataset in zip(axes, CONDITIONS, record["datasets"]):
            counts = pd.read_csv(analysis / dataset / "figs/fixation_count.csv")
            ax.plot(counts.fixations, counts.real, color=".15", marker="o", ms=2, label="Monkey")
            ax.plot(counts.fixations, counts.simulated, color="#cc6677", marker="o", ms=2, label="GRU")
            ax.set(xlabel="Fixation count", ylabel="Trial proportion", title=condition, ylim=(0, None))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="best", frameon=False, fontsize=8)
        save_figure(fig, summary / f"3.1_{subset}_fixation_count.png")

        per_seed = all_seeds.groupby("fit_seed")[[*ACCURACIES, "selection_score"]].mean()
        per_seed.to_csv(summary / f"{subset}_seed_means.csv")
        print(subset, "selected seed", selected_seed)
        print(comparisons.groupby("model", sort=False)[[*ACCURACIES, "selection_score"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--group", default="xixi_bhv")
    args = parser.parse_args()
    report(args.root, args.group)
