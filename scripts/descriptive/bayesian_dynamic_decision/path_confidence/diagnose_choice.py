"""Decompose validation choice errors by the monkey's objective optimality.

Read saved predictions and per-trial hits only. No fitting, model selection,
simulation or TEST evaluation. Tied maximum-reward paths all count as optimal.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import DATA_DIR, DATASET_PATHS, fit_path
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    OUTPUT, checkpoint_path,
)


def collect(root, group):
    checkpoint = checkpoint_path(root, group, True)
    record = joblib.load(checkpoint)
    paths = make_geometry(**record["config"]["task"]).paths
    joint = record["config"]["model"]["joint_contrast"]
    tables, sources = [], [str(checkpoint)]
    for dataset, contrast in zip(joint["datasets"], joint["contrasts"]):
        baseline_path = fit_path(DATA_DIR, dataset)
        baseline = joblib.load(baseline_path)
        before = baseline["validation"]
        after = record["validation"]["conditions"][dataset]
        for split in ("train", "validation"):
            np.testing.assert_array_equal(baseline["split"][split], record["split"][dataset][split])
        np.testing.assert_array_equal(before["trial_ids"], after["trial_ids"])
        frame = joblib.load(DATASET_PATHS[dataset]).set_index("trial_uid", verify_integrity=True)
        frame = frame.loc[after["trial_ids"]]
        assert frame.choice_valid.all()
        assert set(frame.index) == set(record["split"][dataset]["validation"])

        rewards = np.stack(frame.node_values)[:, paths - 1].sum(-1)
        matches = (np.stack(frame.chosen_path)[:, None] == paths).all(-1)
        np.testing.assert_array_equal(matches.sum(-1), np.ones(len(frame), dtype=int))
        chosen = matches.argmax(-1)
        optimal = rewards == rewards.max(-1, keepdims=True)
        row = np.arange(len(frame))
        prediction_path = checkpoint.parent / "validation" / dataset / "prediction.joblib"
        probability = joblib.load(prediction_path).choice_probabilities
        predicted = np.argsort(-probability, axis=1, kind="stable")[:, 0]
        np.testing.assert_allclose(probability.sum(-1), 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(predicted == chosen, after["trial_choice_hits1"])
        np.testing.assert_allclose(-np.log(probability[row, chosen]), after["trial_choice_nll"],
                                   atol=1e-12, rtol=0)
        for metrics in (before, after):
            np.testing.assert_allclose(np.mean(metrics["trial_choice_hits1"]), metrics["choice_top1"])

        tables.append(pd.DataFrame(dict(
            dataset=dataset, contrast=contrast, trial_uid=frame.index,
            session_id=frame.session_id.to_numpy(), fixations=after["trial_fixation_count"],
            chosen_path_index=chosen, chosen_reward=rewards[row, chosen],
            best_reward=rewards.max(-1), optimal_path_count=optimal.sum(-1),
            monkey_optimal=optimal[row, chosen],
            baseline_correct=before["trial_choice_hits1"], posterior_correct=after["trial_choice_hits1"],
            baseline_chosen_probability=np.exp(-before["trial_choice_nll"]),
            posterior_chosen_probability=probability[row, chosen],
            baseline_choice_nll=before["trial_choice_nll"], posterior_choice_nll=after["trial_choice_nll"],
            posterior_map_optimal=optimal[row, predicted],
            posterior_optimal_probability=(probability * optimal).sum(-1),
        )))
        sources.extend(map(str, (baseline_path, DATASET_PATHS[dataset], prediction_path)))
    return pd.concat(tables, ignore_index=True), sources


def summarize(trials):
    totals, groups = [], []
    for (dataset, contrast), rows in trials.groupby(["dataset", "contrast"], sort=False):
        n = len(rows)
        gap = rows.baseline_correct.mean() - rows.posterior_correct.mean()
        totals.append(dict(
            dataset=dataset, contrast=contrast, trials=n,
            optimal_trials=int(rows.monkey_optimal.sum()),
            nonoptimal_trials=int((~rows.monkey_optimal).sum()),
            monkey_optimal_fraction=rows.monkey_optimal.mean(),
            baseline_accuracy=rows.baseline_correct.mean(), posterior_accuracy=rows.posterior_correct.mean(),
            accuracy_gap_pp=100 * gap,
            posterior_map_optimal_fraction=rows.posterior_map_optimal.mean(),
            posterior_optimal_probability=rows.posterior_optimal_probability.mean(),
        ))
        contribution = 0.0
        for name, mask in (("optimal", rows.monkey_optimal), ("nonoptimal", ~rows.monkey_optimal)):
            part = rows.loc[mask]
            signed_hits = int(part.baseline_correct.sum()) - int(part.posterior_correct.sum())
            contribution += signed_hits / n
            groups.append(dict(
                dataset=dataset, contrast=contrast, group=name, trials=len(part),
                fraction=len(part) / n, baseline_hits=int(part.baseline_correct.sum()),
                posterior_hits=int(part.posterior_correct.sum()),
                baseline_accuracy=part.baseline_correct.mean(), posterior_accuracy=part.posterior_correct.mean(),
                accuracy_gap_pp=100 * (part.baseline_correct.mean() - part.posterior_correct.mean()),
                contribution_to_total_gap_pp=100 * signed_hits / n,
                baseline_chosen_probability=part.baseline_chosen_probability.mean(),
                posterior_chosen_probability=part.posterior_chosen_probability.mean(),
                baseline_choice_nll=part.baseline_choice_nll.mean(),
                posterior_choice_nll=part.posterior_choice_nll.mean(),
                posterior_map_optimal_fraction=part.posterior_map_optimal.mean(),
            ))
        np.testing.assert_allclose(contribution, gap, atol=1e-14, rtol=0)
    return pd.DataFrame(totals), pd.DataFrame(groups)


def plot(totals, groups, output):
    labels = ["No mask" if c == "reference" else c for c in totals.contrast]
    x = np.arange(len(labels))
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4), layout="constrained")
    for axis, name, title in zip(axes[:2], ("optimal", "nonoptimal"),
                                 ("Monkey chose an optimal path", "Monkey chose a nonoptimal path")):
        rows = groups[groups.group == name]
        axis.plot(x, 100 * rows.baseline_accuracy, "o-", color="#0072b2", label="Non-DDM baseline")
        axis.plot(x, 100 * rows.posterior_accuracy, "s--", color="#d55e00", label="Posterior + certainty")
        axis.set(title=title, ylabel="Choice prediction accuracy (%)")
        axis.legend(loc="lower left" if name == "optimal" else "upper right", frameon=False, fontsize=9)
    axes[2].plot(x, 100 * totals.monkey_optimal_fraction, "o-", color="black", label="Monkey")
    axes[2].plot(x, 100 * totals.posterior_map_optimal_fraction, "s--", color="#d55e00", label="Posterior: top-1 path")
    axes[2].plot(x, 100 * totals.posterior_optimal_probability, "^:", color="#d55e00", label="Posterior: probability mass")
    axes[2].set(title="Objective optimality", ylabel="Optimal path fraction / probability (%)")
    axes[2].legend(loc="lower left", frameon=False, fontsize=9)
    for axis in axes:
        axis.set(xticks=x, xticklabels=labels, xlabel="Contrast", ylim=(0, 100))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.18)
    figure.savefig(output / "1_choice_by_optimality.png", dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--group", choices=("xixi_bhv", "yaya_mvb"), default="xixi_bhv")
    args = parser.parse_args()
    trials, sources = collect(args.root, args.group)
    totals, groups = summarize(trials)
    output = args.root / "summary" / f"choice_diagnostic_{args.group}"
    output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output / "trials.csv", index=False)
    totals.to_csv(output / "conditions.csv", index=False)
    groups.to_csv(output / "groups.csv", index=False)
    metadata = dict(
        subset="validation", sources=sources,
        optimality="Chosen reward equals maximum of all eight actual path rewards; ties included.",
        accuracy="Exact path agreement with the monkey; another tied best path is still a prediction error.",
        contribution="Group fraction times (baseline accuracy minus posterior accuracy); signed and additive.",
        probability="Posterior predictions conditioned on real fixation history and real terminal state; not closed-loop simulation.",
        uncertainty="Descriptive observed validation rates; no inferential significance test.",
        limitations="Outcome-defined groups identify where errors occur, not their unique causal mechanism. Baseline fits each condition independently; posterior shares parameters and trains for 500 epochs.",
        refitted=False, test_evaluated=False,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot(totals, groups, output)
    print(totals.to_string(index=False))
    print(groups.to_string(index=False))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
