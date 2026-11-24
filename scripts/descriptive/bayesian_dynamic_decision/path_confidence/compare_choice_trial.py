"""Compare two retained models on the same observed validation trial, without fitting."""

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
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.special import softmax
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from uncertainty.bayesian_dynamic_decision.path_confidence import PathComparison
from uncertainty.task import make_geometry
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import OUTPUT, checkpoint_path
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import OUTPUT as MEAN_ENTROPY_OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.plot_choice_trials import (
    draw_tree, draw_paths, draw_reward_curves,
)

MODEL_LABELS = ("Posterior + certainty", "Mean–entropy, no acceptance")
ERROR_LABELS = {
    "entropy_penalty": "Entropy penalty reverses the mean ranking",
    "higher_mean": "Higher mean outweighs greater uncertainty",
    "both_favor_prediction": "Higher mean and lower entropy favor the prediction",
}


def select_remaining_errors(group, output, seed=1234):
    """Show distinct score patterns among errors not rescued by uniformization."""
    diagnostic = MEAN_ENTROPY_OUTPUT / "summary" / f"peripheral_choice_{group}" / "trials.csv"
    trials = pd.read_csv(diagnostic)
    remaining = trials[~trials.original_correct & ~trials.single_uniform_correct
                       & ~trials.all_uniform_chosen_is_maximum]
    model, geometry, record = load_fitted_model(checkpoint_path(MEAN_ENTROPY_OUTPUT, group, True), "cpu")
    checkpoint = checkpoint_path(MEAN_ENTROPY_OUTPUT, group, True)
    rows = []
    for dataset, part in remaining.groupby("dataset", sort=False):
        metrics = record["validation"]["conditions"][dataset]
        index = pd.Index(metrics["trial_ids"]).get_indexer(part.trial_uid)
        assert (index >= 0).all()
        frame = joblib.load(DATASET_PATHS[dataset]).set_index("trial_uid", verify_integrity=True)
        frame = frame.loc[part.trial_uid]
        assert frame.choice_valid.all()
        prediction = joblib.load(checkpoint.parent / "validation" / dataset / "prediction.joblib")
        belief = prediction.beliefs[index, part.fixations.to_numpy()]
        with torch.no_grad():
            pmf = model.path_rewards.reward_distributions(torch.from_numpy(belief)).numpy()
        means = pmf @ np.arange(3, 19)
        entropies = -(pmf * np.log(np.maximum(pmf, 1e-300))).sum(-1) / np.log(16)
        expected = softmax((means - float(model.entropy_weight) * entropies) / float(model.choice_temperature), axis=-1)
        np.testing.assert_allclose(expected, prediction.choice_probabilities[index], atol=1e-12, rtol=0)
        for i, item in enumerate(part.itertuples()):
            row = frame.loc[item.trial_uid]
            chosen, predicted = item.chosen_path - 1, item.predicted_path - 1
            rewards = np.asarray(row.node_values)[geometry.paths - 1].sum(-1)
            visited = set(row.fixation_seq)
            if means[i, predicted] < means[i, chosen]:
                case = "entropy_penalty"
            elif entropies[i, predicted] > entropies[i, chosen]:
                case = "higher_mean"
            else:
                case = "both_favor_prediction"
            rows.append(dict(dataset=dataset, contrast=str(item.contrast), trial_uid=item.trial_uid,
                fixations=item.fixations, fixation_sequence=";".join(map(str, row.fixation_seq)),
                chosen_path=chosen + 1, predicted_path=predicted + 1,
                chosen_reward=int(rewards[chosen]), predicted_reward=int(rewards[predicted]),
                chosen_nodes_seen=len(visited.intersection(geometry.paths[chosen])),
                predicted_nodes_seen=len(visited.intersection(geometry.paths[predicted])),
                chosen_mean=means[i, chosen], predicted_mean=means[i, predicted],
                chosen_entropy=entropies[i, chosen], predicted_entropy=entropies[i, predicted],
                chosen_probability=expected[i, chosen], predicted_probability=expected[i, predicted],
                case_type=case))
    screen = pd.DataFrame(rows)
    candidates = screen[screen.contrast.isin(["0.25", "0.125", "0.0625"])
                        & screen.fixations.between(1, 8)
                        & ((screen.chosen_reward - screen.predicted_reward).abs() >= 2)
                        & ~((screen.chosen_nodes_seen == 3) & (screen.predicted_nodes_seen == 3))]
    selected = pd.concat([candidates[candidates.case_type == case].sample(1, random_state=seed)
                          for case in ERROR_LABELS], ignore_index=True)
    candidates.to_csv(output / "remaining_error_candidates.csv", index=False)
    selected.to_csv(output / "selected_remaining_trials.csv", index=False)
    metadata = dict(subset="validation", diagnostic=str(diagnostic), seed=seed,
        remaining_errors=len(remaining), candidate_trials=len(candidates),
        criteria="Wrong no-acceptance model top-1; no unfixated single-node reset gives a strict correct top-1; resetting all unfixated nodes leaves the monkey's path below the maximum. Contrast 0.25/0.125/0.0625, 1–8 fixations, absolute chosen-vs-predicted actual reward difference >=2, not both paths fully fixated.",
        selection="One uniform random trial per score-relation category, seed1234. No filter on the posterior model's correctness.",
        categories=ERROR_LABELS, caveat="Categories describe fitted mean/entropy rankings, not established psychological causes. Failure of this uniformization test does not rule out a perception-model problem.",
        refitted=False, test_evaluated=False)
    (output / "remaining_selection.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(selected.to_string(index=False), flush=True)
    return selected


def select_unvisited_best(group, output, seed=1234):
    """Short, incompletely explored trials that the mean–entropy model gets wrong."""
    posterior = joblib.load(checkpoint_path(OUTPUT, group, True))
    mean_entropy = joblib.load(checkpoint_path(MEAN_ENTROPY_OUTPUT, group, True))
    paths = make_geometry(**posterior["config"]["task"]).paths
    joint = posterior["config"]["model"]["joint_contrast"]
    rows = []
    for dataset, contrast in zip(joint["datasets"], joint["contrasts"]):
        before = posterior["validation"]["conditions"][dataset]
        after = mean_entropy["validation"]["conditions"][dataset]
        np.testing.assert_array_equal(before["trial_ids"], after["trial_ids"])
        frame = joblib.load(DATASET_PATHS[dataset]).set_index("trial_uid", verify_integrity=True)
        frame = frame.loc[before["trial_ids"]]
        assert frame.choice_valid.all()
        for index, (trial_uid, row) in enumerate(frame.iterrows()):
            rewards = np.asarray(row.node_values)[paths - 1].sum(-1)
            chosen = int(np.flatnonzero((paths == row.chosen_path).all(-1)).item())
            best = rewards == rewards.max()
            visited = set(row.fixation_seq)
            coverage = np.array([len(visited.intersection(path)) for path in paths])
            rows.append(dict(dataset=dataset, contrast=str(contrast), trial_uid=int(trial_uid),
                fixations=len(row.fixation_seq), fixation_sequence=";".join(map(str, row.fixation_seq)),
                chosen_path=chosen + 1, best_paths=";".join(str(p + 1) for p in np.flatnonzero(best)),
                chosen_reward=rewards[chosen], best_reward=rewards.max(), reward_gap=rewards.max() - rewards[chosen],
                chosen_nodes_seen=int(coverage[chosen]), best_nodes_seen_max=int(coverage[best].max()),
                posterior_correct=bool(before["trial_choice_hits1"][index]),
                mean_entropy_correct=bool(after["trial_choice_hits1"][index]),
                posterior_chosen_probability=np.exp(-before["trial_choice_nll"][index]),
                mean_entropy_chosen_probability=np.exp(-after["trial_choice_nll"][index])))
    trials = pd.DataFrame(rows)
    incomplete = trials[(trials.reward_gap >= 2) & trials.fixations.between(1, 4)
                        & (trials.best_nodes_seen_max < 3) & ~trials.mean_entropy_correct]
    candidates = incomplete[(incomplete.chosen_nodes_seen == 3) & (incomplete.best_nodes_seen_max == 0)]
    selected = pd.concat([candidates[candidates.contrast == contrast].sample(1, random_state=seed)
                          for contrast in ("0.25", "0.125", "0.0625")], ignore_index=True)
    trials.to_csv(output / "example_screening.csv", index=False)
    candidates.to_csv(output / "unvisited_best_candidates.csv", index=False)
    selected.to_csv(output / "selected_unvisited_trials.csv", index=False)
    metadata = dict(subset="validation", seed=seed, total_trials=len(trials),
        nonoptimal_trials=int((trials.reward_gap > 0).sum()),
        incomplete_error_trials=len(incomplete), incomplete_posterior_hits=int(incomplete.posterior_correct.sum()),
        candidate_trials=len(candidates),
        criteria="1–4 fixations; reward gap >= 2; all chosen-path nodes directly fixated; no node of any objectively best path directly fixated; mean–entropy top-1 WRONG. No filter on posterior correctness.",
        selection="One uniform random candidate per contrast 0.25, 0.125, 0.0625 using seed 1234; no ranking by probability difference.",
        limitation="Outcome-conditioned diagnostic examples, not representative estimates. No direct fixation does not imply no peripheral information. Models have separately fitted beliefs.",
        refitted=False, test_evaluated=False)
    (output / "unvisited_selection.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(selected.to_string(index=False), flush=True)
    return selected


def load_trial(root, group, dataset, trial_uid, row):
    checkpoint = checkpoint_path(root, group, True)
    model, geometry, record = load_fitted_model(checkpoint, "cpu")
    metrics = record["validation"]["conditions"][dataset]
    index = np.flatnonzero(metrics["trial_ids"] == trial_uid).item()
    length = int(metrics["trial_fixation_count"][index])
    assert length == len(row.fixation_seq)
    assert trial_uid in record["split"][dataset]["validation"]
    prediction_path = checkpoint.parent / "validation" / dataset / "prediction.joblib"
    prediction = joblib.load(prediction_path)
    belief = prediction.beliefs[index, length].copy()
    pmf = np.stack([np.convolve(np.convolve(belief[i - 1], belief[j - 1]), belief[k - 1])
                    for i, j, k in geometry.paths])
    mean = pmf @ np.arange(3, 19)
    entropy = -(pmf * np.log(np.maximum(pmf, 1e-300))).sum(-1) / np.log(16)
    probability = prediction.choice_probabilities[index].copy()
    parameters = {}
    if record["config"]["model"]["kind"] == "unified_path":
        parameters = dict(entropy_weight=float(model.entropy_weight),
                          choice_temperature=float(model.choice_temperature))
        expected = softmax((mean - parameters["entropy_weight"] * entropy) / parameters["choice_temperature"])
    else:
        with torch.no_grad():
            expected = PathComparison(geometry.paths)(torch.from_numpy(belief))[0].numpy()
    np.testing.assert_allclose(probability, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pmf.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(probability.sum(), 1, atol=1e-12, rtol=0)
    rewards = np.asarray(row.node_values)[geometry.paths - 1].sum(-1)
    choice = (geometry.paths == row.chosen_path).all(-1).argmax()
    np.testing.assert_allclose(-np.log(probability[choice]), metrics["trial_choice_nll"][index], atol=1e-12)
    return geometry, dict(belief=belief, path_belief=pmf, probability=probability,
        mean=mean, entropy=entropy, choice=int(choice), best=rewards == rewards.max(),
        node_values=np.asarray(row.node_values), sequence=list(map(int, row.fixation_seq)),
        rewards=rewards, stop_probability=float(prediction.stop_probabilities[index, length, 1]),
        parameters=parameters, best_epoch=int(record["best_epoch"]),
        split=record["split"][dataset], checkpoint=str(checkpoint), prediction=str(prediction_path))


def plot_comparison(geometry, examples, dataset, trial_uid, contrast):
    figure = plt.figure(figsize=(33, 17))
    subject = "Xixi" if dataset.startswith("Xixi") else "Yaya"
    condition = "No mask" if contrast == "reference" else f"c={contrast}"
    sequence = examples[0]["sequence"]
    figure.suptitle(f"{subject}  |  {condition}  |  Trial {trial_uid}  |  {len(sequence)} fixations",
                   x=.015, y=.985, ha="left", fontsize=22, weight="bold")
    figure.text(.015, .947, "Observed fixations: " + (" → ".join(map(str, sequence)) or "None"),
                fontsize=17, weight="bold")
    visited = set(sequence)
    coverage = np.array([len(visited.intersection(path)) for path in geometry.paths])
    best_seen = coverage[examples[0]["best"]]
    best_label = str(best_seen[0]) if np.all(best_seen == best_seen[0]) else f"{best_seen.min()}–{best_seen.max()}"
    chosen = examples[0]["choice"]
    gap = examples[0]["rewards"].max() - examples[0]["rewards"][chosen]
    figure.text(.52, .947,
                f"Directly fixated nodes: chosen {coverage[chosen]}/3; best {best_label}/3     |     Reward gap: {gap:g}",
                fontsize=14)
    for label, example, base in zip(MODEL_LABELS, examples, (.535, .095)):
        chosen = example["choice"]
        predicted = int(example["probability"].argmax())
        outcome = "correct" if predicted == chosen else "incorrect"
        figure.text(.015, base + .365, label, fontsize=19, weight="bold")
        figure.text(.355, base + .365,
                    f"Monkey: P{chosen + 1}     |     Top-1: P{predicted + 1} ({outcome})"
                    f"     |     P(monkey choice) = {example['probability'][chosen]:.1%}"
                    f"     |     P(STOP) = {example['stop_probability']:.1%}", fontsize=13)
        tree = figure.add_axes([.012, base - .02, .327, .36])
        draw_tree(tree, geometry, example)
        tree.set_title("Node beliefs", fontsize=14, pad=12)
        labels = figure.add_axes([.355, base, .071, .31])
        heat = figure.add_axes([.43, base, .205, .31])
        curves = figure.add_axes([.667, base, .214, .31])
        probability = figure.add_axes([.91, base, .077, .31])
        image = draw_paths(labels, heat, probability, geometry, example)
        draw_reward_curves(curves, geometry, example, 1.25)
        curves.set_yticks(np.arange(0, 1.01, .2))
        curves.legend(loc="upper right", ncol=2, frameon=False, fontsize=9.5)
        curves.set_title("Path reward distributions", fontsize=14, pad=14)
    color_axis = figure.add_axes([.46, .04, .145, .009])
    figure.colorbar(image, cax=color_axis, orientation="horizontal", label="Belief probability (%)")
    figure.text(.015, .012,
                "Node r / path R: actual reward. Mini-bars: node belief (1–6). Heatmap: probability (%); black box: actual reward. "
                "Each row uses its own fitted terminal belief.", fontsize=11, color="#444444")
    return figure


def save_comparison(geometry, examples, dataset, trial_uid, output, stem):
    tables, nodes = [], []
    for label, example in zip(MODEL_LABELS, examples):
        for p, path in enumerate(geometry.paths):
            tables.append(dict(model=label, path=p + 1, nodes="-".join(map(str, path)),
                actual_reward=example["rewards"][p], mean=example["mean"][p], entropy=example["entropy"][p],
                choice_probability=example["probability"][p], chosen=p == example["choice"],
                objective_best=bool(example["best"][p]),
                **{f"p_{r + 3}": mass for r, mass in enumerate(example["path_belief"][p])}))
        for j, belief in enumerate(example["belief"]):
            nodes.append(dict(model=label, node=j + 1, actual_reward=example["node_values"][j],
                              **{f"p_{v + 1}": mass for v, mass in enumerate(belief)}))
    pd.DataFrame(tables).to_csv(output / f"{stem}_paths.csv", index=False)
    pd.DataFrame(nodes).to_csv(output / f"{stem}_nodes.csv", index=False)
    metadata = dict(dataset=dataset, trial_uid=trial_uid, subset="validation",
        fixation_sequence=examples[0]["sequence"], refitted=False, test_evaluated=False,
        models=[dict(model=label, parameters=example["parameters"], best_epoch=example["best_epoch"],
                     checkpoint=example["checkpoint"], prediction=example["prediction"],
                     chosen_path=example["choice"] + 1, predicted_path=int(example["probability"].argmax()) + 1,
                     stop_probability=example["stop_probability"])
                for label, example in zip(MODEL_LABELS, examples)],
        scope="Full fitted model comparison; not a readout-only ablation. Each model uses its own terminal belief.")
    (output / f"{stem}.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("xixi_bhv", "yaya_mvb"), default="xixi_bhv")
    parser.add_argument("--dataset", default="Xixi_mask_bhv-c0.25_dedup")
    parser.add_argument("--trial", type=int, default=28300)
    parser.add_argument("--all", action="store_true", help="Plot all previously selected trials in selected_trials.csv.")
    parser.add_argument("--unvisited-best", action="store_true",
                        help="Select short trials with an unvisited best path and a wrong mean–entropy prediction.")
    parser.add_argument("--remaining-errors", action="store_true",
                        help="Show errors that cannot be corrected by the saved unfixated-node uniformization checks.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = OUTPUT / "summary" / f"choice_trials_{args.group}"
    output.mkdir(parents=True, exist_ok=True)
    if args.remaining_errors:
        selected = select_remaining_errors(args.group, output)
        pdf_name = "remaining_error_trials.pdf"
    elif args.unvisited_best:
        selected = select_unvisited_best(args.group, output)
        pdf_name = "unvisited_best_trials.pdf"
    else:
        selected = pd.read_csv(output / "selected_trials.csv")
        if not args.all:
            selected = selected[(selected.dataset == args.dataset) & (selected.trial_uid == args.trial)]
        pdf_name = "integrated_trials.pdf" if args.all else f"integrated_trial-{args.trial}.pdf"
    with PdfPages(output / pdf_name) as pdf:
        for item in selected.itertuples():
            dataset, trial_uid = item.dataset, int(item.trial_uid)
            frame = joblib.load(DATASET_PATHS[dataset]).set_index("trial_uid", verify_integrity=True)
            row = frame.loc[trial_uid]
            assert row.choice_valid
            examples = []
            for root in (OUTPUT, MEAN_ENTROPY_OUTPUT):
                geometry, example = load_trial(root, args.group, dataset, trial_uid, row)
                examples.append(example)
            for split in ("train", "validation"):
                np.testing.assert_array_equal(examples[0]["split"][split], examples[1]["split"][split])
            figure = plot_comparison(geometry, examples, dataset, trial_uid, item.contrast)
            if args.remaining_errors:
                assert examples[1]["probability"].argmax() != examples[1]["choice"]
                figure.text(.015, .922, "Unfixated-node uniformization: no single-node or all-node correction", fontsize=12)
                figure.text(.52, .922, ERROR_LABELS[item.case_type], fontsize=13)
            stem = f"integrated_c{item.contrast}_trial-{trial_uid}"
            figure.savefig(output / f"{stem}.png", dpi=180, facecolor="white")
            pdf.savefig(figure, facecolor="white")
            plt.close(figure)
            save_comparison(geometry, examples, dataset, trial_uid, output, stem)
            print(f"Saved {output / (stem + '.png')}", flush=True)


if __name__ == "__main__":
    main()
