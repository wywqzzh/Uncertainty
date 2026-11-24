"""Uniformize unfixated terminal beliefs to diagnose validation choice errors.

No refitting or replay: other terminal beliefs and every fitted parameter stay fixed.
Trying individual nodes is an outcome-aware sensitivity analysis, not a new policy.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import load_fitted_model
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import checkpoint_path
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import OUTPUT


@torch.no_grad()
def choice_logits(model, belief):
    tensor = torch.as_tensor(belief, dtype=torch.float64)
    rewards = model.path_rewards.reward_distributions(tensor)
    return (model.path_score(rewards) / model.choice_temperature).numpy()


def strict_hit(logits, choices):
    """Require the observed path to win, without numerical or exact ties."""
    labels = np.broadcast_to(choices, logits.shape[:-1])
    score = np.take_along_axis(logits, labels[..., None], axis=-1)[..., 0]
    others = np.where(np.arange(8) == labels[..., None], -np.inf, logits)
    return score > others.max(-1) + 1e-10


def collect(model, geometry, record, checkpoint):
    tables, replacements = [], []
    joint = record["config"]["model"]["joint_contrast"]
    paths = geometry.paths - 1
    membership = np.zeros((8, 14), dtype=bool)
    membership[np.arange(8)[:, None], paths] = True
    for dataset, contrast in zip(joint["datasets"], joint["contrasts"]):
        metrics = record["validation"]["conditions"][dataset]
        frame = joblib.load(DATASET_PATHS[dataset]).set_index("trial_uid", verify_integrity=True)
        frame = frame.loc[metrics["trial_ids"]]
        assert frame.choice_valid.all()
        np.testing.assert_array_equal(np.sort(frame.index), np.sort(record["split"][dataset]["validation"]))
        lengths = frame.fixation_seq.map(len).to_numpy()
        np.testing.assert_array_equal(lengths, metrics["trial_fixation_count"])
        prediction = joblib.load(checkpoint.parent / "validation" / dataset / "prediction.joblib")
        belief = prediction.beliefs[np.arange(len(frame)), lengths].copy()
        original = choice_logits(model, belief)
        np.testing.assert_allclose(torch.from_numpy(original).softmax(-1).numpy(),
                                   prediction.choice_probabilities, atol=1e-12, rtol=0)
        chosen = (np.stack(frame.chosen_path)[:, None] == geometry.paths).all(-1).argmax(-1)
        predicted = prediction.choice_probabilities.argmax(-1)
        correct = predicted == chosen
        np.testing.assert_array_equal(correct, metrics["trial_choice_hits1"])
        visited = np.zeros((len(frame), 14), dtype=bool)
        for i, sequence in enumerate(frame.fixation_seq):
            visited[i, np.asarray(sequence, dtype=int) - 1] = True

        # All 14 single-node interventions; visited-node results are excluded below.
        single = np.empty((len(frame), 14, 8), dtype=np.float64)
        for start in range(0, len(frame), 128):
            batch = belief[start:start + 128]
            variants = np.repeat(batch[:, None], 14, axis=1)
            variants[:, np.arange(14), np.arange(14)] = 1 / 6
            single[start:start + len(batch)] = choice_logits(model, variants)
        single_correct = strict_hit(single, chosen[:, None]) & ~visited
        competitor_nodes = membership[predicted] & ~membership[chosen] & ~visited
        competitor_correct = single_correct & competitor_nodes

        uniform = belief.copy()
        uniform[~visited] = 1 / 6
        all_logits = choice_logits(model, uniform)
        all_predicted = all_logits.argmax(-1)
        all_correct = all_predicted == chosen
        all_strict_correct = strict_hit(all_logits, chosen)
        ordered = np.sort(all_logits, axis=-1)
        tied = ordered[:, -1] - ordered[:, -2] <= 1e-10
        winners = all_logits.max(-1, keepdims=True) - all_logits <= 1e-10
        chosen_wins = winners[np.arange(len(frame)), chosen]
        tie_credit = chosen_wins / winners.sum(-1)
        actual_reward = np.stack(frame.node_values)[:, paths].sum(-1)
        monkey_optimal = actual_reward[np.arange(len(frame)), chosen] == actual_reward.max(-1)
        rescue_nodes = [";".join(map(str, np.flatnonzero(mask) + 1)) for mask in single_correct]
        competitor_rescue_nodes = [";".join(map(str, np.flatnonzero(mask) + 1)) for mask in competitor_correct]
        tables.append(pd.DataFrame(dict(
            dataset=dataset, contrast=str(contrast), trial_uid=frame.index,
            fixations=lengths, chosen_path=chosen + 1, predicted_path=predicted + 1,
            monkey_optimal=monkey_optimal, original_correct=correct,
            unvisited_nodes=(~visited).sum(-1), competitor_unvisited_nodes=competitor_nodes.sum(-1),
            single_uniform_correct=single_correct.any(-1),
            competitor_uniform_correct=competitor_correct.any(-1),
            single_rescue_nodes=rescue_nodes, competitor_rescue_nodes=competitor_rescue_nodes,
            all_uniform_predicted_path=all_predicted + 1, all_uniform_correct=all_correct,
            all_uniform_strict_correct=all_strict_correct, all_uniform_tied=tied,
            all_uniform_chosen_is_maximum=chosen_wins, all_uniform_tie_credit=tie_credit,
            original_chosen_probability=prediction.choice_probabilities[np.arange(len(frame)), chosen],
            all_uniform_chosen_probability=torch.from_numpy(all_logits).softmax(-1).numpy()[np.arange(len(frame)), chosen],
        )))
        trial, node = np.where(~visited)
        replacements.append(pd.DataFrame(dict(
            dataset=dataset, contrast=str(contrast), trial_uid=frame.index.to_numpy()[trial],
            replaced_node=node + 1, on_predicted_only_path=competitor_nodes[trial, node],
            original_correct=correct[trial], corrected=single_correct[trial, node],
            original_predicted_logit=original[trial, predicted[trial]],
            replaced_predicted_logit=single[trial, node, predicted[trial]],
            original_chosen_logit=original[trial, chosen[trial]],
            replaced_chosen_logit=single[trial, node, chosen[trial]],
            original_node_mean=belief[trial, node] @ np.arange(1, 7),
            original_node_certainty=1 + (belief[trial, node] * np.log(np.maximum(belief[trial, node], 1e-300))).sum(-1) / np.log(6),
        )))
        print(f"Checked {dataset}: {len(frame)} validation trials", flush=True)
    return pd.concat(tables, ignore_index=True), pd.concat(replacements, ignore_index=True)


def summarize(trials):
    rows = []
    groups = list(trials.groupby("contrast", sort=False)) + [("all", trials)]
    for contrast, frame in groups:
        errors = frame[~frame.original_correct]
        nonoptimal_errors = errors[~errors.monkey_optimal]
        rows.append(dict(
            contrast=contrast, trials=len(frame), errors=len(errors),
            errors_with_competitor_unvisited=int((errors.competitor_unvisited_nodes > 0).sum()),
            competitor_node_rescues=int(errors.competitor_uniform_correct.sum()),
            competitor_rescue_fraction=errors.competitor_uniform_correct.mean(),
            any_single_node_rescues=int(errors.single_uniform_correct.sum()),
            any_single_rescue_fraction=errors.single_uniform_correct.mean(),
            all_unvisited_rescues=int(errors.all_uniform_strict_correct.sum()),
            all_unvisited_rescue_fraction=errors.all_uniform_strict_correct.mean(),
            all_unvisited_breaks=int((frame.original_correct & ~frame.all_uniform_correct).sum()),
            all_unvisited_definite_breaks=int((frame.original_correct & ~frame.all_uniform_chosen_is_maximum).sum()),
            original_accuracy=frame.original_correct.mean(),
            all_unvisited_accuracy=frame.all_uniform_correct.mean(),
            all_unvisited_accuracy_strict=frame.all_uniform_strict_correct.mean(),
            all_unvisited_accuracy_tie_split=frame.all_uniform_tie_credit.mean(),
            all_unvisited_ties=int(frame.all_uniform_tied.sum()),
            nonoptimal_errors=len(nonoptimal_errors),
            nonoptimal_competitor_rescues=int(nonoptimal_errors.competitor_uniform_correct.sum()),
        ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("xixi_bhv", "yaya_mvb"), default="xixi_bhv")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = checkpoint_path(OUTPUT, args.group, True)
    model, geometry, record = load_fitted_model(checkpoint, "cpu")
    trials, nodes = collect(model, geometry, record, checkpoint)
    summary = summarize(trials)
    output = OUTPUT / "summary" / f"peripheral_choice_{args.group}"
    output.mkdir(parents=True, exist_ok=True)
    trials.to_csv(output / "trials.csv", index=False)
    nodes.to_csv(output / "node_interventions.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    metadata = dict(
        model="Mean–entropy choice, no acceptance", checkpoint=str(checkpoint), subset="validation",
        intervention="Replace terminal belief with 1/6 over node rewards 1..6. Other terminal beliefs and parameters remain fixed.",
        competitor_node="Unfixated node on original top-1 path but not on the monkey's chosen path; reset one node at a time.",
        single_node="Any unfixated node; reset one node at a time and check if at least one intervention recovers the monkey's path.",
        all_unvisited="Same rule for every trial, without using its label: reset all unfixated nodes together.",
        ties="Uniformization can produce exact path-score ties. Top-1 argmax depends on index; also report strict wins, definite losses and uniform tie-split credit. Rescue counts exclude ties.",
        correction="Original top-1 wrong and counterfactual chosen logit exceeds every other logit by >1e-10; no numerical tie counted as a rescue.",
        denominator="All originally mispredicted trials of each condition, not just nonoptimal monkey choices or short trials.",
        limitations="Outcome-aware single-node sensitivity, not a deployable correction or causal evidence for monkey perception. Uniformizing removes legitimate peripheral and central-view information too. No replay, fitting, or TEST access.",
        entropy_weight=float(model.entropy_weight), choice_temperature=float(model.choice_temperature),
        refitted=False, test_evaluated=False,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(summary.to_string(index=False), flush=True)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
