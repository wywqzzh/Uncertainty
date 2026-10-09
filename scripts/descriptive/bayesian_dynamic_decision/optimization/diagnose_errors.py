#!/usr/bin/env python
"""Diagnose causal history signals in training/validation STOP errors."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit

from uncertainty.bayesian_dynamic_decision import load_fitted_model
from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset, make_tensors, predict


FEATURES = ("elapsed", "leaf", "recent_sweep", "new_complete_path", "same_path_run",
            "parent_child", "side_switch", "current_entropy", "best_path_gap", "belief_change")


def state_table(prediction, trials, geometry):
    means = prediction.beliefs @ np.arange(1., 7.)
    entropy = -(prediction.beliefs * np.log(np.maximum(prediction.beliefs, 1e-300))).sum(-1) / np.log(6.)
    path_means = means[..., geometry.paths - 1].sum(-1)
    ordered = np.sort(path_means, axis=-1)
    rows = []
    for i, length in enumerate(trials.lengths):
        visited = set()
        complete = 0
        for t in range(length + 1):
            prefix = trials.fixations[i, :t]
            previous = int(prefix[-1]) if t else 0
            before = int(prefix[-2]) if t >= 2 else 0
            visited.add(previous)
            covered = sum(set(p).issubset(visited) for p in geometry.paths)
            recent = set(map(int, prefix[-3:]))
            sweep = t >= 3 and len(recent) == 3 and any(recent == set(p) for p in geometry.paths)
            compatible = max(sum(int(n) in p for n in prefix[-3:]) for p in geometry.paths) / 3.
            adjacent = t >= 2 and abs(geometry.tree_distances[before, previous]) == 1
            side_switch = t >= 2 and geometry.side[before] != geometry.side[previous]
            hazard = float(prediction.stop_probabilities[i, t, 1])
            rows.append(dict(trial_id=int(trials.trial_ids[i]), time=t, target=int(t == length),
                             hazard=hazard, logit=np.log(max(hazard, 1e-12)/max(1-hazard, 1e-12)),
                             elapsed=np.log1p(t), leaf=int(previous >= 7), recent_sweep=int(sweep),
                             new_complete_path=int(covered > complete), same_path_run=compatible,
                             parent_child=int(adjacent), side_switch=int(side_switch),
                             current_entropy=float(entropy[i, t, previous-1]) if previous else 1.,
                             best_path_gap=float(ordered[i, t, -1]-ordered[i, t, -2]),
                             belief_change=float(abs(prediction.beliefs[i, t]-prediction.beliefs[i, t-1]).sum()) if t else 0.))
            complete = covered
    return pd.DataFrame(rows)


def fit_residual(train, validation, output):
    center, scale = train[list(FEATURES)].mean(), train[list(FEATURES)].std().clip(lower=1e-6)
    def design(frame):
        x = ((frame[list(FEATURES)]-center)/scale).to_numpy()
        return np.column_stack((np.ones(len(frame)), x))
    x, y, offset = design(train), train.target.to_numpy(), train.logit.to_numpy()
    def objective(weights):
        z = offset + x @ weights
        penalty = .001 * np.dot(weights[1:], weights[1:]) / 2
        value = np.mean(np.logaddexp(0, z)-y*z) + penalty
        gradient = x.T @ (expit(z)-y) / len(y)
        gradient[1:] += .001 * weights[1:]
        return value, gradient
    fitted = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    pd.Series(fitted.x, index=("intercept",)+FEATURES, name="standardized_coefficient").to_csv(output/"residual_coefficients.csv")
    results = []
    for label, frame in (("train", train), ("validation", validation)):
        for kind, z in (("baseline", frame.logit.to_numpy()), ("history_residual", frame.logit.to_numpy()+design(frame)@fitted.x)):
            y = frame.target.to_numpy()
            n = frame.trial_id.nunique()
            results.append(dict(subset=label, model=kind, stopping_time_nll=float(np.sum(np.logaddexp(0,z)-y*z)/n),
                                terminal_top1=float(np.mean(z[y == 1] >= 0)), continue_top1=float(np.mean(z[y == 0] < 0))))
    pd.DataFrame(results).to_csv(output/"residual_comparison.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


def plot_examples(prediction, trials, output):
    terminal = prediction.stop_probabilities[np.arange(len(trials.lengths)), trials.lengths, 1]
    # Show errors and correct examples at comparable lengths, selected on validation only.
    short = np.flatnonzero((trials.lengths >= 3) & (trials.lengths <= 6))
    order = short[np.argsort(terminal[short], kind="stable")]
    indices = np.concatenate((order[:3], order[-3:]))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    records = []
    for ax, index in zip(axes.flat, indices):
        n = trials.lengths[index]
        seq = tuple(map(int, trials.fixations[index, :n]))
        ax.plot(np.arange(n+1), prediction.stop_probabilities[index, :n+1, 1], "o-")
        ax.axhline(.5, color="gray", ls="--")
        ax.set(title=f"Trial {trials.trial_ids[index]}; terminal={terminal[index]:.2f}",
               ylim=(0, 1), xlabel="Completed fixations", ylabel="Stop probability")
        ax.text(.03, .97, f"Fixations: {seq}\nChoice: {tuple(trials.chosen_paths[index])}",
                transform=ax.transAxes, va="top", fontsize=8)
        records.append(dict(trial_id=int(trials.trial_ids[index]), length=int(n), sequence=seq,
                            chosen_path=tuple(trials.chosen_paths[index]), terminal_probability=terminal[index]))
    fig.savefig(output/"error_examples.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(records).to_csv(output/"error_examples.csv", index=False)


def plot_conditional_hazards(groups, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, feature, title in zip(axes, ("leaf", "recent_sweep", "new_complete_path"),
                                  ("Current node is a leaf", "Last three nodes form a path", "New complete path")):
        for value, color in ((0, "#0072B2"), (1, "#D55E00")):
            part = groups.loc[(groups.feature == feature) & (groups.feature_value == value) & (groups.n >= 20)]
            ax.plot(part.time, part.observed, "o-", color=color, label=f"Observed, {value}")
            ax.plot(part.time, part.predicted, "--", color=color, label=f"Predicted, {value}")
        ax.set(title=title, xlabel="Completed fixations", ylabel="Stopping hazard", ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.savefig(output/"conditional_hazards.png", dpi=180)
    plt.close(fig)


def plot_paired_examples(states, reference, output):
    """Reuse reference-selected cases instead of selecting apparent repairs."""
    cases = pd.read_csv(reference/"error_examples.csv")
    baseline = pd.read_csv(reference/"validation_states.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    rows = []
    for ax, case in zip(axes.flat, cases.itertuples()):
        old = baseline.loc[baseline.trial_id == case.trial_id]
        new = states.loc[states.trial_id == case.trial_id]
        ax.plot(old.time, old.hazard, "o--", label="Reference")
        ax.plot(new.time, new.hazard, "o-", label="New model")
        ax.axhline(.5, color="gray", ls="--")
        ax.set(title=f"Trial {case.trial_id}; T={case.length}", xlabel="Completed fixations",
               ylabel="Stop probability", ylim=(0, 1))
        ax.text(.03, .97, f"Fixations: {case.sequence}\nChoice: {case.chosen_path}",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.legend(fontsize=8, loc="lower right")
        rows.append(dict(trial_id=case.trial_id, length=case.length, sequence=case.sequence,
                         chosen_path=case.chosen_path, reference_terminal=old.hazard.iloc[-1],
                         new_terminal=new.hazard.iloc[-1]))
    fig.savefig(output/"paired_error_examples.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output/"paired_error_examples.csv", index=False)


def decision_errors(prediction, trials, geometry, subset, output):
    choices = prediction.choice_probabilities.argmax(-1)
    fixations = prediction.fixation_probabilities.argmax(-1) + 1
    choice_rows, fixation_rows = [], []
    for i, length in enumerate(trials.lengths):
        sequence = trials.fixations[i, :length]
        target = np.flatnonzero((geometry.paths == trials.chosen_paths[i]).all(-1))[0]
        previous = int(sequence[-1]) if length else 0
        path = set(map(int, trials.chosen_paths[i]))
        observed = set(map(int, sequence))
        choice_rows.append(dict(trial_id=int(trials.trial_ids[i]), length=int(length),
                                correct=int(choices[i] == target), predicted_path=int(choices[i]), target_path=int(target),
                                target_probability=prediction.choice_probabilities[i,target],
                                last_in_choice=int(previous in path), complete_choice=int(path.issubset(observed)),
                                observed_choice_nodes=len(path.intersection(observed))))
        observed = set()
        previous = 0
        for t, target in enumerate(sequence):
            transition = "first" if t == 0 else "parent_child" if abs(geometry.tree_distances[previous,target]) == 1 else "same_side" if geometry.side[previous] == geometry.side[target] else "side_switch"
            fixation_rows.append(dict(trial_id=int(trials.trial_ids[i]), time=t, correct=int(fixations[i,t] == target),
                                      target=int(target), predicted=int(fixations[i,t]), transition=transition,
                                      revisit=int(target in observed)))
            observed.add(int(target))
            previous = int(target)
    choice = pd.DataFrame(choice_rows)
    fixation = pd.DataFrame(fixation_rows)
    choice.to_csv(output/f"{subset}_choice_errors.csv",index=False)
    fixation.to_csv(output/f"{subset}_fixation_errors.csv",index=False)
    choice.groupby(["last_in_choice","complete_choice"]).agg(n=("correct","size"), accuracy=("correct","mean")).to_csv(output/f"{subset}_choice_groups.csv")
    fixation.groupby(["transition","revisit"]).agg(n=("correct","size"), accuracy=("correct","mean")).to_csv(output/f"{subset}_fixation_groups.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, help="Reuse error cases from an earlier diagnosis directory.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, geometry, result = load_fitted_model(args.checkpoint, args.device)
    prepared = load_dataset(result["dataset"], result["config"], subsets_to_load=("train", "validation"))
    tensors = make_tensors(prepared, result["config"], args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {}
    for subset in ("train", "validation"):
        prediction = predict(model, tensors[subset], 128)
        trials = prepared["subsets"][subset]["trials"]
        frame = state_table(prediction, trials, geometry)
        decision_errors(prediction, trials, geometry, subset, args.output_dir)
        frame.to_csv(args.output_dir/f"{subset}_states.csv", index=False)
        groups = []
        for feature in ("leaf", "recent_sweep", "new_complete_path", "parent_child", "side_switch"):
            part = frame.groupby(["time", feature]).agg(n=("target","size"), observed=("target","mean"), predicted=("hazard","mean"))
            groups.append(part.reset_index().rename(columns={feature:"feature_value"}).assign(feature=feature))
        groups = pd.concat(groups)
        groups.to_csv(args.output_dir/f"{subset}_conditional_hazards.csv", index=False)
        tables[subset] = frame
        if subset == "validation":
            plot_examples(prediction, trials, args.output_dir)
            plot_conditional_hazards(groups, args.output_dir)
            if args.reference_dir:
                plot_paired_examples(frame, args.reference_dir, args.output_dir)
    fit_residual(tables["train"], tables["validation"], args.output_dir)


if __name__ == "__main__":
    main()
