#!/usr/bin/env python
"""Inspect selected or randomly sampled trials' beliefs and path information."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[3]
for folder in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(folder))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import rankdata

from scripts.descriptive.categorical.fit_multiseed import result_objective
from uncertainty.categorical import CategoricalParams, parse_model_config, prepare_data, run_model, score_model
from uncertainty.categorical.path_information import (
    fill_path_information_batch, information_batch_kernel, node_path_joint_probabilities,
)
from uncertainty.task import make_geometry, prepare_trials


def trial_information(beliefs, paths):
    """Compute native MI and check it against the exact joint distribution."""
    information = np.empty(beliefs.shape[:2])
    native, _ = information_batch_kernel()
    fill_path_information_batch(np.ascontiguousarray(beliefs), information, native)
    path_probabilities = []
    for state, belief in enumerate(beliefs):
        joint = node_path_joint_probabilities(belief, paths)
        marginal = joint.sum(axis=1)
        np.testing.assert_allclose(marginal, np.broadcast_to(marginal[0], marginal.shape), atol=1e-12)
        np.testing.assert_allclose(joint.sum(axis=2), belief, atol=1e-12)
        independent = belief[:, :, None] * marginal[:, None, :]
        contribution = np.zeros_like(joint)
        positive = joint > 0
        contribution[positive] = joint[positive] * np.log(joint[positive] / independent[positive])
        np.testing.assert_allclose(information[state], contribution.sum(axis=(1, 2)) / np.log(8), atol=1e-12)
        path_probabilities.append(marginal[0])
    return information, np.array(path_probabilities)


def plot_trial(row, payload, output):
    configuration = payload["config"]
    geometry = make_geometry(configuration["task"]["scale"])
    model = parse_model_config(configuration["model"])
    params = CategoricalParams(**payload["fit_result"]["params"])
    trial = dict(trial_id=int(row.trial_uid), node_values=row.node_values,
                 fixation_seq=row.fixation_seq, chosen_path=row.chosen_path, optimal_path=row.optimal_path)
    data = prepare_data(prepare_trials([trial], geometry), model)
    run = run_model(data, geometry, model, params)
    np.testing.assert_allclose(run.score.exploration_nll,
                               score_model(data, geometry, model, params).exploration_nll, atol=1e-10, rtol=0)
    beliefs = run.belief_trajectory[0]
    information, path_probabilities = trial_information(beliefs, geometry.paths)
    entropy = run.uncertainty_trajectory[0]
    sequence = list(row.fixation_seq)
    labels = ["Prior", "After center"] + [f"After F{i+1}: node {node}" for i, node in enumerate(sequence)]
    title = f"{payload['dataset']} | trial {row.trial_uid} | fit seed {payload['fit_seed']}"
    subtitle = ("Actual fixations: " + " > ".join(map(str, sequence))
                + f" | chosen path: {tuple(row.chosen_path)} | optimal: {tuple(row.optimal_path)}")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

    columns = min(4, len(labels))
    rows = (len(labels) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 5.6 * rows), squeeze=False, layout="constrained")
    fig.suptitle(title + "\n" + subtitle + "\nBelief probabilities; boxes mark the true value (not an observation)", fontsize=13)
    for state, ax in enumerate(axes.flat):
        if state >= len(labels):
            ax.set_visible(False)
            continue
        heat = ax.imshow(beliefs[state], vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_title(labels[state])
        ax.set_xticks(range(6), model.value_levels.astype(int))
        ax.set_yticks(range(14), range(1, 15))
        ax.set_xlabel("Value category")
        ax.set_ylabel("Node")
        for node, true_value in enumerate(data.value_indices[0]):
            ax.add_patch(Rectangle((true_value - 0.5, node - 0.5), 1, 1, fill=False, edgecolor="#d66700", lw=1.2))
            for value in range(6):
                probability = beliefs[state, node, value]
                ax.text(value, node, f"{probability:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if probability > 0.55 else "#222222")
    fig.colorbar(heat, ax=list(axes.flat), shrink=0.7, label="Belief probability")
    belief_path = output / f"trial_{row.trial_uid}_beliefs.png"
    fig.savefig(belief_path, dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(15, 14), height_ratios=(14, 14, 8), layout="constrained")
    fig.suptitle(title + "\n" + subtitle + f"\nFitted beta_path_information = {params.beta_path_information:g}", fontsize=13)
    panels = [
        (entropy.T, "Node uncertainty: entropy / log(6)", "YlGnBu", 1.0, list(map(str, range(1, 15)))),
        (information.T, "Node / optimal-path mutual information / log(8)", "YlOrRd", max(float(information.max()), 0.001), list(map(str, range(1, 15)))),
        (path_probabilities.T, "Probability of being optimal (ties split uniformly)", "Purples", 1.0,
         ["-".join(map(str, path)) for path in geometry.paths]),
    ]
    for index, (ax, (values, heading, cmap, maximum, ylabels)) in enumerate(zip(axes, panels)):
        heat = ax.imshow(values, vmin=0, vmax=maximum, cmap=cmap, aspect="auto")
        ax.set_title(heading)
        ax.set_yticks(range(len(ylabels)), ylabels)
        ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
        for y in range(values.shape[0]):
            for x in range(values.shape[1]):
                ax.text(x, y, f"{values[y, x]:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if values[y, x] > maximum * 0.6 else "#222222")
        if index < 2:
            for decision, node in enumerate(sequence):
                ax.add_patch(Rectangle((decision + 0.5, node - 1.5), 1, 1,
                                      fill=False, edgecolor="#00a3a3", lw=2))
        fig.colorbar(heat, ax=ax, shrink=0.85)
    axes[0].set_title(panels[0][1] + " | outlined cell = actual NEXT fixation")
    information_path = output / f"trial_{row.trial_uid}_information.png"
    fig.savefig(information_path, dpi=170)
    plt.close(fig)
    print(title, subtitle, sep="\n")
    print("values:", row.node_values, "beta_I:", params.beta_path_information)
    for state, label in enumerate(labels):
        strongest = int(np.argmax(information[state]))
        path = int(np.argmax(path_probabilities[state]))
        next_node = sequence[state - 1] if 1 <= state <= len(sequence) else None
        next_info = information[state, next_node - 1] if next_node else None
        print(f"{label}: mean entropy={entropy[state].mean():.6f}, max MI=node {strongest+1} "
              f"({information[state, strongest]:.6f}), leading path={geometry.paths[path]} "
              f"({path_probabilities[state, path]:.6f}), next={next_node}, next MI={next_info}")
    decisions = np.arange(len(sequence))
    targets = np.array(sequence) - 1
    mi_rank = rankdata(-information[1:-1], axis=1, method="average")[decisions, targets]
    entropy_rank = rankdata(-entropy[1:-1], axis=1, method="average")[decisions, targets]
    print("Actual-node ranks (1=highest; exact ties use average rank):")
    print("MI:", mi_rank, "entropy:", entropy_rank)
    print(f"trial {row.trial_uid}: mean MI rank={mi_rank.mean():.3f}, mean entropy rank={entropy_rank.mean():.3f}")
    print("Native MI / joint marginals / score-replay checks passed.")
    print(belief_path, information_path, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--trial-id", type=int)
    selection.add_argument("--random-trials", type=int, help="Sample this many nonempty fitted trials without replacement.")
    parser.add_argument("--selection-seed", type=int, default=20260907)
    parser.add_argument("--exclude-trials", type=int, nargs="*", default=[])
    parser.add_argument("--experiment-dir", type=Path, default=ROOT / "exploration/categorical_path_information")
    parser.add_argument("--fit-file", type=Path)
    args = parser.parse_args()
    payload = (joblib.load(args.fit_file) if args.fit_file else
               min((joblib.load(path) for path in (args.experiment_dir / "data" / args.dataset).glob("*.joblib")),
                   key=result_objective))
    frame = joblib.load(ROOT / "data/processed" / f"{args.dataset}.joblib")
    frame = frame.loc[frame.choice_valid & frame.trial_uid.isin(payload["trial_ids"])]
    output = args.experiment_dir / "figs" / args.dataset
    if args.random_trials is not None:
        eligible = frame.loc[frame.fixation_seq.map(len).gt(0)
                             & ~frame.trial_uid.isin(args.exclude_trials)].sort_values("trial_uid")
        indices = np.random.default_rng(args.selection_seed).choice(len(eligible), args.random_trials, replace=False)
        selected = eligible.iloc[indices]
        output = output / f"random_trials_seed-{args.selection_seed}"
        print(f"selection seed={args.selection_seed}; eligible={len(eligible)}; excluded={args.exclude_trials}; "
              f"trial IDs={selected.trial_uid.tolist()}", flush=True)
    else:
        trial_id = 1 if args.trial_id is None else args.trial_id
        selected = frame.loc[frame.trial_uid == trial_id]
        if selected.empty:
            raise ValueError("The selected trial was not used by this fit.")
    for _, row in selected.iterrows():
        plot_trial(row, payload, output)


if __name__ == "__main__":
    main()
