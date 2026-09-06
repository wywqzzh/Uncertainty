#!/usr/bin/env python
"""Test relationship features conditional on an existing fit's fixed belief.

This is an in-sample policy diagnostic, not a new full-model fit. Existing
observation parameters, belief trajectories, and result files remain unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
for directory in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(directory))

from scripts.descriptive.categorical.plot_transition_diagnostics import (
    diagnostic, transition_relations,
)

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from uncertainty.categorical import parse_model_config, run_model
from uncertainty.task import make_geometry


def policy_features(geometry, previous, means, entropy, enabled_biases):
    """Reproduce existing logits, up to a choice-set constant."""
    names = ["beta_value", "beta_uncertainty"]
    columns = [means, entropy]
    candidate_side = geometry.side[1:]
    for bias in enabled_biases:
        if bias == "distance":
            names.append("beta_distance")
            columns.append(-geometry.distances[previous, 1:])
        elif bias == "side":
            names.append("beta_side")
            columns.append(np.broadcast_to(candidate_side - .5, means.shape))
        elif bias == "switch":
            names.append("beta_switch")
            columns.append(np.where(previous[:, None] == 0, 0.,
                                    np.where(candidate_side != geometry.side[previous, None], .5, -.5)))
        elif bias == "class":
            for cls in range(3):
                names.append(f"beta_class{cls + 1}")
                column = (geometry.node_class[1:] == cls).astype(float)
                columns.append(np.broadcast_to(column - column.mean(), means.shape))
        elif bias == "tree":
            names.append("beta_tree")
            columns.append(geometry.tree_distances[previous, 1:])
    features = np.stack(columns, axis=-1)
    features -= features.mean(axis=1, keepdims=True)
    return names, np.ascontiguousarray(features)


def logistic_loss(coefficients, features, targets):
    logits = (features.reshape(-1, features.shape[-1]) @ coefficients).reshape(features.shape[:2])
    nll = np.sum(logsumexp(logits, axis=1) - logits[np.arange(len(targets)), targets])
    residual = softmax(logits, axis=1)
    residual[np.arange(len(targets)), targets] -= 1.
    gradient = features.reshape(-1, features.shape[-1]).T @ residual.ravel()
    return nll / len(targets), gradient / len(targets)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20")
    parser.add_argument("--results-dir", type=Path, default=diagnostic.DEFAULT_RESULTS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=diagnostic.DEFAULT_FIGURES)
    args = parser.parse_args(argv)
    best = diagnostic._load_results(args.results_dir / args.dataset)[0]
    geometry = make_geometry(best["config"]["task"]["scale"])
    config = parse_model_config(best["config"]["model"])
    data = diagnostic.load_data(args.data_dir / f"{args.dataset}.joblib", geometry, config)
    np.testing.assert_array_equal(data.trial_ids, best["trial_ids"])
    params = diagnostic._params(best)
    run = run_model(data, geometry, config, params)
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    previous = np.zeros_like(data.fixations)
    previous[:, 1:] = data.fixations[:, :-1]
    previous = previous[active]
    targets = data.fixations[active] - 1
    names, features = policy_features(geometry, previous, run.value_trajectory[:, 1:-1][active],
                                      run.uncertainty_trajectory[:, 1:-1][active], config.enabled_biases)
    initial = np.array([params.beta_class[int(name[-1]) - 1] if name.startswith("beta_class")
                        else getattr(params, name) for name in names])
    rules = best["config"]["fit"]["parameters"]
    bounds = [rules[name].get("bounds", (rules[name].get("fixed"),) * 2) for name in names]
    original_prob = softmax(features @ initial, axis=1)
    probability_error = np.max(np.abs(original_prob - run.fixation_probabilities[active]))
    nll_error = abs(logistic_loss(initial, features, targets)[0] * len(targets) - run.score.exploration_nll)
    if probability_error >= 1e-12 or nll_error >= 1e-8:
        raise ValueError(f"Policy reproduction failed: P={probability_error}, NLL={nll_error}")
    print(f"{args.dataset}: seed={best['fit_seed']}, N={len(targets)}, "
          f"reproduction errors P={probability_error:.3g}, NLL={nll_error:.3g}", flush=True)

    relation, _ = transition_relations(geometry)
    candidate_relation = relation[previous]
    extras = np.stack([candidate_relation == 5, np.isin(candidate_relation, [3, 4]),
                       candidate_relation == 4], axis=-1).astype(float)
    extras -= extras.mean(axis=1, keepdims=True)
    extra_names = ["Sibling", "Ancestor", "Higher ancestor"]
    # Remove each decision's common logit constant before testing linear redundancy.
    x = features.reshape(-1, len(names))
    y = extras.reshape(-1, 3)
    fitted = x @ np.linalg.lstsq(x, y, rcond=None)[0]
    unexplained = np.sum((y - fitted) ** 2, axis=0) / np.sum(y ** 2, axis=0)
    for name, fraction in zip(extra_names, unexplained):
        print(f"{name}: residual feature energy after existing features = {fraction:.4%}")
    print("Existing feature rank:", np.linalg.matrix_rank(x), "/", len(names), flush=True)

    variants = [("Baseline", ()), ("+Sibling", (0,)), ("+Ancestor", (1,)),
                ("+Both", (0, 1)), ("+Higher", (2,)), ("+Sib+Higher", (0, 2))]
    rows, probabilities = [], []
    baseline_coefficients = initial
    actual_relation = candidate_relation[np.arange(len(targets)), targets]
    for label, indices in variants:
        design = np.concatenate((features, extras[:, :, indices]), axis=-1)
        start = np.r_[baseline_coefficients, np.zeros(len(indices))]
        result = minimize(logistic_loss, start, args=(design, targets), jac=True,
                          method="L-BFGS-B", bounds=bounds + [(-10., 10.)] * len(indices),
                          options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-9, "maxls": 40})
        if not result.success:
            raise RuntimeError(f"{label}: {result.message}")
        if not indices:
            baseline_coefficients = result.x
        prob = softmax(design @ result.x, axis=1)
        order = np.argsort(-prob, axis=1, kind="stable")
        rank = np.argmax(order == targets[:, None], axis=1) + 1
        nll = result.fun * len(targets)
        if nll > logistic_loss(start, design, targets)[0] * len(targets) + 1e-7:
            raise RuntimeError(f"{label}: optimized loss increased")
        probabilities.append(prob)
        rows.append((nll, (rank == 1).mean(), (rank <= 2).mean()))
        print(f"{label}: NLL={nll:.6f}, Top1={rows[-1][1]:.4%}, Top2={rows[-1][2]:.4%}, "
              f"iterations={result.nit}, coefficients={dict(zip(names + [extra_names[i] for i in indices], result.x))}", flush=True)
        for code, name in ((1, "Child"), (3, "Parent"), (4, "Higher ancestor"),
                           (5, "Sibling"), (7, "Cross-tree")):
            mask = actual_relation == code
            later = previous > 0
            print(f"  {name}: conditional Top1={(rank[mask] == 1).mean():.4%}, "
                  f"mean probability mass={np.sum(prob[later] * (candidate_relation[later] == code), axis=1).mean():.4%}")

    rows = np.array(rows)
    labels = [label for label, _ in variants]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    positions = np.arange(len(labels))
    gain = rows[0, 0] - rows[:, 0]
    axes[0, 0].bar(positions, gain, color="#407c91")
    for i, value in enumerate(gain):
        axes[0, 0].text(i, value, f"{value:.1f}", ha="center", va="bottom")
    axes[0, 0].set(title="NLL reduction vs reoptimized baseline", ylabel="NLL reduction", xticks=positions, xticklabels=labels)
    for i, (column, label, color) in enumerate(((1, "Top-1", "#407c91"), (2, "Top-2", "#c79932"))):
        axes[0, 1].bar(positions + (i - .5) * .36, rows[:, column] * 100, .36, label=label, color=color)
    axes[0, 1].set(title="All decisions: prediction accuracy", ylabel="Accuracy (%)", xticks=positions, xticklabels=labels, ylim=(0, 100))
    axes[0, 1].legend()
    relation_labels = ["Parent", "Higher ancestor", "Sibling"]
    codes = [3, 4, 5]
    later = previous > 0
    for i, (label, prob, color) in enumerate((("Observed", None, "#c79932"),
                                             ("Baseline", probabilities[0], "#407c91"),
                                             ("+Both", probabilities[3], "#669455"))):
        shares = [(actual_relation[later] == code).mean() if prob is None else
                  np.sum(prob[later] * (candidate_relation[later] == code), axis=1).mean() for code in codes]
        axes[1, 0].bar(np.arange(3) + (i - 1) * .25, np.array(shares) * 100, .25, label=label, color=color)
    axes[1, 0].set(title="F2+ relationship probability mass", ylabel="Share (%)", xticks=np.arange(3), xticklabels=relation_labels)
    axes[1, 0].legend()
    axes[1, 1].bar(np.arange(3), unexplained * 100, color="#407c91")
    axes[1, 1].set(title="Linear feature non-redundancy", ylabel="Residual feature energy (%)",
                   xticks=np.arange(3), xticklabels=extra_names, ylim=(0, 100))
    for i, value in enumerate(unexplained):
        axes[1, 1].text(i, value * 100, f"{value:.1%}", ha="center", va="bottom")
    fig.suptitle(f"{args.dataset} | fixed belief from seed {best['fit_seed']} | {len(targets):,} predictions")
    fig.supxlabel("In-sample conditional policy fits, not full-model fits. Ancestor includes parent; Higher excludes parent.\n"
                  "Original policy bounds preserved; new relation coefficients bounded [-10, 10]. Gamma penalty is constant.", fontsize=10)
    output = args.output_dir / args.dataset / "tree_expressiveness_diagnostics.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
