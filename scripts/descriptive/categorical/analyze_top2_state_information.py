#!/usr/bin/env python
"""Test whether pre-decision state can reliably rerank the model's top two nodes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[3]
for root in (ROOT, ROOT / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from scripts.descriptive.categorical.fit_multiseed import load_data, select_first_basin
from scripts.descriptive.categorical.plot_diagnostics import _load_results, _params
from uncertainty.categorical import parse_model_config, run_model
from uncertainty.task import make_geometry


FEATURE_NAMES = (
    "model logit gap",
    "seen difference",
    "visit-count difference",
    "recentness difference",
    "exploration phase",
    "best-path membership",
    "path support difference",
    "visited-path progress",
    "entropy diff x path margin",
    "entropy diff x phase",
)

FEATURE_SETS = {
    "Gap only": (0,),
    "+ visit history": (0, 1, 2, 3, 4),
    "+ path state": (0, 5, 6, 7, 8, 9),
    "All state": tuple(range(len(FEATURE_NAMES))),
}


def _fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1e-3):
    """Fit one small standardized logistic model with an analytic gradient."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (x - mean) / scale
    design = np.column_stack((np.ones(len(x)), standardized))

    def objective(weights):
        logits = design @ weights
        loss = np.mean(np.logaddexp(0.0, logits) - y * logits)
        loss += 0.5 * ridge * np.dot(weights[1:], weights[1:])
        gradient = design.T @ (expit(logits) - y) / len(y)
        gradient[1:] += ridge * weights[1:]
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Logistic fit failed: {result.message}")
    return result.x, mean, scale


def _cross_validated_predictions(
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    columns: tuple[int, ...],
):
    probabilities = np.empty(len(target))
    coefficients = []
    selected = features[:, columns]
    for group in np.unique(groups):
        test = groups == group
        weights, mean, scale = _fit_logistic(selected[~test], target[~test])
        probabilities[test] = expit(weights[0] + ((selected[test] - mean) / scale) @ weights[1:])
        coefficients.append(weights[1:])
    return probabilities, np.asarray(coefficients)


def _candidate_path_features(
    candidate: int,
    path_values: np.ndarray,
    best_path: int,
    visited: np.ndarray,
    paths: np.ndarray,
):
    containing = np.flatnonzero(np.any(paths == candidate, axis=1))
    membership = float(np.any(paths[best_path] == candidate))
    support = float(np.max(path_values[containing]))
    progress = max(np.mean(visited[path - 1]) for path in paths[containing])
    return membership, support, progress


def _build_top2_data(data, run, paths: np.ndarray, sessions: np.ndarray):
    rows, labels, groups = [], [], []
    pair_trial, pair_step = [], []
    total_predictions = int(data.lengths.sum())
    for trial in range(data.trial_count):
        visited = np.zeros(14, dtype=bool)
        counts = np.zeros(14, dtype=np.float64)
        last_seen = np.full(14, -1, dtype=np.int64)
        for step in range(int(data.lengths[trial])):
            probability = run.fixation_probabilities[trial, step]
            order = np.argsort(-probability, kind="stable")
            first, second = int(order[0]), int(order[1])
            target = int(data.fixations[trial, step]) - 1
            if target == first or target == second:
                values = run.value_trajectory[trial, step + 1]
                entropy = run.uncertainty_trajectory[trial, step + 1]
                path_values = values[paths - 1].sum(axis=1)
                path_order = np.argsort(-path_values, kind="stable")
                path_margin = float(path_values[path_order[0]] - path_values[path_order[1]])
                first_path = _candidate_path_features(
                    first + 1, path_values, int(path_order[0]), visited, paths,
                )
                second_path = _candidate_path_features(
                    second + 1, path_values, int(path_order[0]), visited, paths,
                )
                lag_first = step - int(last_seen[first]) if last_seen[first] >= 0 else None
                lag_second = step - int(last_seen[second]) if last_seen[second] >= 0 else None
                recent_first = 0.0 if lag_first is None else 1.0 / (1.0 + lag_first)
                recent_second = 0.0 if lag_second is None else 1.0 / (1.0 + lag_second)
                phase = float(np.mean(visited))
                entropy_difference = float(entropy[first] - entropy[second])
                rows.append((
                    float(np.log(probability[first]) - np.log(probability[second])),
                    float(visited[first]) - float(visited[second]),
                    counts[first] - counts[second],
                    recent_first - recent_second,
                    phase,
                    first_path[0] - second_path[0],
                    first_path[1] - second_path[1],
                    first_path[2] - second_path[2],
                    entropy_difference * path_margin,
                    entropy_difference * phase,
                ))
                labels.append(int(target == first))
                groups.append(sessions[trial])
                pair_trial.append(trial)
                pair_step.append(step)
            visited[target] = True
            counts[target] += 1.0
            last_seen[target] = step
    return (
        np.asarray(rows, dtype=np.float64),
        np.asarray(labels, dtype=np.int8),
        np.asarray(groups),
        np.asarray(pair_trial),
        np.asarray(pair_step),
        total_predictions,
    )


def _session_metrics(prediction: np.ndarray, target: np.ndarray, groups: np.ndarray, total_by_group: dict):
    pair_accuracy, overall_accuracy = [], []
    for group in np.unique(groups):
        mask = groups == group
        correct = int(np.sum(prediction[mask] == target[mask]))
        pair_accuracy.append(correct / int(np.sum(mask)))
        overall_accuracy.append(correct / total_by_group[group])
    return np.asarray(pair_accuracy), np.asarray(overall_accuracy)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Xixi_mask_8_mask-20_width-0.050_dedup")
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "exploration/categorical_relations_tree_mi_rank1/data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "exploration/categorical_rank_sweep/figs/top2_state_information.png",
    )
    args = parser.parse_args()

    best = select_first_basin(_load_results(args.results / args.dataset))[0]
    configuration = best["config"]
    rank_lambda = float(configuration["fit"].get("regularization", {}).get("rank_lambda", 0.0))
    geometry = make_geometry(float(configuration["task"]["scale"]))
    model = parse_model_config(configuration["model"])
    data_path = ROOT / "data/processed" / f"{args.dataset}.joblib"
    data = load_data(data_path, geometry, model)
    run = run_model(data, geometry, model, _params(best))
    saved_nll = float(best["fit_result"]["score"]["exploration_nll"])
    if abs(run.score.exploration_nll - saved_nll) >= 1e-8:
        raise ValueError("Replay NLL differs from the selected fit.")

    frame = joblib.load(data_path).loc[lambda table: table["choice_valid"]].set_index("trial_uid")
    aligned = frame.loc[data.trial_ids]
    sessions = aligned["session_id"].astype(str).to_numpy()
    features, target, groups, pair_trial, _, total_predictions = _build_top2_data(
        data, run, geometry.paths, sessions,
    )
    unique_groups = np.unique(groups)
    total_by_group = {
        group: int(np.sum(data.lengths[sessions == group])) for group in unique_groups
    }

    names = ["Current model", *FEATURE_SETS]
    predictions = {"Current model": np.ones(len(target), dtype=np.int8)}
    fold_coefficients = {}
    for name, columns in FEATURE_SETS.items():
        probability, coefficients = _cross_validated_predictions(features, target, groups, columns)
        predictions[name] = (probability >= 0.5).astype(np.int8)
        fold_coefficients[name] = coefficients

    pair_accuracy, overall_accuracy, session_pair, session_overall = {}, {}, {}, {}
    for name in names:
        prediction = predictions[name]
        pair_accuracy[name] = float(np.mean(prediction == target))
        overall_accuracy[name] = float(np.sum(prediction == target) / total_predictions)
        session_pair[name], session_overall[name] = _session_metrics(
            prediction, target, groups, total_by_group,
        )

    baseline = predictions["Current model"]
    all_state = predictions["All state"]
    corrected = int(np.sum((baseline != target) & (all_state == target)))
    broken = int(np.sum((baseline == target) & (all_state != target)))
    session_gain = session_overall["All state"] - session_overall["Current model"]

    print(f"selected fit seed={best['fit_seed']}, objective={best['fit_result']['objective_value']:.6f}")
    print(f"sessions={len(unique_groups)}, decisions={total_predictions}, true-in-top2={len(target)} ({len(target)/total_predictions:.3%})")
    for name in names:
        print(
            f"{name:>18}: top2-pair={pair_accuracy[name]:.4%}, "
            f"overall-top1={overall_accuracy[name]:.4%}"
        )
    print(f"All state corrected={corrected}, broken={broken}, net={corrected-broken}")
    print("All-state overall Top1 gain by held-out session:")
    for group, gain in zip(unique_groups, session_gain):
        print(f"  {group}: {gain:+.4%}")
    coefficient_mean = fold_coefficients["All state"].mean(axis=0)
    coefficient_std = fold_coefficients["All state"].std(axis=0)
    print("All-state standardized coefficients across held-out-session folds:")
    for name, mean, std in zip(FEATURE_NAMES, coefficient_mean, coefficient_std):
        print(f"  {name}: {mean:+.4f} +/- {std:.4f}")

    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    colors = ["#6b7280", "#4f6d8a", "#2a9d8f", "#e9c46a", "#e76f51"]
    x = np.arange(len(names))
    for axis, metric, session_metric, title in (
        (axes[0, 0], overall_accuracy, session_overall, "Overall Top-1 after top-two reranking"),
        (axes[0, 1], pair_accuracy, session_pair, "Accuracy conditional on true node being in top two"),
    ):
        values = [metric[name] for name in names]
        axis.bar(x, values, color=colors, width=0.72)
        for index, name in enumerate(names):
            points = session_metric[name]
            axis.scatter(np.full(len(points), index), points, s=22, color="black", alpha=0.55, zorder=3)
        axis.set_xticks(x, names, rotation=20, ha="right")
        axis.set_ylabel("Accuracy")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)

    comparison_names = list(FEATURE_SETS)
    gain_x = np.arange(len(comparison_names))
    for index, name in enumerate(comparison_names):
        gain = session_overall[name] - session_overall["Current model"]
        axes[1, 0].scatter(np.full(len(gain), index), gain, s=38, color=colors[index + 1])
        axes[1, 0].plot([index - 0.2, index + 0.2], [gain.mean(), gain.mean()], color="black", lw=2)
    axes[1, 0].axhline(0.0, color="black", lw=1)
    axes[1, 0].set_xticks(gain_x, comparison_names, rotation=20, ha="right")
    axes[1, 0].set_ylabel("Held-out session Top-1 gain")
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].set_title("Generalization direction across sessions")
    axes[1, 0].grid(axis="y", alpha=0.2)

    all_coefficients = fold_coefficients["All state"]
    state_names = FEATURE_NAMES[1:]
    coef_mean = all_coefficients[:, 1:].mean(axis=0)
    coef_std = all_coefficients[:, 1:].std(axis=0)
    coef_y = np.arange(len(state_names))
    axes[1, 1].barh(coef_y, coef_mean, xerr=coef_std, color="#457b9d", alpha=0.9)
    axes[1, 1].axvline(0.0, color="black", lw=1)
    axes[1, 1].set_yticks(coef_y, state_names)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Standardized logistic coefficient (mean +/- SD across folds)")
    axes[1, 1].set_title("Which omitted states distinguish the top pair?")
    axes[1, 1].grid(axis="x", alpha=0.2)

    figure.suptitle(
        f"{args.dataset}: held-out-session test of missing top-two state information\n"
        f"best rank-lambda={rank_lambda:g} fit, seed={best['fit_seed']}; "
        f"{len(target):,}/{total_predictions:,} decisions in top-two subset"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)
    plt.close(figure)
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
