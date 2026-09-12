"""Comparable eye/choice metrics and validation-only model selection."""

import numpy as np
from scipy.optimize import minimize

from uncertainty.categorical.decision import path_features, choice_score_gradient


def fit_readout(run, data, geometry):
    """Fit the convex two-parameter readout on frozen TRAIN beliefs only."""
    rows = np.arange(data.trial_count)
    terminal = data.lengths + 1
    features = np.array([path_features(mean, entropy, geometry.paths)
                         for mean, entropy in zip(run.value_trajectory[rows, terminal],
                                                  run.uncertainty_trajectory[rows, terminal])])
    targets = np.array([np.flatnonzero(np.all(geometry.paths == path, axis=1))[0]
                        for path in data.chosen_paths])
    result = minimize(lambda x: choice_score_gradient(features, targets, x),
                      np.zeros(2), jac=True, bounds=[(-100., 100.)] * 2,
                      method="L-BFGS-B", options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
    if not np.isfinite(result.fun):
        raise ValueError("Non-finite frozen choice readout")
    return result


def metrics(run, data, geometry, sessions):
    """Summaries retain trial-level sufficient statistics, not belief trajectories."""
    active = np.arange(data.max_fixations)[None, :] < data.lengths[:, None]
    prob = run.fixation_probabilities
    target = np.maximum(data.fixations - 1, 0)
    order = np.argsort(-prob, axis=2, kind="stable")
    hit1 = (order[:, :, 0] == target) & active
    hit2 = np.any(order[:, :, :2] == target[:, :, None], axis=2) & active
    choice_target = np.array([np.flatnonzero(np.all(geometry.paths == path, axis=1))[0]
                              for path in data.chosen_paths])
    choice = run.choice_probabilities
    choice_order = np.argsort(-choice, axis=1, kind="stable")
    choice1 = choice_order[:, 0] == choice_target
    choice2 = np.any(choice_order[:, :2] == choice_target[:, None], axis=1)
    eye_loss = getattr(run, "fixation_losses", None)
    if eye_loss is None:
        eye_loss = -np.log(np.maximum(np.take_along_axis(prob, target[:, :, None], axis=2)[:, :, 0], 1e-300))
    else:
        eye_loss = eye_loss.copy()
    eye_loss[~active] = 0
    choice_loss = -run.choice_log_probabilities[np.arange(data.trial_count), choice_target]
    step_count = active.sum(axis=0)
    n = int(data.lengths.sum())
    conf = np.zeros((14, 14), dtype=np.int64)
    np.add.at(conf, (target[active], order[:, :, 0][active]), 1)
    choice_conf = np.zeros((8, 8), dtype=np.int64)
    np.add.at(choice_conf, (choice_target, choice_order[:, 0]), 1)
    return {
        "prediction_count": n, "trial_count": data.trial_count,
        "eye_nll": float(run.score.exploration_nll),
        "choice_nll": float(choice_loss.sum()),
        "eye_nll_mean": float(run.score.exploration_nll / n),
        "choice_nll_mean": float(choice_loss.mean()),
        "selection_score": float(run.score.exploration_nll / n + choice_loss.mean()),
        "eye_top1": float(hit1.sum() / n), "eye_top2": float(hit2.sum() / n),
        "choice_top1": float(choice1.mean()), "choice_top2": float(choice2.mean()),
        "step_top1": np.divide(hit1.sum(axis=0), step_count, where=step_count > 0),
        "step_top2": np.divide(hit2.sum(axis=0), step_count, where=step_count > 0),
        "step_count": step_count, "confusion": conf, "choice_confusion": choice_conf,
        "trial_ids": data.trial_ids, "sessions": np.asarray(sessions),
        "trial_eye_nll": eye_loss.sum(axis=1), "trial_choice_nll": choice_loss,
        "trial_prediction_count": data.lengths,
        "trial_eye_hits1": hit1.sum(axis=1), "trial_eye_hits2": hit2.sum(axis=1),
        "trial_choice_hits1": choice1, "trial_choice_hits2": choice2,
    }


def select_main(results):
    """Only validation determines the displayed fit; training basin is separate."""
    finite = [r for r in results if np.isfinite(r["validation"]["selection_score"])]
    lowest = min(r["validation"]["selection_score"] for r in finite)
    tied = [r for r in finite if r["validation"]["selection_score"] <= lowest + 1e-10]
    return min(tied, key=lambda r: (r["fit_result"]["objective_value"], r["fit_seed"]))


def training_basin(results):
    ordered = sorted(results, key=lambda r: r["fit_result"]["objective_value"])
    gaps = np.diff([r["fit_result"]["objective_value"] for r in ordered])
    if not gaps.size:
        return ordered
    median = np.median(gaps)
    limit = max(2., median + 10 * 1.4826 * np.median(np.abs(gaps - median)))
    jumps = np.flatnonzero(gaps > limit)
    return ordered[:int(jumps[0]) + 1] if jumps.size else ordered


def paired_intervals(reference, candidate, draws=2000, seed=20260912):
    """Candidate minus reference; trial bootstrap stratified within observed sessions."""
    if not (np.array_equal(reference["trial_ids"], candidate["trial_ids"])
            and np.array_equal(reference["sessions"], candidate["sessions"])
            and np.array_equal(reference["trial_prediction_count"], candidate["trial_prediction_count"])):
        raise ValueError("Paired comparison requires the same trials and sessions")
    fields = ("trial_eye_hits1", "trial_eye_hits2", "trial_eye_nll",
              "trial_choice_hits1", "trial_choice_hits2", "trial_choice_nll")
    names = ("eye_top1", "eye_top2", "eye_nll_mean", "choice_top1", "choice_top2", "choice_nll_mean")
    difference = np.column_stack([np.asarray(candidate[k], dtype=float) - reference[k] for k in fields])
    values = np.column_stack((difference, reference["trial_prediction_count"]))
    rng = np.random.default_rng(seed)
    sums = np.zeros((draws, 7))
    for session in np.unique(reference["sessions"]):
        group = values[reference["sessions"] == session]
        for start in range(0, draws, 200):
            stop = min(start + 200, draws)
            samples = rng.integers(len(group), size=(stop-start, len(group)))
            sums[start:stop] += group[samples].sum(axis=1)
    estimates = sums[:, :6].copy()
    estimates[:, :3] /= sums[:, 6, None]
    estimates[:, 3:] /= len(values)
    lower, upper = np.quantile(estimates, [.025, .975], axis=0)
    return {name: {"difference": float(candidate[name] - reference[name]),
                   "lower": float(lower[i]), "upper": float(upper[i])}
            for i, name in enumerate(names)}
