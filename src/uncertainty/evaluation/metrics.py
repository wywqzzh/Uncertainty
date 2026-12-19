"""Event accuracy, stopping-time and path scores, and equal-session summaries."""

import numpy as np

from uncertainty.data.datasets import path_targets

METRICS = (
    'selection_score',
    'fixation_top1',
    'stop_top1',
    'terminal_stop_top1',
    'choice_top1',
    'fixation_nll_mean',
    'stopping_time_nll_mean',
    'choice_nll_mean',
)


def stop_auc_pairs(
    scores: np.ndarray, stopped: np.ndarray, session: np.ndarray, n_sessions: int
) -> np.ndarray:
    """Count ordered stop/continue pairs by session, crediting ties by one half."""
    pairs = np.zeros((n_sessions, n_sessions), dtype=np.float64)
    stop_scores, stop_sessions = scores[stopped], session[stopped]
    continue_scores, continue_sessions = scores[~stopped], session[~stopped]
    order = np.lexsort((continue_scores, continue_sessions))
    continue_scores, continue_sessions = continue_scores[order], continue_sessions[order]
    starts = np.r_[0, np.flatnonzero(np.diff(continue_sessions)) + 1]
    for start, end in zip(starts, np.r_[starts[1:], len(order)]):
        values = continue_scores[start:end]
        lower = np.searchsorted(values, stop_scores, side="left")
        upper = np.searchsorted(values, stop_scores, side="right")
        pairs[:, continue_sessions[start]] = np.bincount(
            stop_sessions, weights=(lower + upper) / 2, minlength=n_sessions
        )
    return pairs


def _safe_mean(total: float, count: int) -> float:
    return float(total / count) if count else 0.0


def evaluate_prediction(prediction, trials, geometry, sessions) -> dict:
    fixation_active = np.arange(trials.max_fixations)[None, :] < trials.lengths[:, None]
    fixation_target = np.maximum(trials.fixations - 1, 0)
    fixation_probability = prediction.fixation_probabilities
    fixation_order = np.argsort(-fixation_probability, axis=2, kind="stable")
    fixation_hit1 = (fixation_order[:, :, 0] == fixation_target) & fixation_active
    fixation_hit2 = (
        np.any(fixation_order[:, :, :2] == fixation_target[:, :, None], axis=2) & fixation_active
    )
    fixation_loss = -np.log(
        np.maximum(
            np.take_along_axis(fixation_probability, fixation_target[..., None], axis=2)[..., 0], 1e-300
        )
    )
    fixation_loss[~fixation_active] = 0.0

    states = np.arange(trials.max_fixations + 1)[None, :]
    stop_active = states <= trials.lengths[:, None]
    continue_mask = states < trials.lengths[:, None]
    terminal_mask = states == trials.lengths[:, None]
    stop_target = (states == trials.lengths[:, None]).astype(np.int64)
    stop_probability = prediction.stop_probabilities
    stop_order = np.argsort(-stop_probability, axis=2, kind="stable")
    stop_hit1 = (stop_order[:, :, 0] == stop_target) & stop_active
    stop_loss = -np.log(
        np.maximum(np.take_along_axis(stop_probability, stop_target[..., None], axis=2)[..., 0], 1e-300)
    )
    stop_loss[~stop_active] = 0.0

    choice_target = path_targets(trials, geometry)
    choice_order = np.argsort(-prediction.choice_probabilities, axis=1, kind="stable")
    choice_hit1 = choice_order[:, 0] == choice_target
    choice_hit2 = np.any(choice_order[:, :2] == choice_target[:, None], axis=1)
    choice_loss = -prediction.choice_log_probabilities[np.arange(trials.trial_count), choice_target]

    fixation_step_count = fixation_active.sum(axis=0)
    stop_step_count = stop_active.sum(axis=0)
    fixation_count = int(trials.lengths.sum())
    stop_count = int((trials.lengths + 1).sum())
    continue_count = int(continue_mask.sum())
    terminal_stop_count = int(terminal_mask.sum())
    fixation_confusion = np.zeros((14, 14), dtype=np.int64)
    np.add.at(
        fixation_confusion, (fixation_target[fixation_active], fixation_order[:, :, 0][fixation_active]), 1
    )
    stop_confusion = np.zeros((2, 2), dtype=np.int64)
    np.add.at(stop_confusion, (stop_target[stop_active], stop_order[:, :, 0][stop_active]), 1)
    choice_confusion = np.zeros((8, 8), dtype=np.int64)
    np.add.at(choice_confusion, (choice_target, choice_order[:, 0]), 1)
    fixation_nll = float(fixation_loss.sum())
    stop_nll = float(stop_loss.sum())
    continue_nll = float(stop_loss[continue_mask].sum())
    terminal_stop_nll = float(stop_loss[terminal_mask].sum())
    choice_nll = float(choice_loss.sum())
    fixation_nll_mean = _safe_mean(fixation_nll, fixation_count)
    stop_nll_mean = _safe_mean(stop_nll, stop_count)
    continue_nll_mean = _safe_mean(continue_nll, continue_count)
    terminal_stop_nll_mean = _safe_mean(terminal_stop_nll, terminal_stop_count)
    balanced_stop_nll_mean = 0.5 * (continue_nll_mean + terminal_stop_nll_mean)
    choice_nll_mean = float(choice_loss.mean())
    continue_top1 = _safe_mean(float(stop_hit1[continue_mask].sum()), continue_count)
    terminal_stop_top1 = _safe_mean(float(stop_hit1[terminal_mask].sum()), terminal_stop_count)
    balanced_stop_top1 = 0.5 * (continue_top1 + terminal_stop_top1)
    stopping_time_nll_mean = stop_nll / trials.trial_count
    return {
        "fixation_prediction_count": fixation_count,
        "stop_prediction_count": stop_count,
        "continue_prediction_count": continue_count,
        "terminal_stop_prediction_count": terminal_stop_count,
        "trial_count": trials.trial_count,
        "fixation_nll": fixation_nll,
        "stop_nll": stop_nll,
        "continue_nll": continue_nll,
        "terminal_stop_nll": terminal_stop_nll,
        "choice_nll": choice_nll,
        "fixation_nll_mean": fixation_nll_mean,
        "stop_nll_mean": stop_nll_mean,
        "continue_nll_mean": continue_nll_mean,
        "terminal_stop_nll_mean": terminal_stop_nll_mean,
        "balanced_stop_nll_mean": balanced_stop_nll_mean,
        "stopping_time_nll_mean": stopping_time_nll_mean,
        "choice_nll_mean": choice_nll_mean,
        "selection_score": fixation_nll_mean + stopping_time_nll_mean + choice_nll_mean,
        "fixation_top1": _safe_mean(float(fixation_hit1.sum()), fixation_count),
        "fixation_top2": _safe_mean(float(fixation_hit2.sum()), fixation_count),
        "stop_top1": float(stop_hit1.sum() / stop_count),
        "continue_top1": continue_top1,
        "terminal_stop_top1": terminal_stop_top1,
        "balanced_stop_top1": balanced_stop_top1,
        "choice_top1": float(choice_hit1.mean()),
        "choice_top2": float(choice_hit2.mean()),
        "fixation_step_top1": np.divide(
            fixation_hit1.sum(axis=0),
            fixation_step_count,
            out=np.full_like(fixation_step_count, np.nan, dtype=float),
            where=fixation_step_count > 0,
        ),
        "fixation_step_top2": np.divide(
            fixation_hit2.sum(axis=0),
            fixation_step_count,
            out=np.full_like(fixation_step_count, np.nan, dtype=float),
            where=fixation_step_count > 0,
        ),
        "stop_step_top1": np.divide(
            stop_hit1.sum(axis=0),
            stop_step_count,
            out=np.full_like(stop_step_count, np.nan, dtype=float),
            where=stop_step_count > 0,
        ),
        "fixation_step_count": fixation_step_count,
        "stop_step_count": stop_step_count,
        "fixation_confusion": fixation_confusion,
        "stop_confusion": stop_confusion,
        "choice_confusion": choice_confusion,
        "trial_ids": trials.trial_ids,
        "sessions": np.asarray(sessions),
        "trial_fixation_nll": fixation_loss.sum(axis=1),
        "trial_stop_nll": stop_loss.sum(axis=1),
        "trial_continue_nll": (stop_loss * continue_mask).sum(axis=1),
        "trial_terminal_stop_nll": stop_loss[np.arange(trials.trial_count), trials.lengths],
        "trial_choice_nll": choice_loss,
        "trial_fixation_count": trials.lengths,
        "trial_stop_count": trials.lengths + 1,
        "trial_continue_count": trials.lengths,
        "trial_terminal_stop_count": np.ones(trials.trial_count, dtype=np.int64),
        "trial_fixation_hits1": fixation_hit1.sum(axis=1),
        "trial_fixation_hits2": fixation_hit2.sum(axis=1),
        "trial_stop_hits1": stop_hit1.sum(axis=1),
        "trial_continue_hits1": (stop_hit1 & continue_mask).sum(axis=1),
        "trial_terminal_stop_hits1": stop_hit1[np.arange(trials.trial_count), trials.lengths].astype(
            np.int64
        ),
        "trial_choice_hits1": choice_hit1,
        "trial_choice_hits2": choice_hit2,
    }
