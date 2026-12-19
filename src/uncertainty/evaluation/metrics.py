"""Event accuracy, stopping-time and path scores, and equal-session summaries."""

import numpy as np
import torch
from scipy.special import log_softmax
from scipy.stats import rankdata

from uncertainty.data.datasets import DATASETS, path_targets
from uncertainty.task.trials import transition_events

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
            np.take_along_axis(fixation_probability, fixation_target[..., None], axis=2)[..., 0],
            1e-300,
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
        np.maximum(
            np.take_along_axis(stop_probability, stop_target[..., None], axis=2)[..., 0], 1e-300
        )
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
        fixation_confusion,
        (fixation_target[fixation_active], fixation_order[:, :, 0][fixation_active]),
        1,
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
        "trial_terminal_stop_hits1": stop_hit1[
            np.arange(trials.trial_count), trials.lengths
        ].astype(np.int64),
        "trial_choice_hits1": choice_hit1,
        "trial_choice_hits2": choice_hit2,
    }


ACCURACIES = (
    'fixation_top1',
    'fixation_top2',
    'stop_top1',
    'terminal_stop_top1',
    'choice_top1',
    'choice_top2',
)
LIKELIHOODS = ('fixation_nll', 'stopping_time_nll', 'choice_nll')


def condition_scores(row):
    """Older records store both totals and per-event or per-trial means."""
    result = {k: float(row[k]) for k in ACCURACIES}
    for k in LIKELIHOODS:
        result[k] = float(row[k + '_mean'] if k + '_mean' in row else row[k])
    result['score'] = float(row['selection_score'] if 'selection_score' in row else row['score'])
    if not np.isclose(result['score'], sum(result[k] for k in LIKELIHOODS)):
        raise ValueError("Validation score does not match the NLL components")
    return result


def macro_average(rows):
    if set(rows) != set(DATASETS):
        raise ValueError("Need the same ten primary validation conditions for every model")
    return {k: float(np.mean([rows[name][k] for name in DATASETS])) for k in rows[DATASETS[0]]}


def validation_metrics(logp, trials):
    active = np.arange(trials.max_fixations)[None] < trials.lengths[:, None]
    targets = trials.fixations[active] - 1
    active_logp = logp[active]
    order = np.argsort(-active_logp, axis=-1, kind='stable')[:, :2]
    return dict(
        fixation_nll=float(-active_logp[np.arange(len(targets)), targets].mean())
        if targets.size
        else 0.0,
        fixation_top1=float((order[:, 0] == targets).mean()) if targets.size else 0.0,
        fixation_top2=float((order == targets[:, None]).any(1).mean()) if targets.size else 0.0,
    )


def choice_metrics(lp, labels):
    torch.testing.assert_close(lp.logsumexp(-1), torch.zeros_like(lp[:, 0]), atol=1e-10, rtol=0)
    order = torch.argsort(lp, dim=-1, descending=True, stable=True)
    hits = order[:, :2] == labels[:, None]
    return dict(
        top1=float(hits[:, 0].double().mean()),
        top2=float(hits.any(-1).double().mean()),
        nll=float(-lp.gather(1, labels[:, None]).mean()),
    )


def stop_metrics(logp, lengths):
    t = torch.arange(logp.size(1), device=lengths.device)[None, :]
    continuing = t < lengths[:, None]
    terminal = t == lengths[:, None]
    correct = (logp.argmax(-1) == terminal.long()) & (continuing | terminal)
    nll = -(logp[..., 0][continuing].sum() + logp[..., 1][terminal].sum()) / len(lengths)
    return dict(
        stopping_time_nll=float(nll),
        stop_top1=float(correct.sum().double() / (lengths + 1).sum()),
        terminal_stop_top1=float(correct[terminal].double().mean()),
        continue_top1=float(correct[continuing].sum().double() / lengths.sum().clamp_min(1)),
    )


def score_predictions(fx, lp, stop, trials, labels, lengths):
    """One condition. Event-average gaze, trial-average stopping time and choice."""
    row = validation_metrics(fx, trials)
    row.update({'choice_' + k: v for k, v in choice_metrics(lp, labels).items()})
    row.update(stop_metrics(stop, lengths))
    # Keep the historical summation order for checkpoint selection.
    row['score'] = row['choice_nll'] + row['fixation_nll'] + row['stopping_time_nll']
    return row


def transition_metrics(logp, target):
    if len(target) == 0:
        raise ValueError('No observed transitions')
    np.testing.assert_allclose(np.exp(logp).sum(axis=1), 1.0, atol=1e-10, rtol=0)
    top = np.argsort(-logp, axis=1, kind='stable')[:, :2]
    return dict(
        events=len(target),
        top1=float((top[:, 0] == target).mean()),
        top2=float((top == target[:, None]).any(axis=1).mean()),
        nll=float(-logp[np.arange(len(target)), target].mean()),
    )


def matched_transitions(trials, fixation_logp):
    """Only observed transitions, ranked among the 13 legal alternatives."""
    events = transition_events(trials)
    rows = fixation_logp[events['trial'], events['step'] - 1]
    legal = np.take_along_axis(rows, events['targets'] - 1, axis=1)
    return transition_metrics(log_softmax(legal, axis=1), events['choice'])


def score_choice(logp, labels):
    """Official stable ranking and expected accuracy under uniform tie breaking."""
    scores = choice_metrics(torch.as_tensor(logp), torch.as_tensor(labels))
    chosen = logp[np.arange(len(labels)), labels, None]
    higher = (logp > chosen).sum(1)
    equal = (logp == chosen).sum(1)
    for k in (1, 2):
        scores[f"random_tie_top{k}"] = float(np.clip((k - higher) / equal, 0, 1).mean())
    scores["first_tied"] = float(((logp == logp.max(axis=1, keepdims=True)).sum(1) > 1).mean())
    return scores


def auc_pairs(scores, stopped):
    """Number of concordant pairs (ties count half), and number of eligible pairs."""
    n = int(stopped.sum())
    pairs = n * (len(stopped) - n)
    if not pairs:
        return 0.0, 0
    return rankdata(scores)[stopped].sum() - n * (n + 1) / 2, pairs


def score_stop(logp, lengths):
    np.testing.assert_allclose(np.logaddexp(logp[..., 0], logp[..., 1]), 0.0, atol=1e-10)
    scores = stop_metrics(torch.as_tensor(logp), torch.tensor(lengths))
    trial, t = np.nonzero(np.arange(logp.shape[1]) <= lengths[:, None])
    stopped = t == lengths[trial]
    score = logp[trial, t, 1] - logp[trial, t, 0]
    wins, total = auc_pairs(score, stopped)
    by_step = [auc_pairs(score[t == s], stopped[t == s]) for s in np.unique(t)]
    local_wins, local_total = np.sum(by_step, axis=0)
    scores["auc"] = wins / total if total else np.nan
    scores["same_step_auc"] = local_wins / local_total if local_total else np.nan
    return scores
