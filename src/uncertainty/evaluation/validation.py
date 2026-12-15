"""Score only observed events. Preserve the stored log probabilities for likelihoods."""

import math

import numpy as np
import torch


def validation_metrics(logp, trials):
    active = np.arange(trials.max_fixations)[None] < trials.lengths[:, None]
    targets = trials.fixations[active] - 1
    active_logp = logp[active]
    order = np.argsort(-active_logp, axis=-1, kind='stable')[:, :2]
    return dict(
        fixation_nll=float(-active_logp[np.arange(len(targets)), targets].mean()) if targets.size else 0.0,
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


@torch.no_grad()
def replay(model, data, condition, seeds, draws):
    """Pool independent histories before conditioning on observed events."""
    device = data.fixations.device
    if model.method == "expected":
        seeds, draws = seeds[:1], 1
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    b, t = data.fixations.shape
    fx = torch.full((b, t, 14), -math.log(14.0), dtype=torch.float64, device=device)
    choice = fx.new_empty(b, 8)
    ess = fx.new_empty(b)
    stop = fx.new_full((b, t + 1, 2), -math.log(2.0))
    if len(seeds) == 1:
        groups = [(torch.arange(b, device=device), t, min(256, 8192 // draws))]
    else:
        groups = [
            (torch.where(data.lengths == n)[0], n, min(256, 300_000 // ((n + 1) * draws), 32768 // draws))
            for n in data.lengths.unique().tolist()
        ]
    for rows, length, chunk in groups:
        if len(seeds) > 1:
            chunk = min(chunk, 65536 // ((length + 1) * draws * len(seeds)))
        for ix in rows.split(max(1, chunk)):
            shape = (len(ix), length + 1, 14, draws)
            u = (
                None
                if model.method == "expected"
                else torch.cat(
                    [torch.rand(shape, device=device, dtype=torch.float64, generator=r) for r in rngs], -1
                )
            )
            pred = model.predict(
                data.value_indices[ix], data.fixations[ix, :length], data.lengths[ix], u, condition
            )
            fx[ix, :length], choice[ix], ess[ix], stop[ix, : length + 1] = pred
    active = torch.arange(t, device=device)[None, :] < data.lengths[:, None]
    fx.masked_fill_(~active[..., None], -math.log(14.0))
    stop[:, 1:].masked_fill_(~active[..., None], -math.log(2.0))
    return fx.cpu().numpy(), choice, ess.cpu().numpy(), stop


def evaluate(model, prepared, tensors, record, *, final=False):
    train = record['config']['training']
    rows, predictions = {}, {}
    for j, (name, parts) in enumerate(tensors.items()):
        trials = prepared[name]['subsets']['validation']['trials']
        d = parts['validation']
        seeds = record['replay_seeds'][name] if final else [record['selection_seed'] + j]
        draws = train['final_draws'] if final else train['selection_draws']
        fx, lp, ess, stop = replay(model, d, j, seeds, draws)
        row = score_predictions(fx, lp, stop, trials, d.choices, d.lengths)
        rows[name] = row
        if final:
            predictions[name] = dict(
                trial_ids=trials.trial_ids,
                fixation_log_probabilities=fx,
                choice_log_probabilities=lp.cpu().numpy(),
                choice=d.choices.cpu().numpy(),
                ess=ess,
                stop_log_probabilities=stop.cpu().numpy(),
                lengths=d.lengths.cpu().numpy(),
            )
    mean = {k: float(np.mean([row[k] for row in rows.values()])) for k in next(iter(rows.values()))}
    if not np.isfinite(mean['score']):
        raise FloatingPointError(mean)
    return mean, rows, predictions


def audit(pred, trials, labels, metrics):
    np.testing.assert_array_equal(pred['trial_ids'], trials.trial_ids)
    np.testing.assert_array_equal(pred['lengths'], trials.lengths)
    np.testing.assert_array_equal(pred['choice'], labels)
    for key in ('fixation', 'stop', 'choice'):
        p = pred[key + '_log_probabilities']
        np.testing.assert_allclose(np.exp(p).sum(-1), 1.0, atol=1e-10, rtol=0)
    measured = score_predictions(
        pred['fixation_log_probabilities'],
        torch.as_tensor(pred['choice_log_probabilities']),
        torch.as_tensor(pred['stop_log_probabilities']),
        trials,
        torch.as_tensor(labels),
        torch.tensor(trials.lengths),
    )
    for key, x in measured.items():
        np.testing.assert_allclose(x, metrics[key], atol=1e-10, rtol=0)
