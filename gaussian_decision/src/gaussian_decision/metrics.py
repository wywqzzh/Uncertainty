"""Observed-history prediction metrics; all masks explicit."""

import numpy as np
import torch


@torch.no_grad()
def predict(model, batch, condition, batch_size=128, beliefs=False):
    model.eval()
    n, steps = batch.fixations.shape
    output = dict(fixation_log_probs=np.zeros((n, steps, 14)),
                  stop_log_probs=np.zeros((n, steps+1, 2)), choice_log_probs=np.zeros((n, 8)))
    if beliefs:
        output.update(mean=np.full((n, steps+1, 14), np.nan),
                      variance=np.full((n, steps+1, 14), np.nan))
    mass_errors = []
    for begin in range(0, n, batch_size):
        end = min(begin+batch_size, n)
        b = batch.select(slice(begin, end))
        p = model(b.values, b.fixations, b.lengths, condition)
        t = b.fixations.shape[1]
        output['fixation_log_probs'][begin:end, :t] = p.fixation_logits.log_softmax(-1).cpu().numpy()
        output['stop_log_probs'][begin:end, :t+1] = p.stop_logits.log_softmax(-1).cpu().numpy()
        output['choice_log_probs'][begin:end] = p.choice_log_probs.cpu().numpy()
        if beliefs:
            output['mean'][begin:end, :t+1] = p.belief.mean.cpu().numpy()
            output['variance'][begin:end, :t+1] = p.belief.variance.cpu().numpy()
        if p.posterior_log_mass is not None:
            mass_errors.extend(p.posterior_log_mass.expm1().abs().cpu().tolist())
    output['posterior_mass_error_max'] = max(mass_errors, default=0.)
    return output


def metrics(prediction, batch):
    lengths, choices, fixations = (getattr(batch, key).cpu().numpy() for key in
                                   ('lengths', 'choices', 'fixations'))
    n = len(lengths)
    times = np.arange(fixations.shape[1]+1)[None]
    active = times[:, :-1] < lengths[:, None]
    continue_mask, terminal = times < lengths[:, None], times == lengths[:, None]
    fixlog = prediction['fixation_log_probs']
    stoplog, choicelog = prediction['stop_log_probs'], prediction['choice_log_probs']
    order = np.argsort(-fixlog, axis=-1, kind='stable')
    choice_order = np.argsort(-choicelog, axis=-1, kind='stable')
    stop_pred = stoplog[..., 1] >= stoplog[..., 0]
    hit1 = order[..., 0] == fixations-1
    hit2 = (order[..., :2] == (fixations-1)[..., None]).any(-1)
    fixsum = -np.take_along_axis(fixlog, (fixations-1).clip(0)[..., None], -1)[..., 0][active].sum()
    stopsum = -stoplog[..., 0][continue_mask].sum()-stoplog[..., 1][terminal].sum()
    choicesum = -choicelog[np.arange(n), choices].sum()
    def mean(x):
        return float(np.mean(x)) if x.size else 0.
    def confusion(real, predicted, size):
        return np.bincount(real*size+predicted, minlength=size*size).reshape(size, size).tolist()
    return dict(trials=n, fixations=int(lengths.sum()), states=int((lengths+1).sum()),
        fixation_top1=mean(hit1[active]), fixation_top2=mean(hit2[active]),
        stop_top1=mean((stop_pred == terminal)[continue_mask | terminal]),
        continue_top1=mean(~stop_pred[continue_mask]), terminal_stop_top1=mean(stop_pred[terminal]),
        choice_top1=mean(choice_order[:, 0] == choices),
        choice_top2=mean((choice_order[:, :2] == choices[:, None]).any(-1)),
        fixation_nll_mean=float(fixsum/max(int(lengths.sum()), 1)),
        stopping_time_nll_mean=float(stopsum/n), choice_nll_mean=float(choicesum/n),
        selection_score=float(fixsum/max(int(lengths.sum()), 1)+(stopsum+choicesum)/n),
        raw_nll_sum=float(fixsum+stopsum+choicesum),
        fixation_step_count=active.sum(0).tolist(),
        fixation_step_top1=[mean(hit1[:, t][active[:, t]]) for t in range(active.shape[1])],
        fixation_step_top2=[mean(hit2[:, t][active[:, t]]) for t in range(active.shape[1])],
        fixation_confusion=confusion((fixations-1)[active], order[..., 0][active], 14),
        stop_confusion=confusion(terminal[continue_mask | terminal].astype(int),
                                 stop_pred[continue_mask | terminal].astype(int), 2),
        choice_confusion=confusion(choices, choice_order[:, 0], 8),
        posterior_mass_error_max=prediction['posterior_mass_error_max'])


@torch.no_grad()
def evaluate(model, prepared, subset='validation'):
    conditions = {p['name']: metrics(predict(model, p[subset]['batch'], c), p[subset]['batch'])
                  for c, p in enumerate(prepared)}
    keys = ('fixation_top1', 'fixation_top2', 'stop_top1', 'continue_top1', 'terminal_stop_top1',
            'choice_top1', 'choice_top2', 'fixation_nll_mean', 'stopping_time_nll_mean',
            'choice_nll_mean', 'selection_score')
    return dict(conditions=conditions, mean={key: float(np.mean([v[key] for v in conditions.values()]))
                                           for key in keys})
