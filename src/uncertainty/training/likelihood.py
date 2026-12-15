"""Likelihood and causal filtering over complete sensory histories."""

import math

import torch
from torch.nn import functional as F


def trajectory_loss(observed, stop, choice, lengths, labels, log_draw, mean_length, terminal_weight=2.0):
    """Normalize gaze per train mean; weight terminal STOP and choice together after conditioning."""
    k = stop.size(-2)
    active = torch.arange(observed.size(1), device=lengths.device)[None, :, None] < lengths[:, None, None]
    gaze = observed.masked_fill(~active, 0.0)
    events = gaze + stop[:, :-1, :, 0].masked_fill(~active, 0.0)
    after = events.cumsum(1)
    prefix = events.sum(1)
    selected = choice.gather(-1, labels[:, None, None].expand(-1, k, 1)).squeeze(-1)
    full = prefix + stop[torch.arange(len(lengths), device=lengths.device), lengths, :, 1] + selected

    def weighted(logmean):
        # logmean(full) - logmean(prefix) is the conditional terminal log probability.
        gaze_logp = (logmean(after) - logmean(after - gaze)).sum(1)
        joint = logmean(full)
        if terminal_weight == 2.0:
            joint = 2 * joint - logmean(prefix)
        elif terminal_weight != 1.0:
            raise ValueError('Terminal weight must be 1 or 2')
        return joint + (1 / mean_length - 1) * gaze_logp

    if k == 1:
        return -weighted(lambda x: x.squeeze(-1)).mean()
    likelihood = weighted(lambda x: x.logsumexp(-1) - math.log(k))
    # Score-function gradient of the sampling distribution. Each baseline excludes
    # the history it multiplies, and the correction is exactly zero in forward.
    with torch.no_grad():
        mask = torch.eye(k, dtype=torch.bool, device=lengths.device)
        loo = weighted(
            lambda x: x.unsqueeze(-2).masked_fill(mask, -math.inf).logsumexp(-1) - math.log(k - 1)
        )
        advantage = likelihood[:, None] - loo
    return -(likelihood + (advantage * (log_draw - log_draw.detach())).sum(-1)).mean()


def predictions(gaze, observed, stop, choice, lengths):
    """Filter with past events only, conditioning gaze on Continue and choice on STOP."""
    prefix = F.pad((observed + stop[:, :-1, :, 0]).cumsum(1), (0, 0, 1, 0))
    joint = prefix.unsqueeze(-1) + stop
    hazard = joint.logsumexp(2).log_softmax(-1)
    next_gaze = (gaze + joint[:, :-1, :, 0].log_softmax(-1).unsqueeze(-1)).logsumexp(2)
    weights = joint[torch.arange(len(lengths), device=lengths.device), lengths, :, 1].log_softmax(-1)
    paths = (choice + weights.unsqueeze(-1)).logsumexp(1)
    return next_gaze, paths, (-(2 * weights).logsumexp(1)).exp(), hazard
