"""Vectorized observation updates for the fixed near=1, far=0 kernel.

Both branches use one posterior per node and history. Sampled histories keep
their own priors across time. The expected branch marginalizes the six
possible observations before propagating its single posterior.
"""

import torch

from .expected import symmetric_update
from .memory import forget
from .sampled import sample_evidence


def belief_sequence(obs, method, values, previous, active, u, condition, initial, fast_cuda):
    """B x (T+1) x histories x nodes x values. First source is the center."""
    k = 1 if method == 'expected' else u.size(-1)
    w = (obs.log_base * obs.gamma[condition]).exp().masked_fill(~obs.positive_base, 0.0)[previous]
    off = (1.0 - w) / 6.0
    levels = torch.arange(6, device=w.device)
    truth = values[:, None, :, None]
    if method == 'sampled':
        evidence, log_draw = sample_evidence(w, off, levels, truth, u, active)
    else:
        log_draw = None
        evidence = (truth == levels).unsqueeze(2)
    w, off = w[:, :, None, :, None], off[:, :, None, :, None]
    likelihood = off + w * evidence
    b = obs.prior.expand(len(values), k, 14, 6) if initial is None else initial
    if fast_cuda and initial is None:
        from uncertainty.kernels.belief import BeliefRecursion

        decay = w if method == 'expected' else None
        return BeliefRecursion.apply(likelihood, obs.prior, obs.memory_retention, active, decay), log_draw
    states = []
    for t, y in enumerate(likelihood.unbind(1)):
        prior = forget(b, obs.prior, obs.memory_retention)
        if method == 'sampled':
            raw = prior * y
        else:
            raw = symmetric_update(prior, y, off[:, t], w[:, t])
        updated = raw / raw.sum(-1, keepdim=True)
        b = torch.where(active[:, t, None, None, None], updated, b)
        states.append(b)
    return torch.stack(states, 1), log_draw
