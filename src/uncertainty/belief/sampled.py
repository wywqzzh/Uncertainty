"""Categorical draws and score-function terms for independent sensory histories."""

import torch


def sample_evidence(w, off, levels, truth, u, active):
    with torch.no_grad():
        cdf = off[..., None] * (levels + 1) + w[..., None] * (levels >= truth)
        sampled = torch.searchsorted(cdf, u, right=True).clamp_max(5)
    log_draw = (off[..., None] + w[..., None] * (sampled == truth)).clamp_min(1e-300).log()
    log_draw = (log_draw * active[..., None, None]).sum((1, 2))
    evidence = sampled.transpose(2, 3)[..., None] == levels
    return evidence, log_draw
