"""K=1 sensory histories and fixation readout for A3."""

import torch
from torch import nn
from torch.nn import functional as F

from .joint_race import ContrastBeliefFilter
from .node_path_choice import NodePathChoiceModel


def observation_constraints(scope):
    return {'q_near': 1., 'a_far': 0.} if scope == 'mask' else {'q_near': 1.}


class SampledGaze(NodePathChoiceModel):
    """K=1 gaze policy using the standard normalized 43-dimensional features."""

    samples_per_look = 1

    def __init__(self, config, geometry):
        nn.Module.__init__(self)
        options = config['model']
        fixed = options['fixed_observation']
        if (options['sampled_observation'] != 'categorical' or options['samples_per_look'] != 1
                or fixed not in (observation_constraints('mask'), observation_constraints('no_mask'))):
            raise ValueError('Expected K=1 with fixed q_near=1 and the standard a_far constraints')
        conditions = len(options['joint_contrast']['datasets'])
        self.belief = ContrastBeliefFilter(conditions=conditions, distances=geometry.distances,
                                           **options['belief'])
        for name, value in fixed.items():
            delattr(self.belief, name)
            self.belief.register_buffer(name, torch.tensor(value, dtype=torch.float64))
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.initialize_value_scale()

    def forward(self, states, previous):
        """Predict gaze for each sampled state using the corresponding previous location."""
        x = _features(self.belief, states)
        head = self.fixation_head
        logits = F.linear(x, head.weight[:, :28], head.bias)
        logits = logits + head.weight[:, 28:].T[previous][:, :, None, :]
        return logits.log_softmax(-1)


def _sampled_states(observer, values, fixations, lengths, condition, uniforms, *, step_scores):
    """One categorical observation per node in each independent K=1 history."""
    batch, steps = fixations.shape
    if uniforms.ndim != 4 or uniforms.shape[:3] != (batch, steps, 14):
        raise ValueError("Expected draws with axes (trial, step, node, history)")
    draws = uniforms.shape[-1]
    if steps == 0:
        return (
            observer.prior.new_empty(0, batch, 14, draws, 6),
            fixations,
            observer.prior.new_zeros((batch, 0, draws) if step_scores else (batch, draws)),
            fixations.bool(),
        )
    p = observer.observation_kernels(condition)
    outcomes = p.shape[-2]
    active = torch.arange(steps, device=values.device)[None] < lengths[:, None]
    previous = F.pad(fixations[:, :-1], (1, 0)).masked_fill(~active, 0)
    node = previous[..., None] * 14 + torch.arange(14, device=values.device)
    with torch.no_grad():
        cdf = p.transpose(-1, -2).reshape(-1, outcomes).cumsum(-1)
        cum = cdf[node * 6 + values[:, None, :]]
        sample = torch.searchsorted(cum, uniforms, right=True).clamp_max(outcomes - 1)
    log_obs = p.transpose(-1, -2).reshape(-1, outcomes).clamp_min(torch.finfo(p.dtype).tiny).log()
    scores = log_obs[node * 6 + values[:, None, :]].gather(-1, sample)
    scores = scores.sum(-2)
    log_prior = scores * active[..., None]
    if not step_scores:
        log_prior = log_prior.sum(1)
    b = observer.prior.expand(batch, 14, draws, 6)
    r = observer.memory_retention
    forgotten = (1.0 - r) * observer.prior
    lookup = p.reshape(-1, outcomes, 6)[node]
    likelihoods = lookup.gather(-2, sample[..., None].expand(-1, -1, -1, -1, 6))
    states = []
    for t, likelihood in enumerate(likelihoods.unbind(1)):
        raw = (r * b + forgotten) * likelihood
        b = torch.where(active[:, t, None, None, None], raw / raw.sum(-1, keepdim=True), b)
        states.append(b)
    return torch.stack(states), previous, log_prior, active


def _features(observer, states):
    mu, h = observer.statistics(states)
    features = torch.cat(((mu - 3.5) / 2.5, h), -2)
    return features.permute(1, 0, 3, 2)


def observed_logp(logp, fixations, active):
    target = (fixations - 1).masked_fill(~active, 0)
    result = logp.gather(-1, target[..., None, None].expand(-1, -1, logp.shape[2], 1))
    return result.squeeze(-1).masked_fill(~active[..., None], 0.0)


def single_history_loss(observed, step_log_prior, baseline):
    """Single-history expected conditional NLL with a causal score-function gradient.

    All arguments have shape (batch, step, 1). The baseline must be independent
    of the sensory draws. Only draws through t can affect the decision log likelihood at t.
    """
    if observed.shape[-1] != 1:
        raise ValueError("Training uses exactly one sensory history per trial.")
    prefix_score = (step_log_prior - step_log_prior.detach()).cumsum(1)
    correction = (observed - baseline).detach() * prefix_score
    return -(observed + correction).sum(1).squeeze(-1)
