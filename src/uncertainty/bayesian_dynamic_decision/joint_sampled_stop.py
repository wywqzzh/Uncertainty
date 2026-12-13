"""K=1 gaze, stopping and choice on the same latent sensory history."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_race import BoundedProbability
from .confirmation_stop import ConfirmationStop
from .path_rewards import PathRewardDistribution
from .sampled_gaze import (
    _sampled_states, observed_logp, single_history_loss,
)

class PathPolicy(nn.Module):
    """One shared sensory process, 43→14 fixation head and two choice weights."""

    def __init__(self, gaze, paths, alpha, penalty):
        super().__init__()
        if gaze.samples_per_look != 1 or float(gaze.belief.q_near) != 1.:
            raise ValueError('Expected formal K=1 gaze model with q_near fixed at 1')
        self.gaze = gaze
        b = gaze.belief
        if isinstance(b.a_far, nn.Parameter):
            if not b.bounds[1, 0] < b.a_far.detach() < b.bounds[1, 1]:
                raise ValueError('Learnable a_far must start strictly inside its logit bounds')
            nn.utils.parametrize.register_parametrization(b, 'a_far', BoundedProbability(*b.bounds[1]))
        self.path = PathRewardDistribution(paths)
        self.register_buffer('levels', torch.arange(3, 19, dtype=torch.float64))
        self.log_weights = nn.Parameter(torch.tensor([alpha, penalty], dtype=torch.float64).log())

    def choice_logp(self, terminal):
        p = self.path.reward_distributions(terminal)
        mu = (p @ self.levels - 10.5) / 7.5
        entropy = -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1) / math.log(16)
        alpha, penalty = self.log_weights.exp().unbind()
        return (alpha * mu - penalty * entropy).log_softmax(-1)

    @torch.no_grad()
    def project(self):
        b = self.gaze.belief
        b.memory_retention.clamp_(0., 1.)
        b.log_gamma.clamp_(b.bounds[2, 0], b.bounds[2, 1])

    @torch.no_grad()
    def settings(self):
        b = self.gaze.belief
        alpha, penalty = self.log_weights.exp().tolist()
        return dict(alpha=alpha, penalty=penalty, retention=float(b.memory_retention),
                    q_near=float(b.q_near), a_far=float(b.a_far), gamma=b.gamma.tolist())


def decision_events(observed, stop, choice, lengths, labels, mean_length):
    """Every active step scores Continue + next gaze, or STOP + choice at T."""
    t = torch.arange(stop.size(1), device=lengths.device)[None, :, None]
    end = lengths[:, None, None]
    chosen = choice.gather(-1, labels[:, None, None])
    gaze = F.pad(observed, (0, 0, 0, 1)) / mean_length
    return torch.where(t < end, stop[..., 0] + gaze,
                       torch.where(t == end, stop[..., 1] + chosen, 0.))


def mix_decisions(gaze, observed, stop, choice, lengths):
    """Marginal STOP, gaze given Continue, and choice given STOP, in log space.

    A chain's predictive weight at t includes observed events strictly before t.
    Use the unscaled gaze likelihood, even though training scales its loss.
    """
    prefix = F.pad((observed + stop[:, :-1, :, 0]).cumsum(1), (0, 0, 1, 0))
    joint = prefix.unsqueeze(-1) + stop
    marginal_stop = joint.logsumexp(2).log_softmax(-1)
    continue_weights = joint[:, :-1, :, 0].log_softmax(-1)
    next_gaze = (gaze + continue_weights.unsqueeze(-1)).logsumexp(2)
    rows = torch.arange(lengths.numel(), device=lengths.device)
    stop_weights = joint[rows, lengths, :, 1].log_softmax(-1)
    terminal_choice = (choice + stop_weights.unsqueeze(-1)).logsumexp(1)
    ess = (-torch.logsumexp(2 * stop_weights, 1)).exp()
    return next_gaze, terminal_choice, ess, marginal_stop


class JointSampledStop(nn.Module):
    """A3 uses an independent bias, two certainty weights and a count slope per condition."""

    def __init__(self, policy, paths, **stop_config):
        super().__init__()
        self.policy = policy
        n = policy.gaze.belief.log_gamma.numel()
        self.stop = nn.ModuleList(ConfirmationStop(paths, **stop_config) for _ in range(n))
        self.count_weight = nn.Parameter(torch.zeros(n, dtype=torch.float64))

    def history_offset(self, fixations, lengths, condition):
        """Completed fixations through t, with zero offset at center and on padding."""
        t = torch.arange(fixations.size(1) + 1, device=fixations.device)
        offset = self.count_weight[condition] * t
        return offset.masked_fill(t[None] > lengths[:, None], 0.)

    def _stop_logp(self, logits, fixations, lengths, condition):
        delta = self.history_offset(fixations, lengths, condition)
        return torch.stack((logits[..., 0], logits[..., 1] + delta[..., None]), -1).log_softmax(-1)

    def per_history(self, values, fixations, lengths, uniforms, condition, *, step_scores=False):
        # Step zero observes the center. Include a policy at T for node certainty.
        gaze = self.policy.gaze
        states, previous, scores, active = _sampled_states(
            gaze.belief, values, F.pad(fixations, (0, 1), value=-1), lengths + 1,
            condition, uniforms, step_scores=step_scores)
        lp = gaze(states, previous)
        beliefs = states.permute(1, 0, 3, 2, 4)
        head = self.stop[condition]
        if step_scores:
            # Training uses static shapes for CUDA graph capture.
            stop = head(beliefs, lp)
        else:
            # Validation has many histories. Skip convolution for padded states.
            stop = lp.new_zeros((*lp.shape[:-1], 2))
            stop[active] = head(beliefs[active], lp[active])
        observed = observed_logp(lp[:, :-1], fixations, active[:, 1:])
        choice = self.policy.choice_logp(beliefs[:, -1])  # padding repeats b_T
        return lp[:, :-1], observed, self._stop_logp(stop, fixations, lengths, condition), choice, scores

    @torch.no_grad()
    def _baseline(self, values, fixations, lengths, labels, condition, mean_length):
        """Detached control variate for the sensory score, independent of all draws."""
        gaze = self.policy.gaze
        beliefs = gaze.belief(values, fixations, lengths, condition)
        logits = gaze.fixation_head(gaze.features(beliefs, fixations, lengths))
        stop = self.stop[condition](beliefs, logits)
        stop = self._stop_logp(stop.unsqueeze(2), fixations, lengths, condition)
        active = torch.arange(fixations.size(1), device=lengths.device)[None] < lengths[:, None]
        observed = observed_logp(logits[:, :-1].log_softmax(-1).unsqueeze(2), fixations, active)
        choice = self.policy.choice_logp(beliefs[:, -1:])
        return decision_events(observed, stop, choice, lengths, labels, mean_length)

    def forward(self, values, fixations, lengths, labels, uniforms, condition, mean_length):
        if uniforms.ndim != 4 or uniforms.size(-1) != 1:
            raise ValueError("Joint training requires exactly one sensory history per trial")
        _, observed, stop, choice, scores = self.per_history(
            values, fixations, lengths, uniforms, condition, step_scores=True)
        events = decision_events(observed, stop, choice, lengths, labels, mean_length)
        baseline = self._baseline(values, fixations, lengths, labels, condition, mean_length)
        return single_history_loss(events, scores, baseline).mean()

    @torch.no_grad()
    def predict(self, values, fixations, lengths, uniforms, condition):
        gaze, observed, stop, choice, _ = self.per_history(
            values, fixations, lengths, uniforms, condition)
        return mix_decisions(gaze, observed, stop, choice, lengths)

    def project(self):
        self.policy.project()

    def settings(self, condition=None):
        params = self.policy.settings()
        heads = [head.parameters_summary() for head in self.stop]
        for key in heads[0]:
            params[key] = [head[key] for head in heads]
        params['count_weight'] = self.count_weight.detach().tolist()
        if condition is not None:
            return {k: v[condition] if isinstance(v, list) else v for k,v in params.items()}
        return params
