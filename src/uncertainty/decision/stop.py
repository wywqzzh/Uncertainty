"""Two confirmation features shared by the three choice readout experiments."""

import math

import torch
from torch import nn

from uncertainty.belief.path import PathRewardDistribution
from uncertainty.belief.statistics import entropy


def confirmations(policy, node_entropy, path_entropy):
    return (policy * (1.0 - node_entropy)).sum(-1), 1.0 - path_entropy.amin(-1)


def confirmation_logit(bias, node_weight, path_weight, node_certainty, path_certainty):
    return bias + node_weight * (node_certainty - 0.5) + path_weight * (path_certainty - 0.5)


def posterior_confirmations(fixation_logits, node_entropy, rewards):
    """Historical posterior readout normalizes after reducing across paths."""
    policy_certainty = (fixation_logits.softmax(-1) * (1.0 - node_entropy)).sum(-1)
    path_entropy = -(rewards * rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1)
    return policy_certainty, 1.0 - path_entropy.amin(-1) / math.log(16.0)


def timed_stop(log_fixation, node_entropy, path_entropy, t, bias, log_certainty, slope):
    node, path = confirmations(log_fixation.exp(), node_entropy, path_entropy)
    a, p = log_certainty.exp().unbind()
    s = confirmation_logit(bias, a, p, node, path) + slope * t[:, None]
    return torch.stack((torch.zeros_like(s), s), -1).log_softmax(-1)


class ConfirmationStop(nn.Module):
    """No time/choice target: predicted fixation policy and current belief only."""

    def __init__(
        self, paths, *, stop_bias=-1.0, policy_confirmation_weight=1.0, path_confirmation_weight=1.0
    ):
        super().__init__()
        self.path_rewards = PathRewardDistribution(paths)
        self.stop_bias = nn.Parameter(torch.tensor(stop_bias, dtype=torch.float64))
        for name, value in (
            ('policy_confirmation_weight', policy_confirmation_weight),
            ('path_confirmation_weight', path_confirmation_weight),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Confirmation weights must be positive and finite.')
            self.register_parameter(
                'log_' + name, nn.Parameter(torch.tensor(value, dtype=torch.float64).log())
            )

    def forward(self, beliefs, fixation_logits):
        pmf = self.path_rewards.reward_distributions(beliefs)
        node, path = confirmations(fixation_logits.softmax(-1), entropy(beliefs), entropy(pmf))
        score = confirmation_logit(
            self.stop_bias,
            self.log_policy_confirmation_weight.exp(),
            self.log_path_confirmation_weight.exp(),
            node,
            path,
        )
        return torch.stack((torch.zeros_like(score), score), -1)

    @torch.no_grad()
    def parameters_summary(self):
        return dict(
            stop_bias=float(self.stop_bias),
            policy_confirmation_weight=float(self.log_policy_confirmation_weight.exp()),
            path_confirmation_weight=float(self.log_path_confirmation_weight.exp()),
        )
