"""Two confirmation features shared by the three choice readout experiments."""

import math

import torch
from torch import nn

from .path_rewards import PathRewardDistribution


class ConfirmationStop(nn.Module):
    """No time/choice target: predicted fixation policy and current belief only."""

    def __init__(self, paths, *, stop_bias=-1., policy_confirmation_weight=1.,
                 path_confirmation_weight=1.):
        super().__init__()
        self.path_rewards = PathRewardDistribution(paths)
        self.stop_bias = nn.Parameter(torch.tensor(stop_bias, dtype=torch.float64))
        for name, value in (('policy_confirmation_weight', policy_confirmation_weight),
                            ('path_confirmation_weight', path_confirmation_weight)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Confirmation weights must be positive and finite.')
            self.register_parameter('log_'+name, nn.Parameter(torch.tensor(value, dtype=torch.float64).log()))

    def forward(self, beliefs, fixation_logits):
        tiny = torch.finfo(beliefs.dtype).tiny
        entropy = -(beliefs*beliefs.clamp_min(tiny).log()).sum(-1)/math.log(6.)
        policy_certainty = (fixation_logits.softmax(-1)*(1.-entropy)).sum(-1)
        pmf = self.path_rewards.reward_distributions(beliefs)
        path_entropy = -(pmf*pmf.clamp_min(tiny).log()).sum(-1)/math.log(16.)
        path_certainty = 1.-path_entropy.amin(-1)
        return self.from_certainties(policy_certainty, path_certainty)

    def from_certainties(self, policy_certainty, path_certainty):
        """Allow frozen-belief training to cache the path convolution."""
        score = self.stop_bias+self.log_policy_confirmation_weight.exp()*(policy_certainty-.5)
        score = score+self.log_path_confirmation_weight.exp()*(path_certainty-.5)
        return torch.stack((torch.zeros_like(score), score), -1)

    @torch.no_grad()
    def parameters_summary(self):
        return dict(stop_bias=float(self.stop_bias),
                    policy_confirmation_weight=float(self.log_policy_confirmation_weight.exp()),
                    path_confirmation_weight=float(self.log_path_confirmation_weight.exp()))
