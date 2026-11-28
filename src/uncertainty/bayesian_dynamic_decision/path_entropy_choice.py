"""Normalized path mean/entropy choice with two-term confirmation STOP."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .node_path_choice import NodePathChoiceModel
from .path_rewards import PathRewardDistribution
from .confirmation_stop import ConfirmationStop


class PathEntropyChoiceModel(NodePathChoiceModel):
    """Use the three-stage loss; convolve terminal beliefs for choice."""

    def __init__(self, belief, paths, *, stop_confirmation, entropy_weight=1./7.5,
                 choice_temperature=1./7.5):
        nn.Module.__init__(self)
        self.belief = belief
        self.fixation_head = nn.Linear(43, 14, dtype=torch.float64)
        self.initialize_value_scale()
        self.path_rewards = PathRewardDistribution(paths)
        self.register_buffer('reward_levels', torch.arange(3, 19, dtype=torch.float64))
        for name, value in (('entropy_weight', entropy_weight), ('choice_temperature', choice_temperature)):
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f'{name} must be finite and positive.')
            self.register_parameter('raw_'+name, nn.Parameter(
                torch.tensor(value, dtype=torch.float64).expm1().log()))
        self.stop_confirmation = ConfirmationStop(paths, **stop_confirmation)

    @property
    def entropy_weight(self):
        return F.softplus(self.raw_entropy_weight)

    @property
    def choice_temperature(self):
        return F.softplus(self.raw_choice_temperature)

    def choice_logits(self, beliefs):
        pmf = self.path_rewards.reward_distributions(beliefs)
        mean = pmf @ self.reward_levels
        mean = (mean-10.5)/7.5
        entropy = -(pmf*pmf.clamp_min(torch.finfo(pmf.dtype).tiny).log()).sum(-1)/math.log(16.)
        return (mean-self.entropy_weight*entropy)/self.choice_temperature

    def forward(self, value_indices, fixations, lengths, condition=None):
        beliefs = self.belief(value_indices, fixations, lengths, condition)
        features = self.features(beliefs, fixations, lengths)
        active = torch.arange(fixations.shape[1], device=fixations.device)[None] < lengths[:, None]
        fixation = self.fixation_head(features[:, :-1]).masked_fill(~active[..., None], 0.)
        terminal = beliefs[torch.arange(len(lengths), device=lengths.device), lengths]
        stop = self.sequence_stop(beliefs, features, lengths)
        return fixation, stop, self.choice_logits(terminal), beliefs

    def state_choice_logits(self, beliefs, features):
        return self.choice_logits(beliefs)

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(entropy_weight=float(self.entropy_weight),
                    choice_temperature=float(self.choice_temperature),
                    q_near=self.belief.q_near.cpu().tolist(), memory_retention=float(self.belief.memory_retention))
        result['normalize_values'] = True
        result.update(a_far=self.belief.a_far.cpu().tolist(), gamma=self.belief.gamma.cpu().tolist())
        if hasattr(self.belief, 'parameters_summary'):
            result.update(self.belief.parameters_summary())
        result.update(self.stop_confirmation.parameters_summary())
        return result
