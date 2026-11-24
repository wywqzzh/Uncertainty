"""Cross-contrast F8-8: shared subject parameters, condition-specific gamma."""

import torch
from torch import nn

from .adaptive_race import AdaptiveBoundaryRace
from .belief import BeliefFilter


class ContrastBeliefFilter(BeliefFilter):
    """One gamma per condition; each batch contains trials of one condition."""

    def __init__(self, *, conditions, memory_retention=None, **kwargs):
        super().__init__(**kwargs)
        self.log_gamma = nn.Parameter(self.log_gamma.detach().repeat(conditions))
        retention = (None if memory_retention is None else
                     nn.Parameter(torch.tensor(memory_retention, dtype=torch.float64)))
        self.register_parameter('memory_retention', retention)

    def observation_kernels(self, condition):
        return super().observation_kernels(gamma=self.log_gamma[condition].exp())

    def forward(self, value_indices, fixations, lengths, condition):
        kernels = self.observation_kernels(condition)
        return super().forward(value_indices, fixations, lengths, kernels=kernels)

    def step(self, belief, value_indices, kernels):
        if self.memory_retention is not None:
            r = self.memory_retention
            belief = r * belief + (1. - r) * self.prior
        return super().step(belief, value_indices, kernels)

    @torch.no_grad()
    def project_parameters_(self):
        super().project_parameters_()
        if self.memory_retention is not None:
            self.memory_retention.clamp_(0., 1.)


class RevealedBeliefFilter(ContrastBeliefFilter):
    """Clear fixated node; condition-specific peripheral strength and shared decay.

    With conditions=None this is a scalar view for replay and simulation.
    The center has no revealed node: all 14 rewards remain peripheral there.
    """

    def __init__(self, *, conditions=None, peripheral_strength=.5, **kwargs):
        super().__init__(conditions=1 if conditions is None else conditions, **kwargs)
        if conditions is not None:
            self.q_near = nn.Parameter(self.q_near.detach().repeat(conditions))
        self.log_gamma = nn.Parameter(self.log_gamma.detach()[0].clone())
        strength = self.q_near.detach().new_full(self.q_near.shape, peripheral_strength)
        self.peripheral_strength = nn.Parameter(strength)
        del self.a_far
        self.register_buffer('a_far', self.log_gamma.detach().new_tensor(0.))
        self.register_buffer('revealed', torch.eye(15, dtype=torch.bool)[:, 1:], persistent=False)

    def observation_kernels(self, condition=None):
        near, strength = self.q_near, self.peripheral_strength
        if condition is not None:
            near, strength = near[condition], strength[condition]
        decay = (self.gamma * self.log_base).exp().masked_fill(~self.positive_base, 0.)
        weight = (strength * decay).masked_fill(self.revealed, 1.)
        return weight[..., None, None] * self.foveal_kernel(near) + (1. - weight[..., None, None]) / 6.

    def forward(self, value_indices, fixations, lengths, condition=None):
        kernels = self.observation_kernels(condition)
        return BeliefFilter.forward(self, value_indices, fixations, lengths, kernels=kernels)


class JointContrastRace(AdaptiveBoundaryRace):
    """A single decision mechanism fitted jointly to all contrast conditions."""

    def forward(self, value_indices, fixations, lengths, condition):
        beliefs = self.belief(value_indices, fixations, lengths, condition)
        return self.forward_beliefs(beliefs, fixations, lengths)

    def observation_penalty(self):
        # Averaging condition losses must apply the mean gamma penalty once.
        return self.gamma_lambda * self.belief.gamma.mean()

    @torch.no_grad()
    def parameters_summary(self):
        summary = dict(boundary=float(self.boundary), q_near=float(self.belief.q_near),
                       a_far=float(self.belief.a_far), history_weight=float(self.history_weight),
                       gamma=self.belief.gamma.cpu().tolist())
        if self.belief.memory_retention is not None:
            summary['memory_retention'] = float(self.belief.memory_retention)
        return summary
