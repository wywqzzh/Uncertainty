"""Cross-contrast F8-8: shared subject parameters, condition-specific gamma."""

import torch
from torch import nn

from .adaptive_race import AdaptiveBoundaryRace
from .belief import BeliefFilter


class ContrastBeliefFilter(BeliefFilter):
    """One gamma per condition; each batch contains trials of one condition."""

    def __init__(self, *, conditions, memory_retention, condition_observation=False, **kwargs):
        super().__init__(**kwargs)
        self.condition_observation = condition_observation
        if condition_observation:
            self.q_near = nn.Parameter(self.q_near.detach().repeat(conditions))
            self.a_far = nn.Parameter(self.a_far.detach().repeat(conditions))
        self.log_gamma = nn.Parameter(self.log_gamma.detach().repeat(conditions))
        retention = nn.Parameter(torch.tensor(memory_retention, dtype=torch.float64))
        self.register_parameter('memory_retention', retention)

    def observation_kernels(self, condition):
        if self.condition_observation:
            return super().observation_kernels(gamma=self.log_gamma[condition].exp(),
                q_near=self.q_near[condition], a_far=self.a_far[condition])
        return super().observation_kernels(gamma=self.log_gamma[condition].exp())

    def forward(self, value_indices, fixations, lengths, condition):
        kernels = self.observation_kernels(condition)
        return super().forward(value_indices, fixations, lengths, kernels=kernels)

    def step(self, belief, value_indices, kernels):
        r = self.memory_retention
        belief = r * belief + (1. - r) * self.prior
        return super().step(belief, value_indices, kernels)

    @torch.no_grad()
    def project_parameters_(self):
        super().project_parameters_()
        self.memory_retention.clamp_(0., 1.)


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
        summary['memory_retention'] = float(self.belief.memory_retention)
        return summary
