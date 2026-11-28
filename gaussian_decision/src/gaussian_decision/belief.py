"""Gaussian moment filter for the average observation-conditioned posterior."""

from dataclasses import dataclass
import torch
from torch import nn
from .observation import Observation
from .task import PRIOR_VARIANCE


@dataclass
class Belief:
    mean: torch.Tensor
    variance: torch.Tensor


class GaussianBelief(nn.Module):
    def __init__(self, conditions):
        super().__init__()
        self.observation = Observation(conditions)
        self.retention = nn.Parameter(torch.tensor(.99, dtype=torch.float64))

    def prior(self, values):
        return Belief(torch.zeros_like(values), torch.full_like(values, PRIOR_VARIANCE))

    def forget(self, state):
        r = self.retention
        return Belief(r*state.mean,
                      r*state.variance+(1.-r)*PRIOR_VARIANCE+r*(1.-r)*state.mean.square())

    @staticmethod
    def observe(state, values, precision):
        # Algebraic form remains finite when precision is exactly zero.
        strength = state.variance*precision
        gain = strength/(1.+strength)
        return Belief(state.mean+gain*(values-state.mean),
                      state.variance*(1.-gain)*(1.+gain))

    def step(self, state, values, precision):
        return self.observe(self.forget(state), values, precision)

    def initial(self, values, kernels):
        return self.step(self.prior(values), values, kernels[0])

    def forward(self, values, fixations, lengths, condition):
        kernels = self.observation(condition)
        state = self.initial(values, kernels)
        means, variances = [state.mean], [state.variance]
        for t in range(fixations.shape[1]):
            active = t < lengths
            source = fixations[:, t].masked_fill(~active, 0)
            updated = self.step(state, values, kernels[source])
            state = Belief(torch.where(active[:, None], updated.mean, state.mean),
                           torch.where(active[:, None], updated.variance, state.variance))
            means.append(state.mean)
            variances.append(state.variance)
        return Belief(torch.stack(means, 1), torch.stack(variances, 1))

    @torch.no_grad()
    def project(self):
        self.retention.clamp_(0., 1.)
        self.observation.project()
