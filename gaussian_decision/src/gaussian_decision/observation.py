"""Learned spatial observation precision, in normalized reward units."""

import torch
from torch import nn
from torch.nn import functional as F
from .task import geometry, PRIOR_VARIANCE


def positive_raw(value):
    return torch.tensor(value, dtype=torch.float64).expm1().log()


class Observation(nn.Module):
    def __init__(self, conditions):
        super().__init__()
        self.raw_precision = nn.Parameter(positive_raw(1. / PRIOR_VARIANCE))
        self.a_far = nn.Parameter(torch.tensor(0., dtype=torch.float64))
        self.log_gamma = nn.Parameter(torch.full((conditions,), 5.323548782078812,
                                                 dtype=torch.float64).log())
        distances = torch.as_tensor(geometry()[1], dtype=torch.float64)
        base = (1. - distances[:, 1:] / distances.max()).clamp(0., 1.)
        self.register_buffer('positive_base', base > 0)
        self.register_buffer('log_base', base.masked_fill(base == 0., 1.).log())

    @property
    def precision(self):
        return F.softplus(self.raw_precision)

    @property
    def gamma(self):
        return self.log_gamma.exp()

    def forward(self, condition):
        decay = (self.gamma[condition] * self.log_base).exp().masked_fill(~self.positive_base, 0.)
        return self.precision * (self.a_far + (1.-self.a_far) * decay)

    @torch.no_grad()
    def project(self):
        self.a_far.clamp_(0., 1.)
        self.log_gamma.clamp_(torch.log(torch.tensor(.05)).item(),
                              torch.log(torch.tensor(100.)).item())
