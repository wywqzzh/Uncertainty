"""Linear Gaussian path marginals, including shared-node covariance."""

import torch
from torch import nn
from .task import PATHS


class GaussianPaths(nn.Module):
    def __init__(self):
        super().__init__()
        nodes = torch.as_tensor(PATHS-1, dtype=torch.long)
        incidence = torch.zeros((8, 14), dtype=torch.float64)
        incidence.scatter_(1, nodes, 1./3.)
        self.register_buffer('nodes', nodes)
        self.register_buffer('incidence', incidence)

    def moments(self, state):
        return state.mean @ self.incidence.T, state.variance @ self.incidence.square().T

    def covariance(self, variance):
        return torch.einsum('...j,pj,qj->...pq', variance, self.incidence, self.incidence)
