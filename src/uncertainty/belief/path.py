"""Exact categorical distributions of total path rewards."""

import torch
from torch import nn
from torch.nn import functional as F


class PathRewardDistribution(nn.Module):
    """Exact three-node reward PMFs on the 16 rewards 3..18."""

    def __init__(self, paths):
        super().__init__()
        values = torch.arange(6)
        self.register_buffer('path_nodes', torch.tensor(paths.copy(), dtype=torch.long) - 1)
        self.register_buffer(
            'pair_kernel', F.one_hot(values[:, None] + values[None, :], 11).double().reshape(36, 11)
        )
        self.register_buffer(
            'sum_kernel',
            F.one_hot(values[:, None] + torch.arange(11)[None, :], 16).double().reshape(66, 16),
        )

    @staticmethod
    def _convolve(left, right, kernel):
        return (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(-2) @ kernel

    def reward_distributions(self, beliefs):
        own = beliefs[..., self.path_nodes, :]
        pair = self._convolve(own[..., 0, :], own[..., 1, :], self.pair_kernel)
        return self._convolve(own[..., 2, :], pair, self.sum_kernel)
