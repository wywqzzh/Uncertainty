"""Exact posterior path comparisons on the shared-node binary task tree."""

import numpy as np
import torch
from torch import nn

from uncertainty.belief.path import PathRewardDistribution


class PathComparison(nn.Module):
    """Probability of being optimal, with exact uniform tie allocation.

    The three levels compare disjoint sibling subtrees. Shared node rewards
    cancel within each subtree, so path totals are never assumed independent.
    Four-point Gauss quadrature integrates the tie-count polynomial (degree 7)
    exactly: 1/(k+1) = integral_0^1 x**k dx.
    """

    def __init__(self, paths):
        super().__init__()
        self.rewards = PathRewardDistribution(paths)
        nodes = self.rewards.path_nodes
        if not (torch.equal(nodes[::2, 1], nodes[1::2, 1]) and torch.equal(nodes[::4, 0], nodes[3::4, 0])):
            raise ValueError("Paths must follow the task binary-tree order.")
        abscissa, weights = np.polynomial.legendre.leggauss(4)
        # Last point has x=1 and supplies weak-optimal probabilities, not the integral.
        self.register_buffer("tie_x", torch.tensor(np.r_[(abscissa + 1) / 2, 1.0], dtype=torch.float64))
        self.register_buffer("tie_weights", torch.tensor(weights / 2, dtype=torch.float64))
        self.register_buffer("sibling", torch.arange(8) ^ 1)
        self.register_buffer("cousin", torch.arange(8) // 2 ^ 1)
        self.register_buffer("opposite", torch.arange(8) // 4 ^ 1)
        for size in (6, 11, 16):
            self.register_buffer(f"below_{size}", torch.ones(size, size, dtype=torch.float64).triu(1))

    def below(self, pmf):
        return pmf @ getattr(self, f"below_{pmf.shape[-1]}")

    @staticmethod
    def combine(left, right, left_below, right_below):
        """Weighted tie mass for the maximum of two independent subtrees."""
        return left * right_below + right * left_below + left * right

    def convolve(self, node, weighted, kernel):
        return self.rewards._convolve(node.unsqueeze(-2), weighted, kernel)

    def forward(self, beliefs):
        own = beliefs[..., self.rewards.path_nodes, :]
        leaves = own[..., 2, :]
        leaf_below = self.below(leaves)
        leaf_ties = leaves.unsqueeze(-2) * self.tie_x[:, None]

        pair_ties = self.combine(
            leaf_ties[..., ::2, :, :],
            leaf_ties[..., 1::2, :, :],
            leaf_below[..., ::2, None, :],
            leaf_below[..., 1::2, None, :],
        )
        branch_ties = self.convolve(own[..., ::2, 1, :], pair_ties, self.rewards.pair_kernel)
        branch_below = self.below(branch_ties[..., -1, :])
        half_ties = self.combine(
            branch_ties[..., ::2, :, :],
            branch_ties[..., 1::2, :, :],
            branch_below[..., ::2, None, :],
            branch_below[..., 1::2, None, :],
        )
        tree_ties = self.convolve(own[..., ::4, 0, :], half_ties, self.rewards.sum_kernel)
        tree_below = self.below(tree_ties[..., -1, :])

        winning = leaves.unsqueeze(-2) * (
            leaf_below[..., self.sibling, None, :] + leaf_ties[..., self.sibling, :, :]
        )
        winning = self.convolve(own[..., 1, :], winning, self.rewards.pair_kernel)
        winning = winning * (branch_below[..., self.cousin, None, :] + branch_ties[..., self.cousin, :, :])
        winning = self.convolve(own[..., 0, :], winning, self.rewards.sum_kernel)
        winning = winning * (tree_below[..., self.opposite, None, :] + tree_ties[..., self.opposite, :, :])
        totals = winning.sum(-1)
        probability = totals[..., :4] @ self.tie_weights
        weak_probability = totals[..., -1]
        maximum_pmf = self.combine(
            tree_ties[..., 0, -1, :],
            tree_ties[..., 1, -1, :],
            tree_below[..., 0, :],
            tree_below[..., 1, :],
        )
        return probability, weak_probability, maximum_pmf
