"""Compute depth-weighted path scores from normalized node features."""

from torch.nn import functional as F


def packed_node_scores(x, h, membership, alpha, penalty, depths):
    return F.linear(alpha[depths] * x[..., :14] - penalty[depths] * h, membership)
