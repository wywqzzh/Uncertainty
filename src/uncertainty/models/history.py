"""Hybrid fixation policy and the two independent history-based choice and STOP models."""

import numpy as np
import torch
from scipy.special import log_expit, log_softmax
from torch import nn
from torch.nn import functional as F

from uncertainty.task.geometry import legal_targets, parent_nodes


class TreeHistoryPolicy(nn.Module):
    """A free centre row, 14 transition rows and four shared history coefficients (unvisited, frontier, recency, switch × coverage)."""

    def __init__(self, geometry):
        super().__init__()
        nodes = np.arange(1, geometry.node_count + 1)
        targets = legal_targets(geometry.node_count)
        self.first = nn.Parameter(torch.zeros(len(nodes) - 1, dtype=torch.double))
        self.baseline = nn.Parameter(
            torch.zeros(len(nodes), targets.shape[1] - 1, dtype=torch.double)
        )
        self.history = nn.Parameter(torch.zeros(4, dtype=torch.double))
        self.register_buffer("nodes", torch.tensor(nodes), persistent=False)
        self.register_buffer("targets", torch.tensor(targets - 1), persistent=False)
        self.register_buffer("parents", torch.tensor(parent_nodes(geometry)[1:]), persistent=False)
        self.register_buffer("side", torch.tensor(geometry.side), persistent=False)

    def visits(self, previous):
        """Last visit (1-based) through each state, with 0 reserved for unseen nodes."""
        time = torch.arange(previous.size(1), device=previous.device)
        seen = previous[..., None] == self.nodes
        return (seen * time[None, :, None]).cummax(dim=1).values

    def forward(self, current, last, t):
        # The last legal logit = 0.
        rows = F.pad(self.baseline, (0, 1))
        transitions = rows.new_full((len(self.nodes), len(self.nodes)), -torch.inf)
        transitions = transitions.scatter(1, self.targets, rows)
        base = torch.cat((F.pad(self.first, (0, 1))[None], transitions))[current]

        new = last == 0
        frontier = new & (F.pad(last, (1, 0))[:, self.parents] > 0)
        recency = (~new) / (t[:, None] - last).clamp_min(1).double()
        same = self.side[current, None] == self.side[1:]
        coverage = (same & ~new).sum(1, keepdim=True).double() / (len(self.nodes) / 2)
        features = torch.stack((new, frontier, recency, (~same) * coverage), dim=-1)
        # The initial gaze has no visit history. Do not treat the centre as a visited parent.
        logits = base + (features @ self.history) * (current != 0)[:, None]
        return logits.log_softmax(-1)[:, None, :]


class HistoryChoice:
    """Index visits once. Each lag counts all subsequent fixations, at any depth."""

    def __init__(self, fixations, lengths, geometry):
        self.paths = geometry.paths
        self.shape = (len(lengths), geometry.node_count + 1)
        depth = np.zeros(self.shape[1], dtype=int)
        depth[self.paths] = np.arange(3)
        trial, time = np.nonzero(np.arange(fixations.shape[1]) < lengths[:, None])
        nodes = fixations[trial, time]
        if np.any((nodes < 1) | (nodes > geometry.node_count)):
            raise ValueError("Invalid fixation node")
        self.index = trial * self.shape[1] + nodes
        self.depth = depth[nodes]
        self.lag = lengths[trial] - time - 1
        self.ages = np.arange(fixations.shape[1])

    def _features(self, powers):
        visits = np.bincount(
            self.index, weights=powers[self.depth, self.lag], minlength=np.prod(self.shape)
        )
        return visits.reshape(self.shape)[:, self.paths]

    def log_probabilities(self, retention, weights):
        powers = np.asarray(retention)[:, None] ** self.ages
        return log_softmax(self._features(powers) @ weights, axis=1)

    def loss_gradient(self, theta, labels):
        """Mean choice NLL and analytic derivatives for three retentions and three weights."""
        retention, weights = theta[:3], theta[3:]
        powers = retention[:, None] ** self.ages
        derivative = np.zeros_like(powers)
        derivative[:, 1:] = powers[:, :-1] * self.ages[1:]
        features = self._features(powers)
        lp = log_softmax(features @ weights, axis=1)
        target = (np.arange(len(labels)), labels)
        residual = np.exp(lp)
        residual[target] -= 1
        residual /= len(labels)
        grad_r = weights * np.einsum("np,npd->d", residual, self._features(derivative))
        grad_w = np.einsum("np,npd->d", residual, features)
        return -lp[target].mean(), np.r_[grad_r, grad_w]


TERMS = ("bias", "t", "K", "L", "M", "LR")


def stop_features(fixations, lengths, geometry):
    """One row per valid decision, including the initial state and the final fixation."""
    n, width = fixations.shape
    visits = np.zeros((n, geometry.node_count + 1), dtype=int)
    x = np.zeros((n, width + 1, len(TERMS)), dtype=float)
    x[:, 0, 0] = 1
    for t in range(1, width + 1):
        i = np.flatnonzero(lengths >= t)
        nodes = fixations[i, t - 1]
        if np.any((nodes < 1) | (nodes > geometry.node_count)):
            raise ValueError("Invalid node in fixation prefix")
        revisit = visits[i, nodes] > 0
        first = nodes <= 2
        visits[i, nodes] += 1
        seen = visits[i] > 0
        complete = seen[:, geometry.paths].all(axis=2).sum(axis=1)
        # M persists across visits to new nodes. LR describes only this fixation.
        features = (complete, first, visits[i].max(axis=1) - 1, first & revisit)
        x[i, t] = np.column_stack((np.ones(len(i)), np.full(len(i), t), *features))
    return x


def stop_log_probabilities(x, coefficients):
    """Return log P(continue), log P(stop). Padding has zero logits and is never scored."""
    z = x @ coefficients
    return np.stack((log_expit(-z), log_expit(z)), axis=-1)
