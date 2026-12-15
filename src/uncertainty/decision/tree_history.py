"""Differentiable Tree + History policy for joint training and closed-loop search."""

import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.models.tree_search import (
    FREE_PER_ROW,
    GEOMETRY,
    HISTORY_TERMS,
    NODES,
    PARENT,
    TARGETS,
)


class TreeHistoryPolicy(nn.Module):
    """A free centre row, 14 transition rows and four shared history coefficients."""

    def __init__(self):
        super().__init__()
        self.first = nn.Parameter(torch.zeros(len(NODES) - 1, dtype=torch.double))
        self.baseline = nn.Parameter(torch.zeros(len(NODES), FREE_PER_ROW, dtype=torch.double))
        self.history = nn.Parameter(torch.zeros(len(HISTORY_TERMS), dtype=torch.double))
        self.register_buffer("nodes", torch.tensor(NODES), persistent=False)
        self.register_buffer("targets", torch.tensor(TARGETS - 1), persistent=False)
        self.register_buffer("parents", torch.tensor(PARENT[1:]), persistent=False)
        self.register_buffer("side", torch.tensor(GEOMETRY.side), persistent=False)

    def visits(self, previous):
        """Last visit (1-based) through each state, with 0 reserved for unseen nodes."""
        time = torch.arange(previous.size(1), device=previous.device)
        seen = previous[..., None] == self.nodes
        return (seen * time[None, :, None]).cummax(dim=1).values

    def forward(self, current, last, t):
        # Identifiability convention of tree_search.baseline_logits: last legal logit = 0.
        rows = F.pad(self.baseline, (0, 1))
        transitions = rows.new_full((len(NODES), len(NODES)), -torch.inf)
        transitions = transitions.scatter(1, self.targets, rows)
        base = torch.cat((F.pad(self.first, (0, 1))[None], transitions))[current]

        new = last == 0
        frontier = new & (F.pad(last, (1, 0))[:, self.parents] > 0)
        recency = (~new) / (t[:, None] - last).clamp_min(1).double()
        same = self.side[current, None] == self.side[1:]
        coverage = (same & ~new).sum(1, keepdim=True).double() / (len(NODES) / 2)
        features = torch.stack((new, frontier, recency, (~same) * coverage), dim=-1)
        # The initial gaze has no visit history. Do not treat the centre as a visited parent.
        logits = base + (features @ self.history) * (current != 0)[:, None]
        return logits.log_softmax(-1)[:, None, :]
